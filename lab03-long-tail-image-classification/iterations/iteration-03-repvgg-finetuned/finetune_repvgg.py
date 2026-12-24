"""在 CIFAR-10 预训练 RepVGG-A0 上微调课堂数据。"""
from __future__ import annotations

import copy
import json
import os
import ssl
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from data import OUTPUT, ROOT, load_train
from transfer import _class_weights
from visualize import plot_confusion_matrix


CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
CIFAR_MODELS_DIR = Path(
    os.environ.get("CIFAR_MODELS_DIR", ROOT / "data" / "pretrained" / "cifar_models")
)


class CIFARFinetuneDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray | None, train: bool = False) -> None:
        self.X = X
        self.y = y
        if train:
            self.tf = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.ToPILImage(),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ])

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        x = self.tf(self.X[idx])
        if self.y is not None:
            return x, self.y[idx]
        return x


def build_model(pretrained: bool = True) -> nn.Module:
    ssl._create_default_https_context = ssl._create_unverified_context
    if CIFAR_MODELS_DIR.is_dir() and any(CIFAR_MODELS_DIR.iterdir()):
        model = torch.hub.load(
            str(CIFAR_MODELS_DIR), "cifar10_repvgg_a0",
            source="local", pretrained=pretrained, trust_repo=True,
        )
    else:
        model = torch.hub.load(
            "chenyaofo/pytorch-cifar-models", "cifar10_repvgg_a0",
            pretrained=pretrained, trust_repo=True,
        )
    # 冻结浅层，只微调后两个 stage 和分类头
    for p in model.stage0.parameters():
        p.requires_grad = False
    for p in model.stage1.parameters():
        p.requires_grad = False
    for p in model.stage2.parameters():
        p.requires_grad = False
    return model


def param_groups(model: nn.Module):
    return [
        {"params": model.stage3.parameters(), "lr": 1e-5},
        {"params": model.stage4.parameters(), "lr": 5e-5},
        {"params": model.linear.parameters(), "lr": 1e-4},
    ]


@torch.no_grad()
def predict_proba(model: nn.Module, loader: DataLoader, device: torch.device,
                  tta: bool = False) -> np.ndarray:
    model.eval()
    probs = []
    for batch in loader:
        xb = batch[0] if isinstance(batch, (tuple, list)) else batch
        xb = xb.to(device)
        logits = model(xb)
        if tta:
            logits = logits + model(torch.flip(xb, dims=[3]))
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def train_fold(X: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray,
               seed: int, device: torch.device, epochs: int = 2,
               tta: bool = False) -> tuple[np.ndarray, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model().to(device)
    train_loader = DataLoader(CIFARFinetuneDataset(X[tr], y[tr], train=True),
                              batch_size=32, shuffle=True, drop_last=True)
    val_loader = DataLoader(CIFARFinetuneDataset(X[va], y[va], train=False),
                            batch_size=128, shuffle=False)
    criterion = nn.CrossEntropyLoss(weight=_class_weights(y[tr]).to(device),
                                    label_smoothing=0.1)
    optimizer = torch.optim.AdamW(param_groups(model), weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )
    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()
    probs = predict_proba(model, val_loader, device, tta=tta)
    return probs, float(f1_score(y[va], probs.argmax(axis=1),
                                 average="macro", zero_division=0))


def run_cv(X: np.ndarray, y: np.ndarray, device: torch.device,
           seeds: tuple[int, ...] = (0, 1, 2), epochs: int = 2,
           tta: bool = False, n_splits: int = 5,
           cv_seed: int = 42) -> dict:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
    oof_probs = np.zeros((len(y), 10), dtype=np.float64)
    fold_f1s = []
    for fold, (tr, va) in enumerate(skf.split(X, y), start=1):
        seed_probs = np.zeros((len(va), 10), dtype=np.float64)
        for seed in seeds:
            probs, _ = train_fold(X, y, tr, va, seed, device, epochs=epochs, tta=tta)
            seed_probs += probs
        avg = seed_probs / len(seeds)
        preds = avg.argmax(axis=1)
        fold_f1 = f1_score(y[va], preds, average="macro", zero_division=0)
        fold_f1s.append(fold_f1)
        oof_probs[va] = avg
        print(f"  fold {fold}: val_macroF1 {fold_f1:.4f}", flush=True)
    oof_preds = oof_probs.argmax(axis=1)
    return {
        "oof_probs": oof_probs,
        "oof_preds": oof_preds,
        "oof_macro_f1": float(f1_score(y, oof_preds, average="macro", zero_division=0)),
        "oof_accuracy": float(accuracy_score(y, oof_preds)),
        "fold_f1s": fold_f1s,
        "mean_fold_f1": float(np.mean(fold_f1s)),
        "std_fold_f1": float(np.std(fold_f1s)),
    }


def main() -> None:
    _, X, y = load_train()
    device = torch.device("cpu")
    print("== RepVGG-A0 fine-tune, 5-fold x 3 seeds, 2 epochs ==", flush=True)
    res = run_cv(X, y, device, seeds=(0, 1, 2), epochs=2, tta=False)
    report = classification_report(
        y, res["oof_preds"], labels=list(range(10)),
        target_names=CLASS_NAMES, output_dict=True, zero_division=0,
    )
    out = {
        "oof_macro_f1": res["oof_macro_f1"],
        "oof_accuracy": res["oof_accuracy"],
        "fold_f1s": res["fold_f1s"],
        "mean_fold_f1": res["mean_fold_f1"],
        "std_fold_f1": res["std_fold_f1"],
        "classification_report": report,
        "config": {
            "model": "cifar10_repvgg_a0",
            "epochs": 2,
            "seeds": [0, 1, 2],
            "unfrozen": ["stage3", "stage4", "linear"],
            "label_smoothing": 0.1,
            "weight_decay": 0.01,
        },
    }
    (OUTPUT / "repvgg_finetune_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_confusion_matrix(y, res["oof_preds"], "RepVGG_A0_finetuned",
                          "RepVGG-A0 fine-tuned confusion matrix (OOF)")
    print(f"OOF Macro-F1 {res['oof_macro_f1']:.4f}  "
          f"OOF Accuracy {res['oof_accuracy']:.4f}", flush=True)
    print("per-class F1:", {
        CLASS_NAMES[c]: round(report[CLASS_NAMES[c]]["f1-score"], 3)
        for c in range(10)
    })


if __name__ == "__main__":
    main()
