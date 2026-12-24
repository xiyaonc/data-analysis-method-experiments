"""ResNet18 部分层微调训练。"""
from __future__ import annotations

import copy
import ssl

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights

from transfer import IMAGENET_MEAN, IMAGENET_STD, _class_weights


class AugDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray | None, size: int = 64,
                 train: bool = False) -> None:
        self.X = X
        self.y = y
        if train:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((size, size)),
                transforms.RandomCrop(size, padding=4),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()),
            ])

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        x = self.transform(self.X[idx])
        if self.y is not None:
            return x, self.y[idx]
        return x


def build_finetune_model() -> nn.Module:
    ssl._create_default_https_context = ssl._create_unverified_context
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Sequential(
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, 10),
    )
    # 默认冻结全部参数，只微调 layer4 与新的 fc 头
    for p in model.parameters():
        p.requires_grad = False
    for p in model.layer4.parameters():
        p.requires_grad = True
    for p in model.fc.parameters():
        p.requires_grad = True
    return model


def _optimizer(model: nn.Module, lr_backbone: float = 1e-5, lr_head: float = 1e-4,
               weight_decay: float = 1e-2) -> torch.optim.Optimizer:
    backbone_params = [p for p in model.layer4.parameters() if p.requires_grad]
    head_params = [p for p in model.fc.parameters() if p.requires_grad]
    return torch.optim.AdamW([
        {"params": backbone_params, "lr": lr_backbone},
        {"params": head_params, "lr": lr_head},
    ], weight_decay=weight_decay)


@torch.no_grad()
def _predict_proba(model: nn.Module, loader: DataLoader, device: torch.device,
                   tta: bool = False) -> np.ndarray:
    model.eval()
    logits = []
    for xb, _ in loader:
        xb = xb.to(device)
        out = model(xb)
        if tta:
            out = out + model(torch.flip(xb, dims=[3]))
        logits.append(out.cpu())
    return torch.softmax(torch.cat(logits, dim=0), dim=1).numpy()


def train_finetune_fold(X: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray,
                        seed: int, device: torch.device, epochs: int = 12,
                        batch_size: int = 32, size: int = 64, tta: bool = False,
                        lr_backbone: float = 1e-5, lr_head: float = 1e-4,
                        weight_decay: float = 1e-2, label_smoothing: float = 0.1,
                        freeze_bn: bool = False,
                        verbose: bool = False) -> tuple[np.ndarray, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_finetune_model().to(device)
    train_loader = DataLoader(AugDataset(X[tr], y[tr], size=size, train=True),
                              batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(AugDataset(X[va], y[va], size=size, train=False),
                            batch_size=128, shuffle=False)
    criterion = nn.CrossEntropyLoss(weight=_class_weights(y[tr]).to(device),
                                    label_smoothing=label_smoothing)
    optimizer = _optimizer(model, lr_backbone=lr_backbone, lr_head=lr_head,
                           weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs,
                                                            eta_min=1e-6)
    best_f1 = -1.0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        if freeze_bn:
            for module in model.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()
        probs = _predict_proba(model, val_loader, device, tta=tta)
        f1 = f1_score(y[va], probs.argmax(axis=1), average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_state = copy.deepcopy(model.state_dict())
        if verbose:
            print(f"    epoch {epoch:2d} val_macroF1 {f1:.4f}")
    model.load_state_dict(best_state)
    probs = _predict_proba(model, val_loader, device, tta=tta)
    return probs, best_f1


def run_finetune_cv(X: np.ndarray, y: np.ndarray, device: torch.device,
                    seeds: tuple[int, ...] = (0, 1, 2), epochs: int = 12,
                    batch_size: int = 32, size: int = 64, tta: bool = False,
                    lr_backbone: float = 1e-5, lr_head: float = 1e-4,
                    weight_decay: float = 1e-2, label_smoothing: float = 0.1,
                    freeze_bn: bool = False,
                    n_splits: int = 5, cv_seed: int = 42) -> dict:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
    oof_probs = np.zeros((len(y), 10), dtype=np.float64)
    fold_f1s = []
    for fold, (tr, va) in enumerate(skf.split(X, y), start=1):
        seed_probs = np.zeros((len(va), 10), dtype=np.float64)
        for seed in seeds:
            probs, _ = train_finetune_fold(X, y, tr, va, seed, device,
                                           epochs=epochs, batch_size=batch_size,
                                           size=size, tta=tta,
                                           lr_backbone=lr_backbone, lr_head=lr_head,
                                           weight_decay=weight_decay,
                                           label_smoothing=label_smoothing,
                                           freeze_bn=freeze_bn, verbose=False)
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
        "fold_f1s": fold_f1s,
        "mean_fold_f1": float(np.mean(fold_f1s)),
        "std_fold_f1": float(np.std(fold_f1s)),
    }
