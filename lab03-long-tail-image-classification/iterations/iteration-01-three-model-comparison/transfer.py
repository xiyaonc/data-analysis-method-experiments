"""基于 ImageNet 预训练 ResNet 的迁移学习模型（冻结 backbone + MLP 分类头）。"""
from __future__ import annotations

import copy
import ssl
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import (
    densenet121,
    resnet18,
    resnet50,
    DenseNet121_Weights,
    ResNet18_Weights,
    ResNet50_Weights,
)


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class TransferConfig:
    name: str
    backbone: str  # "resnet18" | "resnet50"
    hidden: int
    dropout: float
    epochs: int = 150
    lr: float = 1e-3
    weight_decay: float = 1e-3
    pca_dim: int | None = None
    seeds: tuple[int, ...] = (0, 1, 2)


class FeatureDataset(Dataset):
    def __init__(self, F: np.ndarray, y: np.ndarray | None) -> None:
        self.F = torch.from_numpy(F.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64)) if y is not None else None

    def __len__(self) -> int:
        return len(self.F)

    def __getitem__(self, idx: int):
        if self.y is not None:
            return self.F[idx], self.y[idx]
        return self.F[idx]


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int, num_classes: int = 10,
                 dropout: float = 0.5) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _weights_download_unverified() -> None:
    ssl._create_default_https_context = ssl._create_unverified_context


def get_backbone(name: str) -> nn.Module:
    _weights_download_unverified()
    if name == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        dim = 512
    elif name == "resnet50":
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        dim = 2048
    elif name == "densenet121":
        model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
        model.classifier = nn.Identity()
        dim = 1024
    else:
        raise ValueError(name)
    if name != "densenet121":
        model.fc = nn.Identity()
    model.eval()
    return model, dim


def extract_features(backbone: nn.Module, X: np.ndarray, device: torch.device,
                     batch_size: int = 32) -> np.ndarray:
    prep = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()),
        ]
    )
    feats = []
    backbone.to(device).eval()
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = X[start:start + batch_size]
            tensor = torch.stack([prep(img) for img in batch]).to(device)
            feats.append(backbone(tensor).cpu().numpy())
    return np.concatenate(feats, axis=0)


def _class_weights(y: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y, minlength=10).astype(np.float32)
    w = 1.0 / (counts + 1e-6)
    w = w / w.mean()
    return torch.from_numpy(w.astype(np.float32))


def train_head_model(F: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray,
                     cfg: TransferConfig, seed: int, device: torch.device) -> tuple[nn.Module, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    head = MLPHead(F.shape[1], cfg.hidden, dropout=cfg.dropout).to(device)
    train_ds = FeatureDataset(F[tr], y[tr])
    val_ds = FeatureDataset(F[va], y[va])
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
    criterion = nn.CrossEntropyLoss(weight=_class_weights(y[tr]).to(device))
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs,
                                                            eta_min=cfg.lr * 0.01)
    best_f1 = -1.0
    best_state = None
    for _ in range(cfg.epochs):
        head.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()
        head.eval()
        probs = []
        with torch.no_grad():
            for xb, _ in val_loader:
                probs.append(torch.softmax(head(xb.to(device)), dim=1).cpu().numpy())
        preds = np.concatenate(probs, axis=0).argmax(axis=1)
        f1 = f1_score(y[va], preds, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_state = copy.deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    head.eval()
    return head, best_f1


def predict_probs(head: nn.Module, F: np.ndarray, indices: np.ndarray,
                  device: torch.device) -> np.ndarray:
    loader = DataLoader(FeatureDataset(F[indices], None), batch_size=128, shuffle=False)
    probs = []
    with torch.no_grad():
        for xb in loader:
            probs.append(torch.softmax(head(xb.to(device)), dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def train_head_once(F: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray,
                    cfg: TransferConfig, seed: int, device: torch.device) -> tuple[np.ndarray, float]:
    head, best_f1 = train_head_model(F, y, tr, va, cfg, seed, device)
    return predict_probs(head, F, va, device), best_f1


def run_transfer_cv(F: np.ndarray, y: np.ndarray, cfg: TransferConfig,
                    device: torch.device, n_splits: int = 5,
                    cv_seed: int = 42) -> dict:
    if cfg.pca_dim is not None and cfg.pca_dim < F.shape[1]:
        pca = PCA(n_components=cfg.pca_dim, random_state=cv_seed).fit(F)
        F = pca.transform(F)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
    oof_probs = np.zeros((len(y), 10), dtype=np.float64)
    fold_f1s = []
    for fold, (tr, va) in enumerate(skf.split(F, y), start=1):
        seed_probs = np.zeros((len(va), 10), dtype=np.float64)
        seed_f1s = []
        for seed in cfg.seeds:
            probs, f1 = train_head_once(F, y, tr, va, cfg, seed, device)
            seed_probs += probs
            seed_f1s.append(f1)
        avg_probs = seed_probs / len(cfg.seeds)
        preds = avg_probs.argmax(axis=1)
        fold_f1 = f1_score(y[va], preds, average="macro", zero_division=0)
        fold_f1s.append(fold_f1)
        oof_probs[va] = avg_probs
        print(f"  fold {fold}: val_macroF1 {fold_f1:.4f} "
              f"(seed mean {np.mean(seed_f1s):.4f})", flush=True)
    oof_preds = oof_probs.argmax(axis=1)
    return {
        "oof_probs": oof_probs,
        "oof_preds": oof_preds,
        "oof_macro_f1": float(f1_score(y, oof_preds, average="macro", zero_division=0)),
        "fold_f1s": fold_f1s,
        "mean_fold_f1": float(np.mean(fold_f1s)),
        "std_fold_f1": float(np.std(fold_f1s)),
    }


def run_transfer_cv_tta(F: np.ndarray, F_flip: np.ndarray, y: np.ndarray,
                        cfg: TransferConfig, device: torch.device,
                        n_splits: int = 5, cv_seed: int = 42) -> dict:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
    oof_probs = np.zeros((len(y), 10), dtype=np.float64)
    fold_f1s = []
    for fold, (tr, va) in enumerate(skf.split(F, y), start=1):
        seed_probs = np.zeros((len(va), 10), dtype=np.float64)
        for seed in cfg.seeds:
            head, _ = train_head_model(F, y, tr, va, cfg, seed, device)
            p_orig = predict_probs(head, F, va, device)
            p_flip = predict_probs(head, F_flip, va, device)
            seed_probs += (p_orig + p_flip) / 2
        avg_probs = seed_probs / len(cfg.seeds)
        preds = avg_probs.argmax(axis=1)
        fold_f1 = f1_score(y[va], preds, average="macro", zero_division=0)
        fold_f1s.append(fold_f1)
        oof_probs[va] = avg_probs
        print(f"  fold {fold}: val_macroF1(tta) {fold_f1:.4f}", flush=True)
    oof_preds = oof_probs.argmax(axis=1)
    return {
        "oof_probs": oof_probs,
        "oof_preds": oof_preds,
        "oof_macro_f1": float(f1_score(y, oof_preds, average="macro", zero_division=0)),
        "fold_f1s": fold_f1s,
        "mean_fold_f1": float(np.mean(fold_f1s)),
        "std_fold_f1": float(np.std(fold_f1s)),
    }
