"""CNN 训练与评估。"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.data import WeightedRandomSampler
from torchvision import transforms

from model import CNN, count_parameters


MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


@dataclass
class Config:
    name: str
    widths: tuple[int, int, int, int] = (32, 64, 128, 256)
    epochs: int = 30
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0
    class_weight: bool = False
    augment: bool = False
    dropout: float = 0.1
    fc_dropout: float = 0.4
    tta: bool = False
    balanced: bool = False
    mixup_alpha: float = 0.0


class ImageDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray | None, augment: bool = False) -> None:
        self.X = torch.from_numpy(X.copy())
        self.y = torch.from_numpy(y.copy()) if y is not None else None
        if augment:
            self.transform = transforms.Compose(
                [
                    transforms.RandomCrop(32, padding=4),
                    transforms.RandomHorizontalFlip(p=0.5),
                ]
            )
        else:
            self.transform = None

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        x = self.X[idx]
        if self.transform is not None:
            x = self.transform(x)
        if self.y is not None:
            return x, self.y[idx]
        return x


def prepare_X(X_uint8: np.ndarray) -> np.ndarray:
    """uint8 (N,32,32,3) -> float32 (N,3,32,32) 标准化。"""
    x = X_uint8.astype(np.float32) / 255.0
    x = x.transpose(0, 3, 1, 2)
    x = (x - MEAN[None, :, None, None]) / STD[None, :, None, None]
    return np.ascontiguousarray(x, dtype=np.float32)


def _compute_class_weights(y_train: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y_train, minlength=10).astype(np.float32)
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.mean()
    return torch.from_numpy(weights.astype(np.float32))


def train_one_fold(model: nn.Module, X: np.ndarray, y: np.ndarray,
                   train_idx: np.ndarray, val_idx: np.ndarray,
                   cfg: Config, seed: int, device: torch.device,
                   verbose: bool = False) -> tuple[np.ndarray, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = copy.deepcopy(model)
    model.to(device)

    y_train = y[train_idx]
    train_ds = ImageDataset(X[train_idx], y_train, augment=cfg.augment)
    val_ds = ImageDataset(X[val_idx], y[val_idx], augment=False)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0)

    if cfg.balanced:
        counts = np.bincount(y_train, minlength=10).astype(np.float32)
        sample_weights = 1.0 / (counts[y_train] + 1e-6)
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_weights).double(),
            num_samples=len(y_train),
            replacement=True,
        )
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler,
                                  num_workers=0, drop_last=False)

    if cfg.mixup_alpha > 0:
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.CrossEntropyLoss(
            label_smoothing=cfg.label_smoothing,
            weight=_compute_class_weights(y_train).to(device) if cfg.class_weight else None,
        )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.01
    )

    best_f1 = -1.0
    best_state = None
    best_epoch = -1
    history: dict[str, list[float]] = {"train_loss": [], "val_f1": []}

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batch = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            if cfg.mixup_alpha > 0:
                lam = np.random.beta(cfg.mixup_alpha, cfg.mixup_alpha)
                perm = torch.randperm(xb.size(0), device=xb.device)
                xb_mix = lam * xb + (1 - lam) * xb[perm]
                yb_mix = torch.nn.functional.one_hot(yb, num_classes=10).float()
                yb_perm = torch.nn.functional.one_hot(yb[perm], num_classes=10).float()
                target = lam * yb_mix + (1 - lam) * yb_perm
                log_probs = torch.nn.functional.log_softmax(model(xb_mix), dim=1)
                loss = -(target * log_probs).sum(dim=1).mean()
            else:
                logits = model(xb)
                loss = criterion(logits, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
            n_batch += xb.size(0)
        scheduler.step()
        avg_loss = total_loss / max(n_batch, 1)
        history["train_loss"].append(avg_loss)

        preds = predict_loader(model, val_loader, device, tta=cfg.tta)
        f1 = f1_score(y[val_idx], preds, average="macro", zero_division=0)
        history["val_f1"].append(f1)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        if verbose:
            print(f"    epoch {epoch:2d}/{cfg.epochs} loss {avg_loss:.4f} val_macroF1 {f1:.4f}")

    model.load_state_dict(best_state)
    val_probs = predict_proba_loader(model, val_loader, device, tta=cfg.tta)
    preds = val_probs.argmax(axis=1)
    meta = {
        "best_f1": float(best_f1),
        "best_epoch": best_epoch,
        "final_val_f1": float(f1_score(y[val_idx], preds, average="macro", zero_division=0)),
        "history": history,
        "val_probs": val_probs,
    }
    return preds, meta


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device,
                   tta: bool = False) -> np.ndarray:
    return predict_proba_loader(model, loader, device, tta=tta).argmax(axis=1)


@torch.no_grad()
def predict_proba_loader(model: nn.Module, loader: DataLoader, device: torch.device,
                         tta: bool = False) -> np.ndarray:
    model.eval()
    all_logits = []
    for batch in loader:
        if isinstance(batch, (tuple, list)):
            xb = batch[0]
        else:
            xb = batch
        xb = xb.to(device)
        logits = model(xb)
        if tta:
            xb_flip = torch.flip(xb, dims=[3])
            logits = logits + model(xb_flip)
        all_logits.append(logits.detach().cpu())
    logits = torch.cat(all_logits, dim=0)
    return torch.softmax(logits, dim=1).numpy()


def run_cv(model: nn.Module, X: np.ndarray, y: np.ndarray, cfg: Config,
           device: torch.device, n_splits: int = 5, seed: int = 42,
           verbose: bool = True) -> dict:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.empty_like(y)
    fold_f1s: list[float] = []
    best_epochs: list[int] = []
    t0 = time.time()
    for fold, (tr, va) in enumerate(skf.split(X, y), start=1):
        if verbose:
            print(f"  fold {fold}/{n_splits} ...")
        preds, meta = train_one_fold(model, X, y, tr, va, cfg, seed + fold, device, verbose=False)
        oof[va] = preds
        fold_f1s.append(meta["best_f1"])
        best_epochs.append(meta["best_epoch"])
        if verbose:
            print(f"    val_macroF1 {meta['best_f1']:.4f} (best_epoch {meta['best_epoch']})")
    macro = f1_score(y, oof, average="macro", zero_division=0)
    result = {
        "config": cfg.name,
        "fold_f1s": fold_f1s,
        "oof_macro_f1": float(macro),
        "mean_fold_f1": float(np.mean(fold_f1s)),
        "std_fold_f1": float(np.std(fold_f1s)),
        "best_epochs": best_epochs,
        "seconds": float(time.time() - t0),
    }
    return result


def make_model(cfg: Config) -> CNN:
    return CNN(widths=cfg.widths, dropout=cfg.dropout, fc_dropout=cfg.fc_dropout)
