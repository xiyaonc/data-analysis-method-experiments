"""用最优模型（ResNet18 迁移学习）生成测试集提交文件。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from data import PACKAGE, OUTPUT, load_test_ids, load_test_images, load_train
from transfer import (
    FeatureDataset,
    MLPHead,
    TransferConfig,
    _class_weights,
    extract_features,
    get_backbone,
)


def train_head_full(F: np.ndarray, y: np.ndarray, cfg: TransferConfig,
                    seed: int, device: torch.device) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    head = MLPHead(F.shape[1], cfg.hidden, dropout=cfg.dropout).to(device)
    loader = DataLoader(FeatureDataset(F, y), batch_size=32, shuffle=True, drop_last=False)
    criterion = nn.CrossEntropyLoss(weight=_class_weights(y).to(device))
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs,
                                                            eta_min=cfg.lr * 0.01)
    for _ in range(cfg.epochs):
        head.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()
    head.eval()
    return head


@torch.no_grad()
def predict_head_probs(head: nn.Module, F: np.ndarray, device: torch.device) -> np.ndarray:
    loader = DataLoader(FeatureDataset(F, None), batch_size=128, shuffle=False)
    probs = []
    for xb in loader:
        probs.append(torch.softmax(head(xb.to(device)), dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def main() -> None:
    device = torch.device("cpu")
    predictions_dir = OUTPUT
    predictions_dir.mkdir(parents=True, exist_ok=True)
    cfg = TransferConfig(name="resnet18_final", backbone="resnet18", hidden=256,
                         dropout=0.5, epochs=250, lr=1e-3, weight_decay=1e-3,
                         seeds=(0, 1, 2, 3, 4))

    _, X, y = load_train()
    test_ids = load_test_ids()
    X_test = load_test_images(test_ids)

    backbone, _ = get_backbone("resnet18")
    print("extracting train/test features ...")
    F_train = extract_features(backbone, X, device)
    F_test = extract_features(backbone, X_test, device)

    final_probs = np.zeros((len(test_ids), 10), dtype=np.float64)
    for seed in cfg.seeds:
        print(f"training head seed {seed} ...")
        head = train_head_full(F_train, y, cfg, seed, device)
        p = predict_head_probs(head, F_test, device)
        final_probs += p
    final_probs /= len(cfg.seeds)
    preds = final_probs.argmax(axis=1).astype(int)

    submission = pd.DataFrame({"image_id": test_ids, "label": preds})
    submission.to_csv(predictions_dir / "submission.csv", index=False)
    np.save(predictions_dir / "final_test_probs.npy", final_probs.astype(np.float32))
    print("label distribution:", {c: int((preds == c).sum()) for c in range(10)})
    print(f"Saved {predictions_dir / 'submission.csv'}")


if __name__ == "__main__":
    main()
