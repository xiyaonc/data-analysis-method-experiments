"""用 RepVGG-A0 微调模型生成最终提交文件。"""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from data import OUTPUT, ROOT, load_test_ids, load_test_images, load_train
from finetune_repvgg import CIFARFinetuneDataset, build_model, param_groups, predict_proba
from transfer import _class_weights


def train_full(X: np.ndarray, y: np.ndarray, seed: int,
               device: torch.device, epochs: int = 2) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model().to(device)
    loader = DataLoader(CIFARFinetuneDataset(X, y, train=True),
                        batch_size=32, shuffle=True, drop_last=True)
    criterion = nn.CrossEntropyLoss(weight=_class_weights(y).to(device),
                                    label_smoothing=0.1)
    optimizer = torch.optim.AdamW(param_groups(model), weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()
    model.eval()
    return model


def main() -> None:
    device = torch.device("cpu")
    predictions_dir = OUTPUT
    predictions_dir.mkdir(parents=True, exist_ok=True)
    _, X, y = load_train()
    ids = load_test_ids()
    X_test = load_test_images(ids)
    test_loader = DataLoader(CIFARFinetuneDataset(X_test, None, train=False),
                             batch_size=128, shuffle=False)

    probs = np.zeros((len(ids), 10), dtype=np.float64)
    seeds = (0, 1, 2)
    for seed in seeds:
        print(f"training RepVGG-A0 seed {seed} ...", flush=True)
        model = train_full(X, y, seed, device, epochs=2)
        probs += predict_proba(model, test_loader, device, tta=True)
    probs /= len(seeds)
    preds = probs.argmax(axis=1).astype(int)

    old = predictions_dir / "submission.csv"
    previous = (
        ROOT
        / "results"
        / "iteration-02-resnet18-optimized"
        / "submission_resnet18_initial.csv"
    )
    if previous.exists():
        shutil.copy2(previous, predictions_dir / "submission_resnet18_initial.csv")
    pd.DataFrame({"image_id": ids, "label": preds}).to_csv(old, index=False)
    pd.DataFrame({"image_id": ids, "label": preds}).to_csv(
        predictions_dir / "submission_repvgg_finetuned.csv", index=False
    )
    np.save(predictions_dir / "repvgg_test_probs.npy", probs.astype(np.float32))
    print("label distribution:", {c: int((preds == c).sum()) for c in range(10)})
    print("saved:", old, "and", predictions_dir / "submission_repvgg_finetuned.csv")


if __name__ == "__main__":
    main()
