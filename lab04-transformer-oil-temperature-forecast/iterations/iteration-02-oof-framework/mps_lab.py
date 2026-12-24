#!/usr/bin/env python3
"""在 Apple MPS 上快速筛选 MSE 导向的序列模型候选结构。

该脚本用于 fold 0 对照实验：同一固定折分、同一 160 维多尺度输入、
同一标签标准化，仅改变网络结构或优化配置。正式候选确认后需回到
固定 5 折框架保存完整 OOF。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
ITERATION_DIR = SCRIPT_DIR
ROOT = ITERATION_DIR.parents[1]
RESULTS = ROOT / "results" / ITERATION_DIR.name
V1_CODE = ROOT / "iterations" / "iteration-01-baseline"
V2_CODE = ROOT / "iterations" / "iteration-02-oof-framework"
V3_CODE = ROOT / "iterations" / "iteration-03-state-models"
V1_RESULTS = ROOT / "results" / "iteration-01-baseline"
V2_RESULTS = ROOT / "results" / "iteration-02-oof-framework"
V3_RESULTS = ROOT / "results" / "iteration-03-state-models"
sys.path.insert(0, str(SCRIPT_DIR.parent))
sys.path.insert(0, str(V1_CODE))
from result_paths import result_file  # noqa: E402
import oil_temperature_forecast as v1  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_all_features(raw: np.ndarray, stats: dict[str, np.ndarray]) -> np.ndarray:
    n = len(raw)
    out = np.empty((n, 168, 160), dtype=np.float32)
    for start in range(0, n, 512):
        stop = min(start + 512, n)
        out[start:stop] = v1.transformed_features(raw[start:stop], "gru_b", stats)
    return out


def metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    error = pred.astype(np.float64) - target.astype(np.float64)
    return {
        "mse": float(np.mean(error**2)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.abs(error).mean()),
        "bias": float(error.mean()),
    }


class WideGRUForecaster(nn.Module):
    def __init__(
        self,
        input_size: int,
        projection: int,
        hidden: int,
        layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(input_size, projection),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=projection,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.skip = nn.Linear(input_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xin = x[:, 72:168]
        h, _ = self.gru(self.inp(x))
        h = self.norm(h[:, 72:168])
        return self.head(h).squeeze(-1) + self.skip(xin).squeeze(-1)


class BiGRUForecaster(nn.Module):
    def __init__(
        self,
        input_size: int,
        projection: int,
        hidden: int,
        layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(input_size, projection),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=projection,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=True,
        )
        self.norm = nn.LayerNorm(2 * hidden)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, 2 * hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden, 1),
        )
        self.skip = nn.Linear(input_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xin = x[:, 72:168]
        h, _ = self.gru(self.inp(x))
        h = self.norm(h[:, 72:168])
        return self.head(h).squeeze(-1) + self.skip(xin).squeeze(-1)


class CausalConvBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.padding = 2 * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(F.pad(x, (self.padding, 0)))
        return x + self.dropout(F.gelu(y))


class StrongTCN(nn.Module):
    def __init__(self, input_size: int, channels: int, dropout: float) -> None:
        super().__init__()
        self.inp = nn.Conv1d(input_size, channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                CausalConvBlock(channels, d, dropout)
                for d in (1, 2, 4, 8, 16, 32, 64)
            ]
        )
        self.norm = nn.GroupNorm(8, channels)
        self.head = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(channels, 1, kernel_size=1),
        )
        self.skip = nn.Linear(input_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.inp(x.transpose(1, 2)))
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        seq = self.head(h).squeeze(1)[:, 72:168]
        skip = self.skip(x[:, 72:168]).squeeze(-1)
        return seq + skip


class TransformerForecaster(nn.Module):
    def __init__(
        self,
        input_size: int,
        model_dim: int,
        heads: int,
        layers: int,
        ff_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(input_size, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.position = nn.Parameter(torch.randn(1, 168, model_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(model_dim)
        self.head = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim, 1),
        )
        self.skip = nn.Linear(input_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x) + self.position
        h = self.norm(self.encoder(h))
        return self.head(h[:, 72:168]).squeeze(-1) + self.skip(x[:, 72:168]).squeeze(-1)


PRESETS: dict[str, dict[str, Any]] = {
    "v1_gru_b": {
        "model": "v1_gru",
        "epochs1": 40,
        "epochs2": 20,
        "max_lr": 2.5e-3,
        "fine_lr": 7e-4,
        "wd1": 2e-4,
        "wd2": 3e-4,
        "dropout": 0.1,
    },
    "gru_w96": {
        "model": "wide_gru",
        "projection": 128,
        "hidden": 96,
        "layers": 2,
        "epochs1": 40,
        "epochs2": 20,
        "max_lr": 2.0e-3,
        "fine_lr": 5e-4,
        "wd1": 5e-4,
        "wd2": 5e-4,
        "dropout": 0.15,
    },
    "bigru_w96": {
        "model": "bigru",
        "projection": 128,
        "hidden": 96,
        "layers": 2,
        "epochs1": 40,
        "epochs2": 20,
        "max_lr": 1.8e-3,
        "fine_lr": 4e-4,
        "wd1": 6e-4,
        "wd2": 6e-4,
        "dropout": 0.17,
    },
    "gru_w128_d3": {
        "model": "wide_gru",
        "projection": 160,
        "hidden": 128,
        "layers": 3,
        "epochs1": 40,
        "epochs2": 20,
        "max_lr": 1.8e-3,
        "fine_lr": 4e-4,
        "wd1": 8e-4,
        "wd2": 8e-4,
        "dropout": 0.18,
    },
    "tcn96": {
        "model": "tcn",
        "channels": 96,
        "epochs1": 35,
        "epochs2": 15,
        "max_lr": 1.5e-3,
        "fine_lr": 4e-4,
        "wd1": 3e-4,
        "wd2": 4e-4,
        "dropout": 0.12,
    },
    "transformer": {
        "model": "transformer",
        "model_dim": 96,
        "heads": 4,
        "layers": 4,
        "ff_dim": 256,
        "epochs1": 35,
        "epochs2": 15,
        "max_lr": 1.0e-3,
        "fine_lr": 3e-4,
        "wd1": 1e-3,
        "wd2": 1e-3,
        "dropout": 0.1,
    },
}


def build_model(name: str, cfg: dict[str, Any]) -> nn.Module:
    kind = cfg["model"]
    if kind == "v1_gru":
        return v1.GRUForecaster(160, preproject=True)
    if kind == "wide_gru":
        return WideGRUForecaster(
            160,
            cfg["projection"],
            cfg["hidden"],
            cfg["layers"],
            cfg["dropout"],
        )
    if kind == "bigru":
        return BiGRUForecaster(
            160,
            cfg["projection"],
            cfg["hidden"],
            cfg["layers"],
            cfg["dropout"],
        )
    if kind == "tcn":
        return StrongTCN(160, cfg["channels"], cfg["dropout"])
    if kind == "transformer":
        return TransformerForecaster(
            160,
            cfg["model_dim"],
            cfg["heads"],
            cfg["layers"],
            cfg["ff_dim"],
            cfg["dropout"],
        )
    raise ValueError(kind)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    feature_tensor: torch.Tensor,
    y: np.ndarray,
    indices: np.ndarray,
    y_mean: float,
    y_std: float,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    parts = []
    for start in range(0, len(indices), batch_size):
        idx = indices[start : start + batch_size]
        xb = feature_tensor[idx].to(device, non_blocking=False)
        pred = model(xb).detach().cpu().numpy() * y_std + y_mean
        parts.append(pred)
    return np.concatenate(parts, axis=0).astype(np.float32)


def train_stage(
    model: nn.Module,
    feature_tensor: torch.Tensor,
    y_norm: torch.Tensor,
    train_idx: np.ndarray,
    epochs: int,
    max_lr: float,
    weight_decay: float,
    device: torch.device,
    batch_size: int,
    seed: int,
    schedule: str,
) -> None:
    set_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=weight_decay)
    steps = (len(train_idx) + batch_size - 1) // batch_size
    if schedule == "onecycle":
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            epochs=epochs,
            steps_per_epoch=steps,
            pct_start=0.15,
            div_factor=10,
            final_div_factor=100,
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-5
        )

    for epoch in range(epochs):
        model.train()
        perm = train_idx[torch.randperm(len(train_idx), device="cpu").numpy()]
        total = 0.0
        started = time.time()
        for start in range(0, len(train_idx), batch_size):
            idx = perm[start : start + batch_size]
            xb = feature_tensor[idx].to(device, non_blocking=False)
            yb = y_norm[idx].to(device, non_blocking=False)
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += float(loss.detach().cpu()) * len(idx)
        print(
            f"    {schedule} epoch {epoch + 1:02d}/{epochs:02d} "
            f"train_mse_normalized={total / len(train_idx):.6f} "
            f"time={time.time() - started:.2f}s",
            flush=True,
        )
    torch.mps.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="gru_w96")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--epochs1", type=int, default=None)
    parser.add_argument("--epochs2", type=int, default=None)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS 不可用；请在允许访问 Apple GPU 的环境中运行。")
    device = torch.device(args.device)
    set_seed(args.seed)
    cfg = dict(PRESETS[args.preset])
    if args.epochs1 is not None:
        cfg["epochs1"] = args.epochs1
    if args.epochs2 is not None:
        cfg["epochs2"] = args.epochs2
    tag = args.tag or args.preset

    fold_id = np.load(result_file(RESULTS, "metadata", "oof_splits.npz"))["fold_id"]
    train_idx = np.flatnonzero(fold_id != args.fold)
    val_idx = np.flatnonzero(fold_id == args.fold)
    raw_x = np.load(ROOT / "data" / "学生包" / "train_x.npy").astype(np.float32)
    raw_y = np.load(ROOT / "data" / "学生包" / "train_y.npy").astype(np.float32)
    raw_train, y_train = raw_x[train_idx], raw_y[train_idx]
    stats = v1.fit_feature_stats(raw_train, "gru_b")
    print(f"构建/标准化 {len(raw_x)} 个样本的 160 维特征 ...", flush=True)
    started_features = time.time()
    features = build_all_features(raw_x, stats)
    feature_tensor = torch.from_numpy(features)
    print(f"特征准备完成，用时 {time.time() - started_features:.1f}s", flush=True)
    y_mean, y_std = float(y_train.mean()), float(y_train.std())
    y_norm = torch.from_numpy(np.ascontiguousarray((raw_y - y_mean) / y_std))
    model = build_model(args.preset, cfg).to(device)
    print(
        f"preset={args.preset} tag={tag} fold={args.fold} "
        f"params={sum(p.numel() for p in model.parameters())} device={device}",
        flush=True,
    )

    if cfg["epochs1"] > 0:
        train_stage(
            model,
            feature_tensor,
            y_norm,
            train_idx,
            cfg["epochs1"],
            cfg["max_lr"],
            cfg["wd1"],
            device,
            args.batch_size,
            args.seed + 1,
            "onecycle",
        )
    if cfg["epochs2"] > 0:
        train_stage(
            model,
            feature_tensor,
            y_norm,
            train_idx,
            cfg["epochs2"],
            cfg["fine_lr"],
            cfg["wd2"],
            device,
            args.batch_size,
            args.seed + 2,
            "cosine",
        )

    pred = evaluate(model, feature_tensor, raw_y, val_idx, y_mean, y_std, device)
    result = metrics(pred, raw_y[val_idx])
    np.save(
        result_file(RESULTS, "screening", f"{tag}_fold{args.fold}_pred.npy"), pred
    )
    result_file(RESULTS, "screening", f"{tag}_fold{args.fold}.json").write_text(
        json.dumps(
            {
                "tag": tag,
                "preset": args.preset,
                "fold": args.fold,
                "seed": args.seed,
                "config": cfg,
                "metrics": result,
                "params": sum(p.numel() for p in model.parameters()),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    torch.save(
        {"state": model.state_dict(), "config": cfg, "preset": args.preset},
        result_file(RESULTS, "screening", f"{tag}_fold{args.fold}.pt"),
    )
    print(
        f"RESULT {tag} fold={args.fold} MSE={result['mse']:.6f} "
        f"RMSE={result['rmse']:.6f} MAE={result['mae']:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
