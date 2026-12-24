#!/usr/bin/env python3
"""实验四第二版：固定 5 折折外评估与候选模型筛选框架。

本脚本不修改第一版 `oil_temperature_forecast.py`。所有模型使用同一份
随机 5 折划分；每一折只在该折训练部分拟合参数和标准化统计量，并保存
验证部分的完整 96 步预测。五折完成后聚合为形状 (13673, 96) 的折外预测。

已实现的候选模型
----------------
- linear_lag    : 与 v1 同结构的 32 通道完整滞后核岭回归
- lightgbm      : 81 维因果摘要特征 + L1 目标梯度提升树
- tcn           : 160 维多尺度特征上的膨胀因果时间卷积网络
- state_residual: 教师强制 + 计划采样的自回归残差状态空间模型
- v1_gru_b      : 复用 v1 的 GRU-B 原结构和训练调度逐折重训

所有折外文件直接保存在 `results/iteration-02-oof-framework/<模型>_oof.npy`。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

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
import oil_temperature_forecast as v1  # noqa: E402  (只读复用第一版特征和结构)


SEQUENCE_LENGTH = 168
HISTORY_LENGTH = 72
HORIZON = 96
N_SAMPLES = 13673
ALL_MODELS = ("linear_lag", "lightgbm", "tcn", "state_residual", "v1_gru_b")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    error = pred.astype(np.float64) - target.astype(np.float64)
    centered = error.reshape(-1, HORIZON)
    centered = centered - centered.mean(axis=1, keepdims=True)
    acf1 = float(np.mean(centered[:, :-1] * centered[:, 1:]) / np.mean(centered**2))
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean()),
        "residual_acf_lag1": acf1,
    }


def ensure_splits(v2_dir: Path, n_splits: int, seed: int) -> np.ndarray:
    path = result_file(v2_dir, "metadata", "oof_splits.npz")
    if path.exists():
        data = np.load(path)
        fold_id = data["fold_id"]
        if data["n_splits"].item() != n_splits or data["seed"].item() != seed:
            raise ValueError("已存在的 oof_splits.npz 与当前折数或种子不一致。")
        return fold_id

    # 用标准库复刻 sklearn KFold(shuffle=True, random_state=seed)，避免额外依赖。
    rng = np.random.RandomState(seed)
    perm = rng.permutation(N_SAMPLES)
    fold_id = np.full(N_SAMPLES, -1, dtype=np.int8)
    splits = np.array_split(perm, n_splits)
    for fold, val_indices in enumerate(splits):
        fold_id[val_indices] = fold
    if not np.all(fold_id >= 0):
        raise RuntimeError("折划分未覆盖全部样本。")
    np.savez(
        path,
        fold_id=fold_id,
        n_splits=np.array(n_splits, dtype=np.int32),
        seed=np.array(seed, dtype=np.int64),
    )
    return fold_id


def fold_arrays(fold_id: np.ndarray, fold: int) -> tuple[np.ndarray, np.ndarray]:
    val_idx = np.flatnonzero(fold_id == fold)
    train_idx = np.flatnonzero(fold_id != fold)
    return train_idx, val_idx


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)


def fold_result_path(v2_dir: Path, model_name: str, fold: int) -> Path:
    return result_file(v2_dir, "model-artifacts", model_name, f"fold_{fold}.npz")


def save_fold_prediction(
    v2_dir: Path,
    model_name: str,
    fold: int,
    val_idx: np.ndarray,
    pred: np.ndarray,
    target: np.ndarray,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = fold_result_path(v2_dir, model_name, fold)
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics = compute_metrics(pred, target)
    payload: dict[str, Any] = {
        "val_indices": val_idx.astype(np.int32),
        "prediction": pred.astype(np.float32),
        "metrics_json": np.array(json.dumps(metrics, ensure_ascii=False)),
    }
    if extra:
        payload.update(extra)
    np.savez_compressed(path, **payload)
    return metrics


def aggregate_oof(
    v2_dir: Path,
    model_name: str,
    raw_y: np.ndarray,
    fold_id: np.ndarray,
    n_splits: int,
) -> dict[str, Any]:
    oof = np.full((len(raw_y), HORIZON), np.nan, dtype=np.float32)
    fold_metrics = []
    for fold in range(n_splits):
        path = fold_result_path(v2_dir, model_name, fold)
        if not path.exists():
            raise FileNotFoundError(f"缺少折结果: {path}")
        with np.load(path, allow_pickle=True) as data:
            idx = data["val_indices"]
            pred = data["prediction"]
            if "metrics_json" in data:
                metrics = json.loads(str(data["metrics_json"].item()))
            elif "metrics" in data:
                metrics = dict(data["metrics"].item())
            else:
                metrics = compute_metrics(pred, raw_y[idx])
        if not np.all(fold_id[idx] == fold):
            raise ValueError(f"{model_name} fold {fold} 的验证索引与固定划分不一致。")
        if not np.isfinite(pred).all():
            raise FloatingPointError(f"{model_name} fold {fold} 含非有限预测。")
        oof[idx] = pred
        fold_metrics.append(metrics)
    if np.isnan(oof).any():
        raise RuntimeError(f"{model_name} 的 OOF 矩阵未覆盖全部样本。")
    overall = compute_metrics(oof, raw_y)
    oof_path = result_file(v2_dir, "oof-predictions", f"{model_name}_oof.npy")
    np.save(oof_path, oof)
    try:
        oof_reference = oof_path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        # 自定义输出目录可位于仓库之外；元数据只记录文件名，避免泄露本机路径。
        oof_reference = oof_path.name
    summary = {
        "model": model_name,
        "shape": list(oof.shape),
        "dtype": str(oof.dtype),
        "overall": overall,
        "folds": fold_metrics,
        "oof_path": oof_reference,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    write_json(
        result_file(v2_dir, "oof-predictions", f"{model_name}_metrics.json"),
        summary,
    )
    return summary


# ---------------------------------------------------------------------------
# Model 1: exact v1 linear full-lag ridge
# ---------------------------------------------------------------------------


def run_linear_lag(
    v2_dir: Path,
    raw_x: np.ndarray,
    raw_y: np.ndarray,
    fold_id: np.ndarray,
    folds: list[int],
    args: argparse.Namespace,
) -> None:
    for fold in folds:
        result_path = fold_result_path(v2_dir, "linear_lag", fold)
        if result_path.exists() and not args.overwrite:
            print(f"[linear_lag][fold {fold}] 已存在，跳过。", flush=True)
            continue
        train_idx, val_idx = fold_arrays(fold_id, fold)
        started = time.time()
        weights, intercept = v1.fit_linear_lag_model(
            raw_x[train_idx], raw_y[train_idx], ridge=1e4, chunk_size=512
        )
        pred = v1.predict_linear_lag_model(weights, intercept, raw_x[val_idx], batch_size=128)
        np.savez(
            result_file(
                v2_dir, "model-artifacts", "linear_lag", f"model_fold_{fold}.npz"
            ),
            weights=weights,
            intercept=np.array(intercept, dtype=np.float64),
            ridge=np.array(1e4, dtype=np.float64),
        )
        metrics = save_fold_prediction(
            v2_dir, "linear_lag", fold, val_idx, pred, raw_y[val_idx]
        )
        print(
            f"[linear_lag][fold {fold}] mae={metrics['mae']:.5f} "
            f"rmse={metrics['rmse']:.5f} time={time.time() - started:.1f}s",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Model 2: LightGBM on a compact causal feature summary
# ---------------------------------------------------------------------------


def lightgbm_feature_batch(raw_batch: np.ndarray) -> np.ndarray:
    """返回 (B, 96, 81) 的无泄漏特征：32 当前非线性 + 48 EMA + 1 预测步。"""
    arr = v1.fill_running_mode(raw_batch)
    base = v1.raw_feature_rich(arr)
    load, cool, dist, amb, mode, aux = (arr[:, :, k] for k in range(6))
    streams = np.stack(
        [
            load, cool, dist, amb, mode, aux,
            load**2, load**3, mode * load, cool * load, aux**2, mode * aux,
        ],
        axis=2,
    ).astype(np.float32)
    current = base[:, HISTORY_LENGTH:SEQUENCE_LENGTH, :]
    blocks = [current]
    for tau in v1.EMA_TAUS:
        alpha = np.float32(1.0 - np.exp(-1.0 / tau))
        keep = np.float32(1.0) - alpha
        ema = np.empty_like(streams)
        ema[:, 0] = streams[:, 0]
        for t in range(1, SEQUENCE_LENGTH):
            ema[:, t] = alpha * streams[:, t] + keep * ema[:, t - 1]
        blocks.append(ema[:, HISTORY_LENGTH:SEQUENCE_LENGTH, :])
    horizon = np.broadcast_to(
        (np.arange(HORIZON, dtype=np.float32) / np.float32(HORIZON - 1))[None, :, None],
        (len(raw_batch), HORIZON, 1),
    )
    return np.concatenate([*blocks, horizon], axis=2).astype(np.float32)


def build_lightgbm_matrix(
    raw: np.ndarray, chunk_size: int = 384
) -> np.ndarray:
    n_samples = len(raw)
    matrix = np.empty((n_samples * HORIZON, 81), dtype=np.float32)
    for start in range(0, n_samples, chunk_size):
        stop = min(start + chunk_size, n_samples)
        feat = lightgbm_feature_batch(raw[start:stop])
        matrix[start * HORIZON : stop * HORIZON] = feat.reshape(-1, 81)
    return matrix


def run_lightgbm(
    v2_dir: Path,
    raw_x: np.ndarray,
    raw_y: np.ndarray,
    fold_id: np.ndarray,
    folds: list[int],
    args: argparse.Namespace,
) -> None:
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise RuntimeError("需要 LightGBM；请先安装 requirements.txt 中的依赖。") from exc

    params = {
        "objective": "l1",
        "metric": "l1",
        "learning_rate": args.lgb_lr,
        "num_leaves": args.lgb_leaves,
        "min_data_in_leaf": 80,
        "feature_fraction": 0.82,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "lambda_l2": 2.0,
        "max_bin": 127,
        "num_threads": args.threads,
        "verbosity": -1,
        "seed": args.seed,
        "force_col_wise": True,
    }
    for fold in folds:
        result_path = fold_result_path(v2_dir, "lightgbm", fold)
        if result_path.exists() and not args.overwrite:
            print(f"[lightgbm][fold {fold}] 已存在，跳过。", flush=True)
            continue
        train_idx, val_idx = fold_arrays(fold_id, fold)
        started = time.time()
        print(f"[lightgbm][fold {fold}] 构造训练矩阵 ...", flush=True)
        x_train = build_lightgbm_matrix(raw_x[train_idx])
        y_train = raw_y[train_idx].reshape(-1)
        print(
            f"[lightgbm][fold {fold}] 训练矩阵 {x_train.shape}，训练 {args.lgb_rounds} 轮 ...",
            flush=True,
        )
        dataset = lgb.Dataset(
            x_train,
            label=y_train,
            feature_name=[f"f{i:03d}" for i in range(x_train.shape[1])],
            free_raw_data=False,
        )
        booster = lgb.train(params, dataset, num_boost_round=args.lgb_rounds)
        booster.save_model(
            str(result_file(v2_dir, "model-artifacts", "lightgbm", f"fold_{fold}.txt")),
            num_iteration=booster.best_iteration or args.lgb_rounds,
        )
        del x_train, y_train, dataset
        x_val = build_lightgbm_matrix(raw_x[val_idx])
        pred = booster.predict(x_val, num_iteration=booster.best_iteration or args.lgb_rounds)
        pred = pred.reshape(len(val_idx), HORIZON).astype(np.float32)
        metrics = save_fold_prediction(
            v2_dir, "lightgbm", fold, val_idx, pred, raw_y[val_idx]
        )
        print(
            f"[lightgbm][fold {fold}] mae={metrics['mae']:.5f} "
            f"rmse={metrics['rmse']:.5f} time={time.time() - started:.1f}s",
            flush=True,
        )
        del x_val, booster


# ---------------------------------------------------------------------------
# Shared neural utilities
# ---------------------------------------------------------------------------


def neural_stats_and_targets(
    raw_train: np.ndarray, y_train: np.ndarray, version: str
) -> tuple[dict[str, np.ndarray], float, float]:
    stats = v1.fit_feature_stats(raw_train, version)
    return stats, float(y_train.mean()), float(y_train.std())


def neural_batch(
    raw_batch: np.ndarray, version: str, stats: dict[str, np.ndarray]
) -> torch.Tensor:
    feat = v1.transformed_features(raw_batch, version, stats)
    return torch.from_numpy(np.ascontiguousarray(feat))


@torch.no_grad()
def predict_neural(
    model: nn.Module,
    raw: np.ndarray,
    version: str,
    stats: dict[str, np.ndarray],
    y_mean: float,
    y_std: float,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    parts = []
    for start in range(0, len(raw), batch_size):
        x = neural_batch(raw[start : start + batch_size], version, stats)
        parts.append(model(x).cpu().numpy() * y_std + y_mean)
    pred = np.concatenate(parts, axis=0).astype(np.float32)
    if not np.isfinite(pred).all():
        raise FloatingPointError("神经模型输出包含非有限数值。")
    return pred


# ---------------------------------------------------------------------------
# Model 3: dilated causal temporal convolutional network
# ---------------------------------------------------------------------------


class CausalConvBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.padding = 2 * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        y = F.pad(x, (self.padding, 0))
        y = self.conv(y)
        y = F.gelu(y)
        y = self.dropout(y)
        return residual + y


class TCNForecaster(nn.Module):
    def __init__(
        self,
        input_size: int = 160,
        channels: int = 64,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.inp = nn.Conv1d(input_size, channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            [CausalConvBlock(channels, d, dropout) for d in dilations]
        )
        self.head = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(channels, 1, kernel_size=1),
        )
        self.skip = nn.Linear(input_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x.transpose(1, 2)
        h = F.gelu(self.inp(z))
        for block in self.blocks:
            h = block(h)
        seq_pred = self.head(h).squeeze(1)[:, HISTORY_LENGTH:SEQUENCE_LENGTH]
        skip_pred = self.skip(x[:, HISTORY_LENGTH:SEQUENCE_LENGTH, :]).squeeze(-1)
        return seq_pred + skip_pred


def train_tcn_fold(
    raw_train: np.ndarray,
    y_train: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any]]:
    set_seed(args.seed)
    stats, y_mean, y_std = neural_stats_and_targets(raw_train, y_train, "gru_b")
    model = TCNForecaster(
        channels=args.tcn_channels,
        dilations=(1, 2, 4, 8, 16, 32),
        dropout=args.tcn_dropout,
    )
    model.y_mean = y_mean
    model.y_std = y_std
    y_norm = torch.from_numpy(np.ascontiguousarray((y_train - y_mean) / y_std))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.tcn_lr, weight_decay=2e-4)
    steps = (len(raw_train) + args.batch_size - 1) // args.batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.tcn_lr,
        epochs=args.tcn_epochs,
        steps_per_epoch=steps,
        pct_start=0.15,
        div_factor=10,
        final_div_factor=100,
    )
    started = time.time()
    for epoch in range(args.tcn_epochs):
        model.train()
        perm = torch.randperm(len(raw_train))
        epoch_loss = 0.0
        for start in range(0, len(raw_train), args.batch_size):
            idx = perm[start : start + args.batch_size].numpy()
            xb = neural_batch(raw_train[idx], "gru_b", stats)
            yb = y_norm[idx]
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.detach()) * len(idx)
        print(
            f"    epoch {epoch + 1:02d}/{args.tcn_epochs} "
            f"train_rmse={math.sqrt(epoch_loss / len(raw_train)) * y_std:.4f}",
            flush=True,
        )
    return np.empty((0, HORIZON), dtype=np.float32), {
        "stats": stats,
        "y_mean": y_mean,
        "y_std": y_std,
        "state": copy.deepcopy(model.state_dict()),
        "best_epoch": args.tcn_epochs - 1,
        "elapsed": time.time() - started,
    }


def run_tcn(
    v2_dir: Path,
    raw_x: np.ndarray,
    raw_y: np.ndarray,
    fold_id: np.ndarray,
    folds: list[int],
    args: argparse.Namespace,
) -> None:
    for fold in folds:
        result_path = fold_result_path(v2_dir, "tcn", fold)
        if result_path.exists() and not args.overwrite:
            print(f"[tcn][fold {fold}] 已存在，跳过。", flush=True)
            continue
        train_idx, val_idx = fold_arrays(fold_id, fold)
        started = time.time()
        _, info = train_tcn_fold(
            raw_x[train_idx], raw_y[train_idx], args
        )
        torch.save(
            {
                "state": info["state"],
                "stats": info["stats"],
                "y_mean": info["y_mean"],
                "y_std": info["y_std"],
                "best_epoch": info["best_epoch"],
                "args": {
                    "channels": args.tcn_channels,
                    "dropout": args.tcn_dropout,
                    "lr": args.tcn_lr,
                    "epochs": args.tcn_epochs,
                },
            },
            result_file(v2_dir, "model-artifacts", "tcn", f"fold_{fold}.pt"),
        )
        # 固定使用 OneCycle 最后一轮状态，折外标签仅用于最终评估。
        model = TCNForecaster(
            channels=args.tcn_channels,
            dilations=(1, 2, 4, 8, 16, 32),
            dropout=args.tcn_dropout,
        )
        model.load_state_dict(info["state"])
        pred = predict_neural(
            model,
            raw_x[val_idx],
            "gru_b",
            info["stats"],
            info["y_mean"],
            info["y_std"],
        )
        metrics = save_fold_prediction(v2_dir, "tcn", fold, val_idx, pred, raw_y[val_idx])
        print(
            f"[tcn][fold {fold}] best_epoch={info['best_epoch'] + 1} "
            f"mae={metrics['mae']:.5f} rmse={metrics['rmse']:.5f} "
            f"time={time.time() - started:.1f}s",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Model 4: teacher-forced autoregressive residual state-space model
# ---------------------------------------------------------------------------


class StateResidualForecaster(nn.Module):
    """TCN 给出全局基准预测，GRUCell 递推学习相邻油温残差状态。"""

    def __init__(
        self,
        input_size: int = 32,
        context_size: int = 64,
        hidden_size: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.inp = nn.Conv1d(input_size, context_size, kernel_size=1)
        self.context_blocks = nn.ModuleList(
            [CausalConvBlock(context_size, d, dropout) for d in (1, 2, 4, 8, 16, 32)]
        )
        self.base_head = nn.Sequential(
            nn.Conv1d(context_size, context_size, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(context_size, 1, kernel_size=1),
        )
        self.base_skip = nn.Linear(input_size, 1)
        self.hidden_size = hidden_size
        self.cell = nn.GRUCell(
            input_size + context_size + 2,
            hidden_size,
        )
        self.residual_head = nn.Sequential(
            nn.Linear(hidden_size + context_size + 2, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 1),
        )
        # 从“残差为零”的 TCN 基准开始训练，避免自回归分支在初期破坏主干。
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)
        self.dropout = nn.Dropout(dropout)
        self.y_mean = 0.0
        self.y_std = 1.0

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = x.transpose(1, 2)
        h = F.gelu(self.inp(z))
        for block in self.context_blocks:
            h = block(h)
        context = h.transpose(1, 2)  # B, T, C
        base = self.base_head(h).squeeze(1) + self.base_skip(x).squeeze(-1)
        return base, context, x

    def decode(
        self,
        base: torch.Tensor,
        context: torch.Tensor,
        x: torch.Tensor,
        true_y_norm: torch.Tensor | None = None,
        teacher_prob: float = 1.0,
        y_mean: float = 0.0,
        y_std: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = x.shape[0]
        hidden = torch.zeros(
            batch, self.hidden_size, device=x.device, dtype=x.dtype
        )
        outputs = []
        base_outputs = []
        for step in range(HORIZON):
            t = HISTORY_LENGTH + step
            # base 与 TCN 一致，直接在标准化油温空间训练与输出。
            b_norm = base[:, t]
            cur_x = x[:, t, :]
            cur_ctx = context[:, t, :]
            if step == 0:
                prev_y_norm = b_norm
            else:
                prev_y_norm = next_prev_y_norm
            cell_input = torch.cat(
                [cur_x, cur_ctx, b_norm[:, None], prev_y_norm[:, None]], dim=1
            )
            hidden = self.cell(cell_input, hidden)
            residual_input = torch.cat(
                [hidden, cur_ctx, b_norm[:, None], prev_y_norm[:, None]], dim=1
            )
            residual_norm = self.residual_head(self.dropout(residual_input)).squeeze(-1)
            final_norm = b_norm + residual_norm
            outputs.append(final_norm)
            base_outputs.append(b_norm)
            if step == HORIZON - 1:
                break
            if true_y_norm is not None and teacher_prob > 0.0:
                # 当前时刻的真实油温作为下一时刻递推的状态输入。
                if teacher_prob >= 1.0:
                    next_prev_y_norm = true_y_norm[:, step]
                else:
                    mask = (
                        torch.rand(batch, device=x.device) < teacher_prob
                    ).to(dtype=x.dtype)
                    next_prev_y_norm = (
                        mask * true_y_norm[:, step] + (1.0 - mask) * final_norm
                    )
            else:
                next_prev_y_norm = final_norm
        return torch.stack(outputs, dim=1), torch.stack(base_outputs, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base, context, features = self.encode(x)
        output_norm, _ = self.decode(
            base,
            context,
            features,
            y_mean=self.y_mean,
            y_std=self.y_std,
        )
        return output_norm

    def forward_teacher(
        self,
        x: torch.Tensor,
        true_y_norm: torch.Tensor,
        teacher_prob: float,
        y_mean: float,
        y_std: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base, context, features = self.encode(x)
        output_norm, base_norm = self.decode(
            base,
            context,
            features,
            true_y_norm=true_y_norm,
            teacher_prob=teacher_prob,
            y_mean=y_mean,
            y_std=y_std,
        )
        return output_norm, base_norm


def state_batch(
    raw_batch: np.ndarray, stats: dict[str, np.ndarray]
) -> torch.Tensor:
    arr = v1.fill_running_mode(raw_batch)
    base = v1.raw_feature_rich(arr)
    base = (base - stats["mean"][:, :, :32]) / stats["std"][:, :, :32]
    return torch.from_numpy(np.ascontiguousarray(base.astype(np.float32)))


@torch.no_grad()
def predict_state(
    model: StateResidualForecaster,
    raw: np.ndarray,
    stats: dict[str, np.ndarray],
    y_mean: float,
    y_std: float,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    model.y_mean = y_mean
    model.y_std = y_std
    parts = []
    for start in range(0, len(raw), batch_size):
        x = state_batch(raw[start : start + batch_size], stats)
        pred_norm = model(x)
        parts.append(pred_norm.cpu().numpy() * y_std + y_mean)
    return np.concatenate(parts, axis=0).astype(np.float32)


def train_state_fold(
    raw_train: np.ndarray,
    y_train: np.ndarray,
    raw_val: np.ndarray,
    y_val: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any]]:
    set_seed(args.seed)
    stats = v1.fit_feature_stats(raw_train, "gru_b")
    # 只需前 32 个基础特征统计量，但复用 v1 的严格训练集统计函数。
    stats = {"mean": stats["mean"][:, :, :32], "std": stats["std"][:, :, :32]}
    y_mean, y_std = float(y_train.mean()), float(y_train.std())
    y_norm = torch.from_numpy(np.ascontiguousarray((y_train - y_mean) / y_std))
    model = StateResidualForecaster(
        input_size=32,
        context_size=args.state_channels,
        hidden_size=args.state_hidden,
        dropout=args.state_dropout,
    )
    model.y_mean = y_mean
    model.y_std = y_std
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.state_lr, weight_decay=2e-4)
    steps = (len(raw_train) + args.batch_size - 1) // args.batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.state_lr,
        epochs=args.state_epochs,
        steps_per_epoch=steps,
        pct_start=0.15,
        div_factor=10,
        final_div_factor=100,
    )
    started = time.time()
    for epoch in range(args.state_epochs):
        model.train()
        # 前 20% 轮完全教师强制，随后线性退火至 0；验证始终自由滚动。
        progress = epoch / max(args.state_epochs - 1, 1)
        if progress < 0.2:
            teacher_prob = 1.0
        else:
            teacher_prob = max(0.0, 1.0 - (progress - 0.2) / 0.55)
        perm = torch.randperm(len(raw_train))
        epoch_loss = 0.0
        for start in range(0, len(raw_train), args.batch_size):
            idx = perm[start : start + args.batch_size].numpy()
            xb = state_batch(raw_train[idx], stats)
            yb = y_norm[idx]
            pred_norm, base_norm = model.forward_teacher(
                xb, yb, teacher_prob, y_mean, y_std
            )
            loss = F.mse_loss(pred_norm, yb) + 0.2 * F.mse_loss(base_norm, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.detach()) * len(idx)
        print(
            f"    epoch {epoch + 1:02d}/{args.state_epochs} "
            f"teacher={teacher_prob:.2f} "
            f"train_loss={epoch_loss / len(raw_train):.5f}",
            flush=True,
        )
    # 固定使用退火到自由滚动后的最后一轮状态；折外标签只参与最终评估。
    pred = predict_state(model, raw_val, stats, y_mean, y_std)
    return pred, {
        "stats": stats,
        "y_mean": y_mean,
        "y_std": y_std,
        "state": copy.deepcopy(model.state_dict()),
        "best_epoch": args.state_epochs - 1,
        "elapsed": time.time() - started,
    }


def run_state_residual(
    v2_dir: Path,
    raw_x: np.ndarray,
    raw_y: np.ndarray,
    fold_id: np.ndarray,
    folds: list[int],
    args: argparse.Namespace,
) -> None:
    for fold in folds:
        result_path = fold_result_path(v2_dir, "state_residual", fold)
        if result_path.exists() and not args.overwrite:
            print(f"[state_residual][fold {fold}] 已存在，跳过。", flush=True)
            continue
        train_idx, val_idx = fold_arrays(fold_id, fold)
        started = time.time()
        pred, info = train_state_fold(
            raw_x[train_idx],
            raw_y[train_idx],
            raw_x[val_idx],
            raw_y[val_idx],
            args,
        )
        torch.save(
            {
                "state": info["state"],
                "stats": info["stats"],
                "y_mean": info["y_mean"],
                "y_std": info["y_std"],
                "best_epoch": info["best_epoch"],
                "args": {
                    "channels": args.state_channels,
                    "hidden": args.state_hidden,
                    "dropout": args.state_dropout,
                    "lr": args.state_lr,
                    "epochs": args.state_epochs,
                },
            },
            result_file(
                v2_dir, "model-artifacts", "state_residual", f"fold_{fold}.pt"
            ),
        )
        metrics = save_fold_prediction(
            v2_dir, "state_residual", fold, val_idx, pred, raw_y[val_idx]
        )
        print(
            f"[state_residual][fold {fold}] best_epoch={info['best_epoch'] + 1} "
            f"mae={metrics['mae']:.5f} rmse={metrics['rmse']:.5f} "
            f"acf1={metrics['residual_acf_lag1']:.4f} "
            f"time={time.time() - started:.1f}s",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Optional model 5: exact v1 GRU-B retrained per fold
# ---------------------------------------------------------------------------


def run_v1_gru_b(
    v2_dir: Path,
    raw_x: np.ndarray,
    raw_y: np.ndarray,
    fold_id: np.ndarray,
    folds: list[int],
    args: argparse.Namespace,
) -> None:
    for fold in folds:
        result_path = fold_result_path(v2_dir, "v1_gru_b", fold)
        if result_path.exists() and not args.overwrite:
            print(f"[v1_gru_b][fold {fold}] 已存在，跳过。", flush=True)
            continue
        train_idx, val_idx = fold_arrays(fold_id, fold)
        started = time.time()
        raw_train, y_train = raw_x[train_idx], raw_y[train_idx]
        stats = v1.fit_feature_stats(raw_train, "gru_b")
        y_mean, y_std = float(y_train.mean()), float(y_train.std())
        v1.Y_TRAIN_MEAN = y_mean
        v1.Y_TRAIN_STD = y_std
        model = v1.GRUForecaster(160, preproject=True)
        print(f"[v1_gru_b][fold {fold}] 第一阶段 ...", flush=True)
        v1.train_gru_stage(
            model,
            raw_train,
            y_train,
            "gru_b",
            stats,
            epochs=args.v1_epochs_b,
            max_lr=2.5e-3,
            weight_decay=2e-4,
            schedule="onecycle",
            seed=args.seed + fold * 10 + 1,
        )
        if args.v1_epochs_b_finetune > 0:
            print(f"[v1_gru_b][fold {fold}] 精调阶段 ...", flush=True)
            v1.train_gru_stage(
                model,
                raw_train,
                y_train,
                "gru_b",
                stats,
                epochs=args.v1_epochs_b_finetune,
                max_lr=7e-4,
                weight_decay=3e-4,
                schedule="cosine",
                seed=args.seed + fold * 10 + 2,
            )
        pred = v1.predict_gru(
            model, raw_x[val_idx], "gru_b", stats, y_mean, y_std, batch_size=512
        )
        torch.save(
            {
                "state": copy.deepcopy(model.state_dict()),
                "stats": stats,
                "y_mean": y_mean,
                "y_std": y_std,
                "fold": fold,
            },
            result_file(v2_dir, "model-artifacts", "v1_gru_b", f"fold_{fold}.pt"),
        )
        metrics = save_fold_prediction(
            v2_dir, "v1_gru_b", fold, val_idx, pred, raw_y[val_idx]
        )
        print(
            f"[v1_gru_b][fold {fold}] mae={metrics['mae']:.5f} "
            f"rmse={metrics['rmse']:.5f} time={time.time() - started:.1f}s",
            flush=True,
        )


def parse_folds(text: str, n_splits: int) -> list[int]:
    if text.lower() == "all":
        return list(range(n_splits))
    folds = [int(part) for part in text.split(",") if part.strip()]
    if any(fold < 0 or fold >= n_splits for fold in folds):
        raise ValueError("--folds 超出范围。")
    return folds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-dir", type=Path, default=RESULTS)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "学生包")
    parser.add_argument("--models", default="linear_lag,lightgbm,tcn,state_residual")
    parser.add_argument("--folds", default="all", help="all 或逗号分隔的折号，如 0,1")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256)

    parser.add_argument("--lgb-rounds", type=int, default=220)
    parser.add_argument("--lgb-lr", type=float, default=0.05)
    parser.add_argument("--lgb-leaves", type=int, default=63)

    parser.add_argument("--tcn-epochs", type=int, default=26)
    parser.add_argument("--tcn-channels", type=int, default=64)
    parser.add_argument("--tcn-dropout", type=float, default=0.1)
    parser.add_argument("--tcn-lr", type=float, default=1.2e-3)

    parser.add_argument("--state-epochs", type=int, default=28)
    parser.add_argument("--state-channels", type=int, default=64)
    parser.add_argument("--state-hidden", type=int, default=64)
    parser.add_argument("--state-dropout", type=float, default=0.1)
    parser.add_argument("--state-lr", type=float, default=1.2e-3)

    parser.add_argument("--v1-epochs-b", type=int, default=40)
    parser.add_argument("--v1-epochs-b-finetune", type=int, default=20)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    args.v2_dir.mkdir(parents=True, exist_ok=True)

    fold_id = ensure_splits(args.v2_dir, args.n_splits, args.seed)
    folds = parse_folds(args.folds, args.n_splits)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in models if m not in ALL_MODELS]
    if unknown:
        raise ValueError(f"未知模型: {unknown}；可选 {ALL_MODELS}")

    raw_x = np.load(args.data_dir / "train_x.npy").astype(np.float32)
    raw_y = np.load(args.data_dir / "train_y.npy").astype(np.float32)
    if raw_x.shape != (N_SAMPLES, SEQUENCE_LENGTH, 6) or raw_y.shape != (N_SAMPLES, HORIZON):
        raise ValueError("训练数组尺寸不符合题目约定。")

    print(
        f"v2 目录: {args.v2_dir}\n"
        f"折划分: {args.n_splits} 折，种子 {args.seed}，本次折 {folds}\n"
        f"候选模型: {models}",
        flush=True,
    )
    runners = {
        "linear_lag": run_linear_lag,
        "lightgbm": run_lightgbm,
        "tcn": run_tcn,
        "state_residual": run_state_residual,
        "v1_gru_b": run_v1_gru_b,
    }
    for model_name in models:
        print(f"\n========== {model_name} ==========", flush=True)
        model_started = time.time()
        runners[model_name](args.v2_dir, raw_x, raw_y, fold_id, folds, args)
        # 只有五折结果都存在时才聚合完整 OOF。
        if all(fold_result_path(args.v2_dir, model_name, k).exists() for k in range(args.n_splits)):
            summary = aggregate_oof(args.v2_dir, model_name, raw_y, fold_id, args.n_splits)
            print(
                f"[{model_name}] OOF MAE={summary['overall']['mae']:.6f} "
                f"RMSE={summary['overall']['rmse']:.6f} "
                f"acf1={summary['overall']['residual_acf_lag1']:.4f}",
                flush=True,
            )
        else:
            print(f"[{model_name}] 当前只完成部分折，暂未生成完整 OOF。", flush=True)
        print(f"[{model_name}] 总用时 {time.time() - model_started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
