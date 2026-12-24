#!/usr/bin/env python3
"""实验四：根据调度计划预测变压器未来 96 小时仿真油温。

主要流程
--------
1. 将第 5 列稀疏的运行模式指令逐行前向填充为当前有效模式。
2. 对每个样本独立构造负荷非线性、模式交互和多时间尺度指数平均特征。
3. 训练两个不同输入表示的因果 GRU，以及一个完整滞后核岭回归模型。
4. 按验证集确定的固定权重融合，输出与原尺度一致的 96 步预测。

注意：特征标准化参数只由训练集估计；测试样本仅逐样本做确定性变换。
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

# 避免中小矩阵在线性代数库中使用过多线程造成调度开销。
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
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

SEQUENCE_LENGTH = 168
HISTORY_LENGTH = 72
HORIZON = 96
N_FEATURES = 6
EMA_TAUS = (3.0, 12.0, 48.0, 192.0)

# 由 11,000 个训练样本与 2,673 个留出验证样本确定。
ENSEMBLE_WEIGHTS = {"gru_a": 0.140, "gru_b": 0.817, "linear": 0.043}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fill_running_mode(raw: np.ndarray) -> np.ndarray:
    """把 v5 的稀疏指令转换为生效中的模式状态，不跨样本传播。"""
    arr = np.array(raw, dtype=np.float32, copy=True)
    mode = arr[:, :, 4].copy()
    if not np.all(np.isin(np.unique(mode[:, 0]), (-1.0, 1.0))):
        raise ValueError("v5 首行必须是初始模式 +1 或 -1。")
    for t in range(1, SEQUENCE_LENGTH):
        mode[:, t] = np.where(mode[:, t] == 0.0, mode[:, t - 1], mode[:, t])
    arr[:, :, 4] = mode
    return arr


def raw_feature_short(arr: np.ndarray) -> np.ndarray:
    """GRU-A 使用的 22 个逐小时特征。arr 的第 5 列已是有效模式。"""
    load, cool, dist, amb, mode, aux = (arr[:, :, k] for k in range(6))
    return np.stack(
        [
            load,
            cool,
            dist,
            amb,
            mode,
            aux,
            load**2,
            load**3,
            np.abs(load),
            mode * load,
            mode * cool,
            mode * dist,
            mode * amb,
            mode * aux,
            load * cool,
            mode * load**2,
            cool * amb,
            cool**2,
            np.tanh(load),
            np.tanh(aux),
            cool * dist,
            cool * aux,
        ],
        axis=2,
    ).astype(np.float32)


def raw_feature_rich(arr: np.ndarray) -> np.ndarray:
    """GRU-B 与滞后核模型共用的 32 个逐小时非线性特征。"""
    load, cool, dist, amb, mode, aux = (arr[:, :, k] for k in range(6))
    return np.stack(
        [
            load,
            cool,
            dist,
            amb,
            mode,
            aux,
            load**2,
            load**3,
            load**4,
            np.tanh(load),
            np.sin(load),
            np.abs(load),
            np.maximum(load, 0),
            aux**2,
            aux**3,
            np.tanh(aux),
            dist**2,
            amb**2,
            cool**2,
            mode * load,
            mode * cool,
            mode * dist,
            mode * amb,
            mode * aux,
            cool * load,
            cool * dist,
            cool * amb,
            cool * aux,
            cool * load**2,
            cool * aux**2,
            mode * load**2,
            mode * load**3,
        ],
        axis=2,
    ).astype(np.float32)


def build_raw_features(raw: np.ndarray, version: str) -> tuple[np.ndarray, np.ndarray | None]:
    """返回逐小时特征，以及 GRU-B 使用的因果多尺度 EMA 特征。"""
    arr = fill_running_mode(raw)
    if version == "gru_a":
        return raw_feature_short(arr), None
    if version != "gru_b":
        raise ValueError(f"未知特征版本: {version}")

    base = raw_feature_rich(arr)
    blocks = [base]
    for tau in EMA_TAUS:
        alpha = np.float32(1.0 - np.exp(-1.0 / tau))
        keep = np.float32(1.0) - alpha
        ema = np.empty_like(base)
        ema[:, 0] = base[:, 0]
        for t in range(1, SEQUENCE_LENGTH):
            ema[:, t] = alpha * base[:, t] + keep * ema[:, t - 1]
        blocks.append(ema)
    return base, np.concatenate(blocks, axis=2)


def transformed_features(
    raw: np.ndarray, version: str, stats: dict[str, np.ndarray] | None
) -> np.ndarray:
    """构造送入 GRU 的特征；stats 为 None 时返回未标准化特征。"""
    base, augmented = build_raw_features(raw, version)
    feat = base if augmented is None else augmented
    if stats is not None:
        feat = (feat - stats["mean"]) / stats["std"]
    return np.asarray(feat, dtype=np.float32)


def fit_feature_stats(raw: np.ndarray, version: str, chunk_size: int = 768) -> dict[str, np.ndarray]:
    """只用训练样本、按块精确计算逐特征均值与标准差。"""
    feature_count = 22 if version == "gru_a" else 160
    total = np.zeros(feature_count, dtype=np.float64)
    total_sq = np.zeros(feature_count, dtype=np.float64)
    count = 0
    for start in range(0, len(raw), chunk_size):
        feat = transformed_features(raw[start : start + chunk_size], version, None)
        x = feat.reshape(-1, feature_count).astype(np.float64)
        total += x.sum(axis=0)
        total_sq += np.square(x).sum(axis=0)
        count += len(x)
    mean = total / count
    variance = np.maximum(total_sq / count - mean**2, 1e-8)
    std = np.sqrt(variance)
    # 广播到 (样本, 时间, 特征)。
    return {
        "mean": mean.astype(np.float32)[None, None, :],
        "std": std.astype(np.float32)[None, None, :],
    }


class GRUForecaster(nn.Module):
    """因果序列到序列模型；只在有效时刻第 73～168 行输出预测。"""

    def __init__(self, input_size: int, preproject: bool) -> None:
        super().__init__()
        hidden_input = 96 if preproject else input_size
        self.inp: nn.Module = (
            nn.Sequential(nn.Linear(input_size, 96), nn.GELU())
            if preproject
            else nn.Identity()
        )
        self.gru = nn.GRU(
            input_size=hidden_input,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
        )
        self.head = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))
        self.skip = nn.Linear(input_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        future_input = x[:, HISTORY_LENGTH:SEQUENCE_LENGTH, :]
        hidden, _ = self.gru(self.inp(x))
        future_hidden = hidden[:, HISTORY_LENGTH:SEQUENCE_LENGTH, :]
        return self.head(future_hidden).squeeze(-1) + self.skip(future_input).squeeze(-1)


def model_input(
    raw_batch: np.ndarray, version: str, stats: dict[str, np.ndarray]
) -> torch.Tensor:
    feat = transformed_features(raw_batch, version, stats)
    return torch.from_numpy(np.ascontiguousarray(feat))


def train_gru_stage(
    model: GRUForecaster,
    raw_x: np.ndarray,
    y: np.ndarray,
    version: str,
    stats: dict[str, np.ndarray],
    *,
    epochs: int,
    max_lr: float,
    weight_decay: float,
    schedule: str,
    seed: int,
    batch_size: int = 256,
) -> float:
    """训练一个阶段并返回最后一个 epoch 的训练损失。"""
    set_seed(seed)
    y_mean = np.float32(Y_TRAIN_MEAN)
    y_std = np.float32(Y_TRAIN_STD)
    y_norm = torch.from_numpy(np.ascontiguousarray((y - y_mean) / y_std))

    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=weight_decay)
    steps_per_epoch = (len(raw_x) + batch_size - 1) // batch_size
    if schedule == "onecycle":
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=0.15,
            div_factor=10,
            final_div_factor=100,
        )
    elif schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-5
        )
    elif schedule == "cosine_cycle":
        # 与前期验证实验保持一致的 20 轮重启周期。
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=20, eta_min=1e-5
        )
    else:
        raise ValueError(f"未知调度器: {schedule}")

    last_loss = float("nan")
    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(len(raw_x))
        epoch_loss = 0.0
        start_time = time.time()
        for start in range(0, len(raw_x), batch_size):
            indices = permutation[start : start + batch_size].numpy()
            x_batch = model_input(raw_x[indices], version, stats)
            y_batch = y_norm[indices]
            prediction = model(x_batch)
            loss = F.mse_loss(prediction, y_batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.detach()) * len(indices)

        last_loss = epoch_loss / len(raw_x)
        rmse_original_scale = float(np.sqrt(last_loss) * y_std)
        print(
            f"  epoch {epoch + 1:02d}/{epochs:02d} "
            f"train_rmse={rmse_original_scale:.5f} "
            f"elapsed={time.time() - start_time:.1f}s",
            flush=True,
        )
    return last_loss


@torch.no_grad()
def predict_gru(
    model: GRUForecaster,
    raw: np.ndarray,
    version: str,
    stats: dict[str, np.ndarray],
    y_mean: float,
    y_std: float,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    outputs = []
    for start in range(0, len(raw), batch_size):
        x_batch = model_input(raw[start : start + batch_size], version, stats)
        normalized = model(x_batch).cpu().numpy()
        outputs.append(normalized * np.float32(y_std) + np.float32(y_mean))
    prediction = np.concatenate(outputs, axis=0).astype(np.float32)
    if not np.isfinite(prediction).all():
        raise FloatingPointError("GRU 预测包含非有限数值。")
    return prediction


def fit_linear_lag_model(
    raw: np.ndarray,
    y: np.ndarray,
    *,
    ridge: float = 1e4,
    chunk_size: int = 512,
) -> tuple[np.ndarray, float]:
    """用完整 0～167 小时滞后核拟合 32 个非线性特征。

    所有未来时刻共享同一组因果卷积核；通过充分统计量一次性求解，避免
    显式构造巨大的滞后设计矩阵。
    """
    channel_count = 32
    n_params = SEQUENCE_LENGTH * channel_count
    covariance = np.zeros((n_params, n_params), dtype=np.float64)
    cross = np.zeros((n_params, HORIZON), dtype=np.float64)
    feature_sum = np.zeros(n_params, dtype=np.float64)

    for start in range(0, len(raw), chunk_size):
        stop = min(start + chunk_size, len(raw))
        arr = fill_running_mode(raw[start:stop])
        feat = raw_feature_rich(arr)
        sequence = np.ascontiguousarray(
            np.transpose(feat, (1, 2, 0)).reshape(n_params, stop - start)
        ).astype(np.float64)
        covariance += sequence @ sequence.T
        cross += sequence @ y[start:stop].astype(np.float64)
        feature_sum += sequence.sum(axis=1)

    gram = np.zeros((n_params, n_params), dtype=np.float64)
    rhs = np.zeros(n_params, dtype=np.float64)
    intercept_cross = np.zeros(n_params, dtype=np.float64)
    for step in range(HORIZON):
        row = HISTORY_LENGTH + step
        reverse_indices = (
            np.arange(row, -1, -1)[:, None] * channel_count
            + np.arange(channel_count)[None, :]
        ).ravel()
        used = (row + 1) * channel_count
        gram[:used, :used] += covariance[np.ix_(reverse_indices, reverse_indices)]
        rhs[:used] += cross[reverse_indices, step]
        intercept_cross[:used] += feature_sum[reverse_indices]

    del covariance
    total_rows = len(raw) * HORIZON
    y_sum = float(y.astype(np.float64).sum())
    # 将截距显式放进法方程，保持与交叉验证实现一致并改善数值稳定性。
    normal = np.empty((n_params + 1, n_params + 1), dtype=np.float64)
    normal[:n_params, :n_params] = gram
    normal[:n_params, n_params] = intercept_cross
    normal[n_params, :n_params] = intercept_cross
    normal[n_params, n_params] = total_rows
    normal[np.arange(n_params), np.arange(n_params)] += ridge
    augmented_rhs = np.empty(n_params + 1, dtype=np.float64)
    augmented_rhs[:n_params] = rhs
    augmented_rhs[n_params] = y_sum
    solution = np.linalg.solve(normal, augmented_rhs)
    weights = solution[:n_params].astype(np.float32)
    intercept = float(solution[n_params])
    if not np.isfinite(weights).all() or not np.isfinite(intercept):
        raise FloatingPointError("滞后核模型参数包含非有限数值。")
    return weights, intercept


def predict_linear_lag_model(
    weights: np.ndarray,
    intercept: float,
    raw: np.ndarray,
    batch_size: int = 128,
) -> np.ndarray:
    channel_count = 32
    weights_matrix = weights.reshape(SEQUENCE_LENGTH, channel_count)
    outputs = []
    for start in range(0, len(raw), batch_size):
        stop = min(start + batch_size, len(raw))
        arr = fill_running_mode(raw[start:stop])
        feat = raw_feature_rich(arr)
        out = np.empty((stop - start, HORIZON), dtype=np.float32)
        for step in range(HORIZON):
            row = HISTORY_LENGTH + step
            # 行顺序为当前时刻、滞后 1 小时、……、最早可用时刻。
            sequence = feat[:, row::-1, :].reshape(stop - start, -1)
            out[:, step] = intercept + sequence @ weights[: (row + 1) * channel_count]
        outputs.append(out)
    prediction = np.concatenate(outputs, axis=0)
    if not np.isfinite(prediction).all():
        raise FloatingPointError("滞后核预测包含非有限数值。")
    return prediction


def regression_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    error = prediction.astype(np.float64) - target.astype(np.float64)
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean()),
    }


def write_submission(path: Path, sample_path: Path, prediction: np.ndarray) -> None:
    sample = pd.read_csv(sample_path)
    if sample.shape != (len(prediction), HORIZON + 1):
        raise ValueError(f"提交模板尺寸不符合预期: {sample.shape}")
    if sample.iloc[:, 0].tolist() != list(range(len(prediction))):
        raise ValueError("sample_id 不是 0～N-1 的连续编号。")
    if prediction.shape != (len(sample), HORIZON) or not np.isfinite(prediction).all():
        raise ValueError("预测矩阵尺寸错误或含有非有限值。")
    submission = sample.copy()
    submission.iloc[:, 1:] = prediction.astype(np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(path, index=False, encoding="utf-8", float_format="%.6f")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data" / "学生包",
    )
    parser.add_argument("--output", type=Path, default=RESULTS / "submission.csv")
    parser.add_argument("--artifacts-dir", type=Path, default=RESULTS)
    parser.add_argument("--holdout", type=int, default=0, help="留出最后 N 个训练样本做验证；0 表示全量训练")
    parser.add_argument("--epochs-a", type=int, default=30)
    parser.add_argument("--epochs-b", type=int, default=40)
    parser.add_argument("--epochs-b-finetune", type=int, default=20)
    parser.add_argument("--skip-linear", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_x_all = np.load(args.data_dir / "train_x.npy").astype(np.float32)
    train_y_all = np.load(args.data_dir / "train_y.npy").astype(np.float32)
    test_x = np.load(args.data_dir / "test_x.npy").astype(np.float32)

    if train_x_all.shape != (13673, SEQUENCE_LENGTH, N_FEATURES):
        raise ValueError(f"train_x 尺寸异常: {train_x_all.shape}")
    if train_y_all.shape != (13673, HORIZON):
        raise ValueError(f"train_y 尺寸异常: {train_y_all.shape}")
    if test_x.shape != (3389, SEQUENCE_LENGTH, N_FEATURES):
        raise ValueError(f"test_x 尺寸异常: {test_x.shape}")

    if not (0 <= args.holdout < len(train_x_all)):
        raise ValueError("--holdout 超出范围。")
    if args.holdout:
        split = len(train_x_all) - args.holdout
        train_x, train_y = train_x_all[:split], train_y_all[:split]
        val_x, val_y = train_x_all[split:], train_y_all[split:]
    else:
        train_x, train_y = train_x_all, train_y_all
        val_x = val_y = None

    # 标签标准化参数只使用当前训练部分。
    global Y_TRAIN_MEAN, Y_TRAIN_STD
    Y_TRAIN_MEAN = float(train_y.mean())
    Y_TRAIN_STD = float(train_y.std())
    print(
        f"训练样本={len(train_x)} 验证样本={0 if val_x is None else len(val_x)} "
        f"标签均值={Y_TRAIN_MEAN:.5f} 标签标准差={Y_TRAIN_STD:.5f}",
        flush=True,
    )

    # ---------- 模型 A：短特征 + GRU ----------
    print("\n[1/3] 训练 GRU-A ...", flush=True)
    stats_a = fit_feature_stats(train_x, "gru_a")
    gru_a = GRUForecaster(22, preproject=False)
    train_gru_stage(
        gru_a,
        train_x,
        train_y,
        "gru_a",
        stats_a,
        epochs=args.epochs_a,
        max_lr=1e-3,
        weight_decay=1e-4,
        schedule="cosine_cycle",
        seed=args.seed,
    )
    checkpoint_a = {
        "state": copy.deepcopy(gru_a.state_dict()),
        "stats": stats_a,
        "version": "gru_a",
        "y_mean": Y_TRAIN_MEAN,
        "y_std": Y_TRAIN_STD,
    }
    torch.save(checkpoint_a, args.artifacts_dir / "gru_a.pt")

    # ---------- 模型 B：丰富非线性 + 多尺度 EMA + GRU ----------
    print("\n[2/3] 训练 GRU-B（两个学习率阶段）...", flush=True)
    stats_b = fit_feature_stats(train_x, "gru_b")
    gru_b = GRUForecaster(160, preproject=True)
    train_gru_stage(
        gru_b,
        train_x,
        train_y,
        "gru_b",
        stats_b,
        epochs=args.epochs_b,
        max_lr=2.5e-3,
        weight_decay=2e-4,
        schedule="onecycle",
        seed=args.seed + 1,
    )
    train_gru_stage(
        gru_b,
        train_x,
        train_y,
        "gru_b",
        stats_b,
        epochs=args.epochs_b_finetune,
        max_lr=7e-4,
        weight_decay=3e-4,
        schedule="cosine",
        seed=args.seed + 2,
    )
    checkpoint_b = {
        "state": copy.deepcopy(gru_b.state_dict()),
        "stats": stats_b,
        "version": "gru_b",
        "y_mean": Y_TRAIN_MEAN,
        "y_std": Y_TRAIN_STD,
    }
    torch.save(checkpoint_b, args.artifacts_dir / "gru_b.pt")

    # ---------- 模型 C：32 通道完整滞后核岭回归 ----------
    print("\n[3/3] 拟合完整滞后核模型 ...", flush=True)
    if args.skip_linear:
        linear_weights = linear_intercept = None
    else:
        started = time.time()
        linear_weights, linear_intercept = fit_linear_lag_model(train_x, train_y, ridge=1e4)
        np.savez(
            args.artifacts_dir / "linear_lag.npz",
            weights=linear_weights,
            intercept=np.array(linear_intercept, dtype=np.float64),
            ridge=np.array(1e4, dtype=np.float64),
        )
        print(f"  滞后核拟合完成，用时 {time.time() - started:.1f}s", flush=True)

    # ---------- 可选：留出集评估 ----------
    if val_x is not None:
        pred_a = predict_gru(gru_a, val_x, "gru_a", stats_a, Y_TRAIN_MEAN, Y_TRAIN_STD)
        pred_b = predict_gru(gru_b, val_x, "gru_b", stats_b, Y_TRAIN_MEAN, Y_TRAIN_STD)
        metrics = {
            "gru_a": regression_metrics(pred_a, val_y),
            "gru_b": regression_metrics(pred_b, val_y),
        }
        if linear_weights is None:
            weights = ENSEMBLE_WEIGHTS
            total = weights["gru_a"] + weights["gru_b"]
            blended = (weights["gru_a"] * pred_a + weights["gru_b"] * pred_b) / total
        else:
            pred_linear = predict_linear_lag_model(linear_weights, linear_intercept, val_x)
            metrics["linear"] = regression_metrics(pred_linear, val_y)
            blended = (
                ENSEMBLE_WEIGHTS["gru_a"] * pred_a
                + ENSEMBLE_WEIGHTS["gru_b"] * pred_b
                + ENSEMBLE_WEIGHTS["linear"] * pred_linear
            )
        metrics["ensemble"] = regression_metrics(blended, val_y)
        print("\n留出验证结果:")
        print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
        with open(args.artifacts_dir / "validation_metrics.json", "w", encoding="utf-8") as handle:
            json.dump(metrics, handle, ensure_ascii=False, indent=2)

    # ---------- 独立测试推断 ----------
    # test_x 的每一行只使用该行自身的 168×6 输入，没有测试集统计或样本间信息。
    print("\n生成测试集预测 ...", flush=True)
    test_a = predict_gru(gru_a, test_x, "gru_a", stats_a, Y_TRAIN_MEAN, Y_TRAIN_STD)
    test_b = predict_gru(gru_b, test_x, "gru_b", stats_b, Y_TRAIN_MEAN, Y_TRAIN_STD)
    if linear_weights is None:
        weights = ENSEMBLE_WEIGHTS
        total = weights["gru_a"] + weights["gru_b"]
        test_prediction = (weights["gru_a"] * test_a + weights["gru_b"] * test_b) / total
    else:
        test_linear = predict_linear_lag_model(linear_weights, linear_intercept, test_x)
        test_prediction = (
            ENSEMBLE_WEIGHTS["gru_a"] * test_a
            + ENSEMBLE_WEIGHTS["gru_b"] * test_b
            + ENSEMBLE_WEIGHTS["linear"] * test_linear
        )
    test_prediction = np.asarray(test_prediction, dtype=np.float64)
    print(
        f"预测统计: min={test_prediction.min():.4f} "
        f"mean={test_prediction.mean():.4f} max={test_prediction.max():.4f}",
        flush=True,
    )
    write_submission(args.output, args.data_dir / "sample_submission.csv", test_prediction)
    print(f"已写入提交文件: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
