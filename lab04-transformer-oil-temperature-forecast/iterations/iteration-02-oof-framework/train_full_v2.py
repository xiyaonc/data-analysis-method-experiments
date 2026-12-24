#!/usr/bin/env python3
"""在全部训练样本上训练第二版有效成员并生成 MSE 候选提交。"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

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
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(V1_CODE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from result_paths import result_file  # noqa: E402
import oil_temperature_forecast as v1  # noqa: E402
from mps_lab import (  # noqa: E402
    StrongTCN,
    WideGRUForecaster,
    build_all_features,
    set_seed,
    train_stage,
)
from mps_state_residual import ResidualStateModel  # noqa: E402
from oof_framework import StateResidualForecaster  # noqa: E402


@torch.no_grad()
def predict_feature_model(
    model: nn.Module,
    features: torch.Tensor,
    y_mean: float,
    y_std: float,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    parts = []
    for start in range(0, len(features), batch_size):
        xb = features[start : start + batch_size].to(device)
        parts.append(model(xb).cpu().numpy() * y_std + y_mean)
    return np.concatenate(parts).astype(np.float32)


def cpu_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def train_state_on_tcn(
    model: ResidualStateModel,
    features: torch.Tensor,
    y_norm: torch.Tensor,
    epochs: int,
    device: torch.device,
    batch_size: int = 256,
    seed: int = 2026,
) -> None:
    set_seed(seed)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.base.parameters(), "lr": 3e-4, "weight_decay": 3e-4},
            {
                "params": list(model.cell.parameters()) + list(model.residual_head.parameters()),
                "lr": 1.2e-3,
                "weight_decay": 3e-4,
            },
        ]
    )
    n = len(features)
    steps = (n + batch_size - 1) // batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[3e-4, 1.2e-3],
        epochs=epochs,
        steps_per_epoch=steps,
        pct_start=0.15,
        div_factor=8,
        final_div_factor=80,
    )
    for epoch in range(epochs):
        progress = epoch / max(epochs - 1, 1)
        teacher = (
            1.0
            if progress < 0.2
            else max(0.0, 1.0 - (progress - 0.2) / 0.5)
        )
        model.train()
        perm = torch.randperm(n).numpy()
        total = 0.0
        t0 = time.time()
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = features[idx].to(device)
            yb = y_norm[idx].to(device)
            pred, base_pred = model.forward_teacher(xb, yb, teacher)
            loss = F.mse_loss(pred, yb) + 0.15 * F.mse_loss(base_pred, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += float(loss.detach().cpu()) * len(idx)
        print(
            f"  state_on_tcn epoch {epoch + 1:02d}/{epochs} teacher={teacher:.2f} "
            f"loss={total / n:.6f} time={time.time() - t0:.2f}s",
            flush=True,
        )


def train_old_state(
    model: StateResidualForecaster,
    features32: torch.Tensor,
    y_norm: torch.Tensor,
    y_mean: float,
    y_std: float,
    epochs: int,
    device: torch.device,
    batch_size: int = 256,
    seed: int = 2026,
) -> None:
    set_seed(seed)
    model.y_mean = y_mean
    model.y_std = y_std
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-4)
    n = len(features32)
    steps = (n + batch_size - 1) // batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=1.2e-3,
        epochs=epochs,
        steps_per_epoch=steps,
        pct_start=0.15,
        div_factor=10,
        final_div_factor=100,
    )
    for epoch in range(epochs):
        progress = epoch / max(epochs - 1, 1)
        teacher = (
            1.0
            if progress < 0.2
            else max(0.0, 1.0 - (progress - 0.2) / 0.55)
        )
        model.train()
        perm = torch.randperm(n).numpy()
        total = 0.0
        t0 = time.time()
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = features32[idx].to(device)
            yb = y_norm[idx].to(device)
            pred, base = model.forward_teacher(xb, yb, teacher, y_mean, y_std)
            loss = F.mse_loss(pred, yb) + 0.2 * F.mse_loss(base, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += float(loss.detach().cpu()) * len(idx)
        print(
            f"  state_old epoch {epoch + 1:02d}/{epochs} teacher={teacher:.2f} "
            f"loss={total / n:.6f} time={time.time() - t0:.2f}s",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output", type=Path, default=RESULTS / "submission_v2_mse.csv")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS 不可用")
    device = torch.device(args.device)
    raw_x = np.load(ROOT / "data" / "学生包" / "train_x.npy").astype(np.float32)
    raw_y = np.load(ROOT / "data" / "学生包" / "train_y.npy").astype(np.float32)
    test_x = np.load(ROOT / "data" / "学生包" / "test_x.npy").astype(np.float32)
    y_mean, y_std = float(raw_y.mean()), float(raw_y.std())
    y_norm = torch.from_numpy(np.ascontiguousarray((raw_y - y_mean) / y_std))
    stats = v1.fit_feature_stats(raw_x, "gru_b")
    print("构建全量训练特征 ...", flush=True)
    features = torch.from_numpy(build_all_features(raw_x, stats))
    print("构建测试特征（独立逐样本确定性变换）...", flush=True)
    test_features = torch.from_numpy(build_all_features(test_x, stats))
    all_idx = np.arange(len(raw_x))
    predictions: dict[str, np.ndarray] = {}

    # 1. 冻结 v1 的 GRU-B：直接加载原全量检查点，不改变其参数。
    ckpt_v1 = torch.load(
        result_file(V1_RESULTS, "model-artifacts", "gru_b.pt"),
        map_location="cpu",
        weights_only=False,
    )
    model_v1 = v1.GRUForecaster(160, preproject=True).to(device)
    model_v1.load_state_dict(ckpt_v1["state"])
    predictions["v1_gru_b"] = predict_feature_model(
        model_v1, test_features, float(ckpt_v1["y_mean"]), float(ckpt_v1["y_std"]), device
    )
    print("v1_gru_b test prediction ready", flush=True)

    # 2. 宽 GRU。
    w96_path = result_file(RESULTS, "full-models", "gru_w96.pt")
    model_w96 = WideGRUForecaster(160, 128, 96, 2, 0.15).to(device)
    if w96_path.exists():
        ck = torch.load(w96_path, map_location="cpu", weights_only=False)
        model_w96.load_state_dict(ck["state"])
    else:
        train_stage(
            model_w96, features, y_norm, all_idx, 40, 2.0e-3, 5e-4, device,
            args.batch_size, 2027, "onecycle"
        )
        train_stage(
            model_w96, features, y_norm, all_idx, 20, 5e-4, 5e-4, device,
            args.batch_size, 2028, "cosine"
        )
        torch.save({"state": cpu_state(model_w96), "stats": stats}, w96_path)
    predictions["gru_w96"] = predict_feature_model(model_w96, test_features, y_mean, y_std, device)
    print("gru_w96 test prediction ready", flush=True)

    # 3. 增强 TCN（也是下一步状态模型的预训练主干）。
    tcn_path = result_file(RESULTS, "full-models", "tcn96.pt")
    tcn_base = StrongTCN(160, 96, 0.12).to(device)
    if tcn_path.exists():
        ck = torch.load(tcn_path, map_location="cpu", weights_only=False)
        tcn_base.load_state_dict(ck["state"])
    else:
        train_stage(
            tcn_base, features, y_norm, all_idx, 35, 1.5e-3, 3e-4, device,
            args.batch_size, 2027, "onecycle"
        )
        train_stage(
            tcn_base, features, y_norm, all_idx, 15, 4e-4, 4e-4, device,
            args.batch_size, 2028, "cosine"
        )
        torch.save({"state": cpu_state(tcn_base), "stats": stats}, tcn_path)
    print("tcn96 full base ready", flush=True)

    # 4. 在增强 TCN 上训练残差状态递推分支。
    state_tcn_path = result_file(RESULTS, "full-models", "state_on_tcn96.pt")
    model_state_tcn = ResidualStateModel(tcn_base.cpu(), hidden=64, dropout=0.1).to(device)
    if state_tcn_path.exists():
        ck = torch.load(state_tcn_path, map_location="cpu", weights_only=False)
        model_state_tcn.load_state_dict(ck["state"])
    else:
        train_state_on_tcn(model_state_tcn, features, y_norm, 20, device, args.batch_size)
        torch.save({"state": cpu_state(model_state_tcn), "stats": stats}, state_tcn_path)
    predictions["state_on_tcn96"] = predict_feature_model(
        model_state_tcn, test_features, y_mean, y_std, device
    )
    print("state_on_tcn96 test prediction ready", flush=True)

    # 5. 旧残差状态模型（仅用 32 维基础特征，保持与 OOF 一致）。
    old_state_path = result_file(RESULTS, "full-models", "state_residual.pt")
    model_old = StateResidualForecaster(32, 64, 64, 0.1).to(device)
    model_old.y_mean = y_mean
    model_old.y_std = y_std
    if old_state_path.exists():
        ck = torch.load(old_state_path, map_location="cpu", weights_only=False)
        model_old.load_state_dict(ck["state"])
    else:
        features32 = features[:, :, :32]
        train_old_state(
            model_old, features32, y_norm, y_mean, y_std, 20, device, args.batch_size
        )
        torch.save({"state": cpu_state(model_old), "stats": stats}, old_state_path)
    model_old.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(test_features), 512):
            xb = test_features[start : start + 512, :, :32].to(device)
            parts.append((model_old(xb).cpu().numpy() * y_std + y_mean))
    predictions["state_residual"] = np.concatenate(parts).astype(np.float32)
    print("state_residual test prediction ready", flush=True)

    # 6. 原 v1 的完整滞后核参数（全量训练，λ=1e4）。
    lin = np.load(result_file(V1_RESULTS, "model-artifacts", "linear_lag.npz"))
    predictions["linear_lag"] = v1.predict_linear_lag_model(
        lin["weights"], float(lin["intercept"]), test_x, batch_size=128
    )
    print("linear_lag test prediction ready", flush=True)

    for name, pred in predictions.items():
        np.save(result_file(RESULTS, "full-predictions", f"{name}_test.npy"), pred)
        print(name, pred.shape, float(pred.mean()), float(pred.std()))

    weights_npz = np.load(result_file(RESULTS, "metadata", "meta_weights_mse.npz"))
    names = [str(x) for x in weights_npz["names"]]
    weights = weights_npz["weights"].astype(np.float64)
    weights /= weights.sum()
    blend = sum(w * predictions[name].astype(np.float64) for w, name in zip(weights, names))
    blend = blend.astype(np.float32)
    np.save(result_file(RESULTS, "full-predictions", "v2_blend_test.npy"), blend)
    v1.write_submission(args.output, ROOT / "data" / "学生包" / "sample_submission.csv", blend)
    result_file(RESULTS, "metadata", "meta_weights_used.json").write_text(
        json.dumps(dict(zip(names, weights.tolist())), indent=2), encoding="utf-8"
    )
    print("FINAL", dict(zip(names, np.round(weights, 8))), flush=True)
    print(
        f"blend min={blend.min():.6f} mean={blend.mean():.6f} "
        f"max={blend.max():.6f} output={args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
