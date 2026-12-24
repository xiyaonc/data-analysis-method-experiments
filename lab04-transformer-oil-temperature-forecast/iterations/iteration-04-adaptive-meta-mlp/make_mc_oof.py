#!/usr/bin/env python3
"""对 state_dual 的 5 折检查点执行固定随机种子 MC Dropout 平均。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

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
sys.path.insert(0, str(V2_CODE))
sys.path.insert(0, str(V1_CODE))

from result_paths import result_file  # noqa: E402
from mps_lab import StrongTCN, WideGRUForecaster, build_all_features  # noqa: E402
from mps_state_dual import DualStateModel  # noqa: E402
import oil_temperature_forecast as v1  # noqa: E402


@torch.no_grad()
def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    fid = np.load(result_file(V2_RESULTS, "metadata", "oof_splits.npz"))["fold_id"]
    raw = np.load(ROOT / "data" / "学生包" / "train_x.npy").astype(np.float32)
    y = np.load(ROOT / "data" / "学生包" / "train_y.npy").astype(np.float32)
    out = np.empty_like(y)
    passes = 24
    for fold in range(5):
        tr = fid != fold
        va = np.flatnonzero(~tr)
        stats = v1.fit_feature_stats(raw[tr], "gru_b")
        features = torch.from_numpy(build_all_features(raw[va], stats))
        y_mean, y_std = float(y[tr].mean()), float(y[tr].std())
        ck = torch.load(
            result_file(V2_RESULTS, "screening", f"state_dual_fold{fold}.pt"),
            map_location="cpu",
            weights_only=False,
        )
        wide = WideGRUForecaster(160, 128, 96, 2, 0.15)
        tcn = StrongTCN(160, 96, 0.12)
        model = DualStateModel(wide, tcn, hidden=96, dropout=0.12).to(device)
        model.load_state_dict(ck["state"])
        torch.manual_seed(2026 + fold)
        acc = np.zeros((len(va), 96), dtype=np.float64)
        for _ in range(passes):
            model.train()
            parts = []
            for start in range(0, len(va), 512):
                xb = features[start : start + 512].to(device)
                parts.append(model(xb).cpu().numpy())
            acc += np.concatenate(parts)
        pred = (acc / passes * y_std + y_mean).astype(np.float32)
        out[va] = pred
        mse = float(np.mean((pred - y[va]) ** 2))
        base = np.load(
            result_file(V2_RESULTS, "oof-predictions", "state_dual_oof.npy")
        )[va]
        print(
            f"fold {fold} mc_mse={mse:.6f} base_mse={np.mean((base-y[va])**2):.6f}",
            flush=True,
        )
    np.save(
        result_file(RESULTS, "oof-predictions", "state_dual_mc_oof.npy"), out
    )
    print("overall MC MSE", float(np.mean((out - y) ** 2)), flush=True)


if __name__ == "__main__":
    main()
