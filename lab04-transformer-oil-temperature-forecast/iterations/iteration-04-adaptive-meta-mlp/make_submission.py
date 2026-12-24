#!/usr/bin/env python3
"""用全量自适应 MSE 元模型生成 v4 候选提交。"""

from __future__ import annotations

import json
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
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(V1_CODE))

from result_paths import result_file  # noqa: E402
from meta_mlp import MetaMLP, make_features, predict_meta  # noqa: E402
import oil_temperature_forecast as v1  # noqa: E402


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(
        result_file(RESULTS, "model-artifacts", "meta_mlp_full.pt"),
        map_location="cpu",
        weights_only=False,
    )
    components = ck["components"]
    weights = np.asarray(ck["weights"], dtype=np.float32)
    mean = np.asarray(ck["mean"], dtype=np.float32)
    std = np.asarray(ck["std"], dtype=np.float32)
    scale = float(ck["scale"])
    cfg = ck["config"]

    P = np.stack(
        [
            np.load(
                result_file(V2_RESULTS, "full-predictions", f"{name}_test.npy")
            )
            for name in components
        ],
        axis=0,
    ).astype(np.float32)
    raw = np.load(ROOT / "data" / "学生包" / "test_x.npy").astype(np.float32)
    v = raw[:, :, 4].copy()
    for t in range(1, 168):
        v[:, t] = np.where(v[:, t] == 0, v[:, t - 1], v[:, t])
    cur = np.stack(
        [raw[:, 72:168, 0], raw[:, 72:168, 1], raw[:, 72:168, 2],
         raw[:, 72:168, 3], v[:, 72:168], raw[:, 72:168, 5]],
        axis=2,
    ).astype(np.float32)
    n = len(raw)
    horizon = np.broadcast_to(
        (np.arange(96, dtype=np.float32) / 95.0)[None, :, None], (n, 96, 1)
    )
    sin_h = np.broadcast_to(
        np.sin(np.arange(96, dtype=np.float32) * np.pi / 95.0)[None, :, None],
        (n, 96, 1),
    )
    cos_h = np.broadcast_to(
        np.cos(np.arange(96, dtype=np.float32) * np.pi / 95.0)[None, :, None],
        (n, 96, 1),
    )
    F = make_features(P, weights, cur, horizon, sin_h, cos_h)
    X = ((F - mean) / std).reshape(-1, F.shape[-1]).astype(np.float32)
    model = MetaMLP(X.shape[1], cfg["hidden"], cfg["dropout"]).to(device)
    model.load_state_dict(ck["state"])
    correction = predict_meta(model, X, device).reshape(n, 96) * scale
    baseline = np.tensordot(weights, P, axes=(0, 0))
    prediction = (baseline + correction).astype(np.float32)
    out = result_file(RESULTS, "predictions", "submission_v4_mse.csv")
    np.save(result_file(RESULTS, "oof-predictions", "v4_blend_test.npy"), prediction)
    v1.write_submission(out, ROOT / "data" / "学生包" / "sample_submission.csv", prediction)
    print("weights", dict(zip(components, weights.tolist())))
    print(
        f"baseline min/mean/max={baseline.min():.5f}/{baseline.mean():.5f}/{baseline.max():.5f} "
        f"correction_std={correction.std():.5f}"
    )
    print(
        f"v4 min/mean/max/std={prediction.min():.6f}/{prediction.mean():.6f}/"
        f"{prediction.max():.6f}/{prediction.std():.6f} output={out}"
    )


if __name__ == "__main__":
    main()
