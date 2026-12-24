#!/usr/bin/env python3
"""全量训练 state_on_w96 与 state_dual，并生成第三版 MSE 候选提交。"""

from __future__ import annotations

import argparse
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
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from result_paths import result_file  # noqa: E402
import oil_temperature_forecast as v1  # noqa: E402
from mps_lab import StrongTCN, WideGRUForecaster, build_all_features, set_seed  # noqa: E402
from mps_state_dual import DualStateModel  # noqa: E402
from mps_state_wide import StateOnWideGRU  # noqa: E402


@torch.no_grad()
def predict(model, features, y_mean, y_std, device, batch=512):
    model.eval()
    parts = []
    for start in range(0, len(features), batch):
        xb = features[start : start + batch].to(device)
        parts.append(model(xb).cpu().numpy() * y_std + y_mean)
    return np.concatenate(parts).astype(np.float32)


def cpu_state(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def train_teacher_model(model, features, y_norm, *, kind, epochs, device, batch_size, seed):
    set_seed(seed)
    if kind == "wide_state":
        groups = [
            {"params": model.base.parameters(), "lr": 3e-4, "weight_decay": 5e-4},
            {"params": list(model.cell.parameters()) + list(model.residual_head.parameters()),
             "lr": 1.2e-3, "weight_decay": 3e-4},
        ]
        max_lr = [3e-4, 1.2e-3]
    else:
        groups = [
            {"params": list(model.wide.parameters()) + list(model.tcn.parameters()),
             "lr": 2e-4, "weight_decay": 6e-4},
            {"params": [model.base_mix_logit] + list(model.cell.parameters())
             + list(model.residual_head.parameters()), "lr": 1.1e-3, "weight_decay": 3e-4},
        ]
        max_lr = [2e-4, 1.1e-3]
    optimizer = torch.optim.AdamW(groups)
    n = len(features)
    steps = (n + batch_size - 1) // batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lr, epochs=epochs, steps_per_epoch=steps,
        pct_start=0.15, div_factor=8, final_div_factor=80
    )
    for epoch in range(epochs):
        progress = epoch / max(epochs - 1, 1)
        teacher = 1.0 if progress < 0.2 else max(0.0, 1.0 - (progress - 0.2) / 0.5)
        model.train()
        perm = torch.randperm(n).numpy()
        total = 0.0
        t0 = time.time()
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = features[idx].to(device)
            yb = y_norm[idx].to(device)
            pred, base = model.forward_teacher(xb, yb, teacher)
            loss = F.mse_loss(pred, yb) + 0.15 * F.mse_loss(base, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += float(loss.detach().cpu()) * len(idx)
        print(
            f"  {kind} epoch {epoch + 1:02d}/{epochs} teacher={teacher:.2f} "
            f"loss={total / n:.6f} time={time.time() - t0:.2f}s",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--output", type=Path, default=RESULTS / "submission_v3_mse.csv")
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
    print("构建全量训练/测试特征 ...", flush=True)
    features = torch.from_numpy(build_all_features(raw_x, stats))
    test_features = torch.from_numpy(build_all_features(test_x, stats))
    w96_path = result_file(RESULTS, "full-models", "gru_w96.pt")
    if not w96_path.exists():
        w96_path = result_file(V2_RESULTS, "full-models", "gru_w96.pt")
    tcn_path = result_file(RESULTS, "full-models", "tcn96.pt")
    if not tcn_path.exists():
        tcn_path = result_file(V2_RESULTS, "full-models", "tcn96.pt")
    w96_ck = torch.load(w96_path, map_location="cpu", weights_only=False)
    tcn_ck = torch.load(tcn_path, map_location="cpu", weights_only=False)

    predictions = {
        name: np.load(result_file(V2_RESULTS, "full-predictions", f"{name}_test.npy"))
        for name in ("v1_gru_b", "state_on_tcn96", "state_residual", "linear_lag")
    }

    # state_on_w96
    state_w_path = result_file(RESULTS, "model-artifacts", "state_on_w96.pt")
    wide_base = WideGRUForecaster(160, 128, 96, 2, 0.15)
    wide_base.load_state_dict(w96_ck["state"])
    model_w = StateOnWideGRU(wide_base, hidden=64, dropout=0.1).to(device)
    if state_w_path.exists():
        model_w.load_state_dict(torch.load(state_w_path, map_location="cpu", weights_only=False)["state"])
    else:
        train_teacher_model(
            model_w, features, y_norm, kind="wide_state", epochs=args.epochs,
            device=device, batch_size=args.batch_size, seed=2026
        )
        torch.save({"state": cpu_state(model_w), "stats": stats}, state_w_path)
    predictions["state_on_w96"] = predict(model_w, test_features, y_mean, y_std, device)
    np.save(
        result_file(RESULTS, "full-predictions", "state_on_w96_test.npy"),
        predictions["state_on_w96"],
    )
    print("state_on_w96 test ready", flush=True)

    # state_dual
    dual_path = result_file(RESULTS, "model-artifacts", "state_dual.pt")
    wide = WideGRUForecaster(160, 128, 96, 2, 0.15)
    wide.load_state_dict(w96_ck["state"])
    tcn = StrongTCN(160, 96, 0.12)
    tcn.load_state_dict(tcn_ck["state"])
    model_dual = DualStateModel(wide, tcn, hidden=96, dropout=0.12).to(device)
    if dual_path.exists():
        model_dual.load_state_dict(torch.load(dual_path, map_location="cpu", weights_only=False)["state"])
    else:
        train_teacher_model(
            model_dual, features, y_norm, kind="dual_state", epochs=args.epochs,
            device=device, batch_size=args.batch_size, seed=2026
        )
        torch.save({"state": cpu_state(model_dual), "stats": stats}, dual_path)
    predictions["state_dual"] = predict(model_dual, test_features, y_mean, y_std, device)
    np.save(
        result_file(RESULTS, "full-predictions", "state_dual_test.npy"),
        predictions["state_dual"],
    )
    print("state_dual test ready", flush=True)

    weights_npz = np.load(
        result_file(RESULTS, "metadata", "meta_weights_mse_v3.npz")
    )
    names = [str(x) for x in weights_npz["names"]]
    weights = weights_npz["weights"].astype(np.float64)
    weights /= weights.sum()
    blend = sum(w * predictions[n].astype(np.float64) for w, n in zip(weights, names)).astype(np.float32)
    np.save(result_file(RESULTS, "full-predictions", "v3_blend_test.npy"), blend)
    v1.write_submission(args.output, ROOT / "data" / "学生包" / "sample_submission.csv", blend)
    result_file(RESULTS, "metadata", "meta_weights_v3_used.json").write_text(
        json.dumps(dict(zip(names, weights.tolist())), indent=2), encoding="utf-8"
    )
    print("FINAL weights", dict(zip(names, np.round(weights, 8))), flush=True)
    print(
        f"blend min={blend.min():.6f} mean={blend.mean():.6f} "
        f"max={blend.max():.6f} output={args.output}", flush=True
    )


if __name__ == "__main__":
    main()
