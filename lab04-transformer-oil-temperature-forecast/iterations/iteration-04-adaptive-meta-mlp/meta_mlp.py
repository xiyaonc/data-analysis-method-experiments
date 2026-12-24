#!/usr/bin/env python3
"""v4：基于完整 OOF 预测的自适应 MSE 元模型。

相比线性元学习，该模型允许根据预测步长、工作模式、输入状态和模型间分歧，
对基准融合预测做非线性、小幅残差修正。外层验证严格按固定 5 折进行。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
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

COMPONENTS = (
    "v1_gru_b",
    "gru_w96",
    "state_on_tcn96",
    "state_on_w96",
    "state_dual",
    "state_residual",
    "linear_lag",
)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit_simplex(preds, target):
    def objective(w):
        p = sum(wi * pi for wi, pi in zip(w, preds))
        return float(np.mean((p - target) ** 2))

    res = minimize(
        objective,
        np.ones(len(preds)) / len(preds),
        method="SLSQP",
        bounds=[(0, 1)] * len(preds),
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-13, "maxiter": 1000},
    )
    w = np.maximum(res.x, 0)
    return w / w.sum()


def build_static_features(use_base32=False, mc_state_dual=False):
    y = np.load(ROOT / "data" / "学生包" / "train_y.npy").astype(np.float32)
    pred_list = []
    for name in COMPONENTS:
        if name == "state_dual" and mc_state_dual:
            path = result_file(RESULTS, "oof-predictions", "state_dual_mc_oof.npy")
        else:
            path = result_file(V2_RESULTS, "oof-predictions", f"{name}_oof.npy")
        pred_list.append(np.load(path))
    P = np.stack(pred_list, axis=0).astype(np.float32)
    raw = np.load(ROOT / "data" / "学生包" / "train_x.npy", mmap_mode="r")
    A = np.asarray(raw, dtype=np.float32)
    v = A[:, :, 4].copy()
    for t in range(1, 168):
        v[:, t] = np.where(v[:, t] == 0, v[:, t - 1], v[:, t])
    # 当前未来时刻可见的 6 个输入，其中模式为有效模式状态。
    cur = np.stack(
        [A[:, 72:168, 0], A[:, 72:168, 1], A[:, 72:168, 2],
         A[:, 72:168, 3], v[:, 72:168], A[:, 72:168, 5]],
        axis=2,
    ).astype(np.float32)
    horizon = np.broadcast_to(
        (np.arange(96, dtype=np.float32) / 95.0)[None, :, None], (len(y), 96, 1)
    )
    sin_h = np.sin(np.arange(96, dtype=np.float32) * np.pi / 95.0)[None, :, None]
    cos_h = np.cos(np.arange(96, dtype=np.float32) * np.pi / 95.0)[None, :, None]
    sin_h = np.broadcast_to(sin_h, (len(y), 96, 1))
    cos_h = np.broadcast_to(cos_h, (len(y), 96, 1))
    extra = None
    if use_base32:
        filled = A.copy()
        filled[:, :, 4] = v
        rich = v1.raw_feature_rich(filled)[:, 72:168, :]
        extra = rich.astype(np.float32)
    return y, P, cur, horizon, sin_h, cos_h, extra


def make_features(P, weights, cur, horizon, sin_h, cos_h, extra=None):
    baseline = np.tensordot(weights.astype(np.float32), P, axes=(0, 0))
    diffs = P - baseline[None, :, :]
    mean = P.mean(axis=0)
    std = P.std(axis=0)
    minimum = P.min(axis=0)
    maximum = P.max(axis=0)
    parts = [
            diffs.transpose(1, 2, 0),
            baseline[:, :, None],
            mean[:, :, None],
            std[:, :, None],
            minimum[:, :, None],
            maximum[:, :, None],
            horizon,
            sin_h,
            cos_h,
            cur,
    ]
    if extra is not None:
        parts.append(extra)
    return np.concatenate(parts, axis=2).astype(np.float32)


class MetaMLP(nn.Module):
    def __init__(self, input_dim, hidden=64, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_meta(x_train, residual_target, *, epochs, batch_size, device, seed,
               hidden, dropout, max_lr):
    set_seed(seed)
    model = MetaMLP(x_train.shape[1], hidden, dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=2e-3)
    n = len(x_train)
    steps = (n + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=max_lr, epochs=epochs, steps_per_epoch=steps,
        pct_start=0.2, div_factor=10, final_div_factor=100
    )
    xt = torch.from_numpy(x_train)
    yt = torch.from_numpy(residual_target.astype(np.float32))
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n).numpy()
        total = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = xt[idx].to(device)
            yb = yt[idx].to(device)
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss.detach().cpu()) * len(idx)
        print(f"  epoch {epoch+1:02d}/{epochs} mse={total/n:.6f}", flush=True)
    return model


@torch.no_grad()
def predict_meta(model, x, device, batch_size=8192):
    model.eval()
    out = []
    for start in range(0, len(x), batch_size):
        xb = torch.from_numpy(x[start : start + batch_size]).to(device)
        out.append(model(xb).cpu().numpy())
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--final-fit-epochs", type=int, default=None)
    parser.add_argument("--use-base32", action="store_true")
    parser.add_argument("--tag", default="")
    parser.add_argument("--mc-state-dual", action="store_true")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS 不可用")
    device = torch.device(args.device)
    set_seed(args.seed)
    fold_id = np.load(result_file(V2_RESULTS, "metadata", "oof_splits.npz"))["fold_id"]
    y, P, cur, horizon, sin_h, cos_h, extra = build_static_features(
        args.use_base32, args.mc_state_dual
    )
    N, H = y.shape
    nested = np.empty((N, H), dtype=np.float32)
    fold_info = []
    linear_pred = np.empty((N, H), dtype=np.float32)

    for fold in range(5):
        tr = fold_id != fold
        va = fold_id == fold
        weights = fit_simplex([p[tr].reshape(-1) for p in P], y[tr].reshape(-1))
        base_train = np.tensordot(weights.astype(np.float32), P[:, tr, :], axes=(0, 0))
        base_val = np.tensordot(weights.astype(np.float32), P[:, va, :], axes=(0, 0))
        linear_pred[va] = base_val
        ex_tr = extra[tr] if extra is not None else None
        ex_va = extra[va] if extra is not None else None
        Ftr = make_features(P[:, tr], weights, cur[tr], horizon[tr], sin_h[tr], cos_h[tr], ex_tr)
        Fva = make_features(P[:, va], weights, cur[va], horizon[va], sin_h[va], cos_h[va], ex_va)
        # 仅用外层训练折估计元特征标准化与残差尺度。
        mean = Ftr.reshape(-1, Ftr.shape[-1]).mean(axis=0)
        std = Ftr.reshape(-1, Ftr.shape[-1]).std(axis=0)
        std = np.maximum(std, 1e-5)
        Xtr = ((Ftr - mean) / std).reshape(-1, Ftr.shape[-1]).astype(np.float32)
        Xva = ((Fva - mean) / std).reshape(-1, Fva.shape[-1]).astype(np.float32)
        residual = (y[tr] - base_train).reshape(-1)
        scale = float(np.sqrt(np.mean(residual**2)))
        target = residual / scale
        print(f"fold {fold} base_mse={scale**2:.6f}", flush=True)
        model = train_meta(
            Xtr, target, epochs=args.epochs, batch_size=args.batch_size,
            device=device, seed=args.seed + fold, hidden=args.hidden,
            dropout=args.dropout, max_lr=args.lr
        )
        correction = predict_meta(model, Xva, device).reshape(len(Fva), H) * scale
        pred = base_val + correction
        nested[va] = pred
        mse_base = float(np.mean((base_val - y[va]) ** 2))
        mse_meta = float(np.mean((pred - y[va]) ** 2))
        fold_info.append({"fold": fold, "base_mse": mse_base, "meta_mse": mse_meta,
                          "weights": dict(zip(COMPONENTS, weights.tolist()))})
        print(f"fold {fold} base={mse_base:.6f} meta={mse_meta:.6f}", flush=True)

    overall = float(np.mean((nested - y) ** 2))
    linear_mse = float(np.mean((linear_pred - y) ** 2))
    print(f"NESTED linear={linear_mse:.6f} meta_mlp={overall:.6f}", flush=True)
    suffix = f"_{args.tag}" if args.tag else ""
    np.save(
        result_file(RESULTS, "oof-predictions", f"meta_mlp{suffix}_oof.npy"),
        nested,
    )
    np.save(
        result_file(RESULTS, "oof-predictions", f"meta_linear{suffix}_oof.npy"),
        linear_pred,
    )

    # 在全量 OOF 上拟合最终元模型，供生成测试候选使用。
    final_epochs = args.final_fit_epochs or args.epochs
    final_weights = fit_simplex([p.reshape(-1) for p in P], y.reshape(-1))
    base_all = np.tensordot(final_weights.astype(np.float32), P, axes=(0, 0))
    F_all = make_features(P, final_weights, cur, horizon, sin_h, cos_h, extra)
    mean = F_all.reshape(-1, F_all.shape[-1]).mean(axis=0)
    std = np.maximum(F_all.reshape(-1, F_all.shape[-1]).std(axis=0), 1e-5)
    X_all = ((F_all - mean) / std).reshape(-1, F_all.shape[-1]).astype(np.float32)
    residual = (y - base_all).reshape(-1)
    scale = float(np.sqrt(np.mean(residual**2)))
    final_model = train_meta(
        X_all, residual / scale, epochs=final_epochs, batch_size=args.batch_size,
        device=device, seed=args.seed + 100, hidden=args.hidden,
        dropout=args.dropout, max_lr=args.lr
    )
    torch.save(
        {
            "state": {k: v.detach().cpu() for k, v in final_model.state_dict().items()},
            "components": list(COMPONENTS),
            "weights": final_weights.tolist(),
            "mean": mean.tolist(),
            "std": std.tolist(),
            "scale": scale,
            "config": vars(args),
        },
        result_file(RESULTS, "model-artifacts", f"meta_mlp{suffix}_full.pt"),
    )
    summary = {
        "linear_nested_mse": linear_mse,
        "meta_mlp_nested_mse": overall,
        "folds": fold_info,
        "final_weights": dict(zip(COMPONENTS, final_weights.tolist())),
    }
    result_file(
        RESULTS, "oof-predictions", f"meta_summary{suffix}.json"
    ).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
