#!/usr/bin/env python3
"""在已训练增强 TCN 上训练教师强制残差状态递推分支。"""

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
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from result_paths import result_file  # noqa: E402
from mps_lab import build_all_features, metrics, set_seed  # noqa: E402
import oil_temperature_forecast as v1  # noqa: E402


class ResidualStateModel(nn.Module):
    def __init__(self, base: nn.Module, hidden: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.base = base
        # 冻结/微调主干时只保留 TCN 的卷积与跳连；递推器只接触上下文和基准预测。
        context_channels = 96
        self.hidden_size = hidden
        self.cell = nn.GRUCell(context_channels + 2, hidden)
        self.residual_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden + context_channels + 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.gelu(self.base.inp(x.transpose(1, 2)))
        for block in self.base.blocks:
            h = block(h)
        h = self.base.norm(h)
        base_pred = self.base.head(h).squeeze(1) + self.base.skip(x).squeeze(-1)
        context = h.transpose(1, 2)
        return base_pred, context

    def decode(
        self,
        base: torch.Tensor,
        context: torch.Tensor,
        true_y: torch.Tensor | None,
        teacher_prob: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = len(base)
        hidden = torch.zeros(batch, self.hidden_size, device=base.device, dtype=base.dtype)
        outputs = []
        for step in range(96):
            t = 72 + step
            b = base[:, t]
            ctx = context[:, t, :]
            prev = b if step == 0 else next_prev
            inp = torch.cat([ctx, b[:, None], prev[:, None]], dim=1)
            hidden = self.cell(inp, hidden)
            residual = self.residual_head(
                torch.cat([hidden, ctx, b[:, None], prev[:, None]], dim=1)
            ).squeeze(-1)
            final = b + residual
            outputs.append(final)
            if step == 95:
                break
            if true_y is not None and teacher_prob > 0:
                if teacher_prob >= 1:
                    next_prev = true_y[:, step]
                else:
                    mask = (torch.rand(batch, device=base.device) < teacher_prob).to(base.dtype)
                    next_prev = mask * true_y[:, step] + (1 - mask) * final
            else:
                next_prev = final
        return torch.stack(outputs, dim=1), base[:, 72:168]

    def forward_teacher(
        self,
        x: torch.Tensor,
        y_norm: torch.Tensor,
        teacher_prob: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base, context = self.encode(x)
        return self.decode(base, context, y_norm, teacher_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base, context = self.encode(x)
        out, _ = self.decode(base, context, None, 0.0)
        return out


@torch.no_grad()
def predict(
    model: nn.Module,
    features: torch.Tensor,
    indices: np.ndarray,
    y_mean: float,
    y_std: float,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    parts = []
    for start in range(0, len(indices), 512):
        idx = indices[start : start + 512]
        out = model(features[idx].to(device)).cpu().numpy() * y_std + y_mean
        parts.append(out)
    return np.concatenate(parts).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--tag", default="state_on_tcn96")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS 不可用")
    device = torch.device(args.device)
    set_seed(args.seed)

    fold_id = np.load(result_file(RESULTS, "metadata", "oof_splits.npz"))["fold_id"]
    train_idx = np.flatnonzero(fold_id != args.fold)
    val_idx = np.flatnonzero(fold_id == args.fold)
    raw_x = np.load(ROOT / "data" / "学生包" / "train_x.npy").astype(np.float32)
    raw_y = np.load(ROOT / "data" / "学生包" / "train_y.npy").astype(np.float32)
    raw_train, y_train = raw_x[train_idx], raw_y[train_idx]
    stats = v1.fit_feature_stats(raw_train, "gru_b")
    features_np = build_all_features(raw_x, stats)
    features = torch.from_numpy(features_np)
    y_mean, y_std = float(y_train.mean()), float(y_train.std())
    y_norm = torch.from_numpy(np.ascontiguousarray((raw_y - y_mean) / y_std))

    # 直接加载同折增强 TCN 检查点作为主干初始化。
    ckpt_path = result_file(RESULTS, "screening", f"tcn96_fold{args.fold}.pt")
    if not ckpt_path.exists():
        ckpt_path = result_file(V2_RESULTS, "screening", f"tcn96_fold{args.fold}.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    from mps_lab import StrongTCN

    base = StrongTCN(160, 96, 0.12)
    base.load_state_dict(ckpt["state"])
    model = ResidualStateModel(base, hidden=64, dropout=0.1).to(device)
    # 主干给较小学习率，新增递推器给较大学习率。
    optimizer = torch.optim.AdamW(
        [
            {"params": model.base.parameters(), "lr": 3e-4, "weight_decay": 3e-4},
            {"params": list(model.cell.parameters()) + list(model.residual_head.parameters()),
             "lr": 1.2e-3, "weight_decay": 3e-4},
        ]
    )
    steps = (len(train_idx) + args.batch_size - 1) // args.batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[3e-4, 1.2e-3],
        epochs=args.epochs,
        steps_per_epoch=steps,
        pct_start=0.15,
        div_factor=8,
        final_div_factor=80,
    )
    started = time.time()
    for epoch in range(args.epochs):
        progress = epoch / max(args.epochs - 1, 1)
        if progress < 0.2:
            teacher = 1.0
        else:
            teacher = max(0.0, 1.0 - (progress - 0.2) / 0.5)
        model.train()
        perm = train_idx[torch.randperm(len(train_idx)).numpy()]
        total = 0.0
        t0 = time.time()
        for start in range(0, len(train_idx), args.batch_size):
            idx = perm[start : start + args.batch_size]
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
            f"    epoch {epoch + 1:02d}/{args.epochs} teacher={teacher:.2f} "
            f"loss={total / len(train_idx):.6f} time={time.time() - t0:.2f}s",
            flush=True,
        )
    pred = predict(model, features, val_idx, y_mean, y_std, device)
    result = metrics(pred, raw_y[val_idx])
    pred_path = result_file(RESULTS, "screening", f"{args.tag}_fold{args.fold}_pred.npy")
    checkpoint_path = result_file(RESULTS, "screening", f"{args.tag}_fold{args.fold}.pt")
    metrics_path = result_file(RESULTS, "screening", f"{args.tag}_fold{args.fold}.json")
    np.save(pred_path, pred)
    torch.save({"state": model.state_dict(), "fold": args.fold}, checkpoint_path)
    metrics_path.write_text(
        json.dumps(
            {
                "tag": args.tag,
                "fold": args.fold,
                "metrics": result,
                "elapsed": time.time() - started,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"RESULT {args.tag} fold={args.fold} MSE={result['mse']:.6f} "
        f"RMSE={result['rmse']:.6f} MAE={result['mae']:.6f} "
        f"time={time.time() - started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
