#!/usr/bin/env python3
"""门控双主干 + 显式上一时刻残差的状态空间模型。"""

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
from mps_lab import (  # noqa: E402
    StrongTCN,
    WideGRUForecaster,
    build_all_features,
    metrics,
    set_seed,
)
import oil_temperature_forecast as v1  # noqa: E402


class GatedDualStateModel(nn.Module):
    def __init__(
        self,
        wide: WideGRUForecaster,
        tcn: StrongTCN,
        hidden: int = 96,
        dropout: float = 0.12,
        use_step_mode: bool = False,
    ) -> None:
        super().__init__()
        self.wide = wide
        self.tcn = tcn
        self.use_step_mode = use_step_mode
        context_channels = 192
        self.hidden_size = hidden
        self.gate = nn.Sequential(
            nn.Linear(context_channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, 0.4)
        extra = 2 if use_step_mode else 0
        self.cell = nn.GRUCell(context_channels + 3 + extra, hidden)
        self.residual_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden + context_channels + 3 + extra, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        wide_hidden, _ = self.wide.gru(self.wide.inp(x))
        wide_context = self.wide.norm(wide_hidden)
        wide_base = self.wide.head(wide_context).squeeze(-1) + self.wide.skip(x).squeeze(-1)

        tcn_hidden = F.gelu(self.tcn.inp(x.transpose(1, 2)))
        for block in self.tcn.blocks:
            tcn_hidden = block(tcn_hidden)
        tcn_hidden = self.tcn.norm(tcn_hidden)
        tcn_base = self.tcn.head(tcn_hidden).squeeze(1) + self.tcn.skip(x).squeeze(-1)
        tcn_context = tcn_hidden.transpose(1, 2)
        context = torch.cat([wide_context, tcn_context], dim=2)
        gate = torch.sigmoid(self.gate(context)).squeeze(-1)
        base = gate * wide_base + (1.0 - gate) * tcn_base
        return base, context, gate

    def decode(
        self,
        base: torch.Tensor,
        context: torch.Tensor,
        true_y: torch.Tensor | None,
        teacher_prob: float,
        mode_seq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = len(base)
        hidden = torch.zeros(batch, self.hidden_size, device=base.device, dtype=base.dtype)
        outputs = []
        next_prev = None
        next_prev_resid = None
        for step in range(96):
            t = 72 + step
            b = base[:, t]
            ctx = context[:, t, :]
            if step == 0:
                prev = b
                prev_resid = torch.zeros_like(b)
            else:
                prev = next_prev
                prev_resid = next_prev_resid
            decoder_inputs = [ctx, b[:, None], prev[:, None], prev_resid[:, None]]
            if self.use_step_mode:
                step_scale = torch.full_like(b, (step - 47.5) / 47.5)
                decoder_inputs.extend([mode_seq[:, t, None], step_scale[:, None]])
            hidden = self.cell(
                torch.cat(decoder_inputs, dim=1),
                hidden,
            )
            residual = self.residual_head(
                torch.cat([hidden, *decoder_inputs], dim=1)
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
            next_prev_resid = next_prev - b
        return torch.stack(outputs, dim=1), base[:, 72:168]

    def forward_teacher(self, x: torch.Tensor, y: torch.Tensor, teacher_prob: float):
        base, context, _ = self.encode(x)
        return self.decode(base, context, y, teacher_prob, x[:, :, 4])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base, context, _ = self.encode(x)
        out, _ = self.decode(base, context, None, 0.0, x[:, :, 4])
        return out


@torch.no_grad()
def predict(model, features, indices, y_mean, y_std, device):
    model.eval()
    parts = []
    for start in range(0, len(indices), 512):
        idx = indices[start : start + 512]
        parts.append(model(features[idx].to(device)).cpu().numpy() * y_std + y_mean)
    return np.concatenate(parts).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--tag", default="state_gated")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--freeze-base", action="store_true")
    parser.add_argument("--explicit-step-mode", action="store_true")
    parser.add_argument("--hidden", type=int, default=96)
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
    features = torch.from_numpy(build_all_features(raw_x, stats))
    y_mean, y_std = float(y_train.mean()), float(y_train.std())
    y_norm = torch.from_numpy(np.ascontiguousarray((raw_y - y_mean) / y_std))

    wide = WideGRUForecaster(160, 128, 96, 2, 0.15)
    wide_path = result_file(RESULTS, "screening", f"gru_w96_fold{args.fold}.pt")
    if not wide_path.exists():
        wide_path = result_file(V2_RESULTS, "screening", f"gru_w96_fold{args.fold}.pt")
    wide.load_state_dict(
        torch.load(wide_path, map_location="cpu", weights_only=False)["state"]
    )
    tcn = StrongTCN(160, 96, 0.12)
    tcn_path = result_file(RESULTS, "screening", f"tcn96_fold{args.fold}.pt")
    if not tcn_path.exists():
        tcn_path = result_file(V2_RESULTS, "screening", f"tcn96_fold{args.fold}.pt")
    tcn.load_state_dict(
        torch.load(tcn_path, map_location="cpu", weights_only=False)["state"]
    )
    model = GatedDualStateModel(
        wide, tcn, hidden=args.hidden, dropout=0.12, use_step_mode=args.explicit_step_mode
    ).to(device)
    if args.freeze_base:
        for parameter in list(model.wide.parameters()) + list(model.tcn.parameters()):
            parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.wide.parameters()) + list(model.tcn.parameters()),
             "lr": 2e-4, "weight_decay": 6e-4},
            {"params": list(model.gate.parameters()) + list(model.cell.parameters())
             + list(model.residual_head.parameters()), "lr": 1.1e-3, "weight_decay": 3e-4},
        ]
    )
    steps = (len(train_idx) + args.batch_size - 1) // args.batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[2e-4, 1.1e-3], epochs=args.epochs,
        steps_per_epoch=steps, pct_start=0.15, div_factor=8, final_div_factor=80
    )
    started = time.time()
    for epoch in range(args.epochs):
        progress = epoch / max(args.epochs - 1, 1)
        teacher = 1.0 if progress < 0.2 else max(0.0, 1.0 - (progress - 0.2) / 0.5)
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
    torch.save(
        {"state": {k: v.detach().cpu() for k, v in model.state_dict().items()}},
        checkpoint_path,
    )
    metrics_path.write_text(
        json.dumps({"tag": args.tag, "fold": args.fold, "metrics": result}, indent=2),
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
