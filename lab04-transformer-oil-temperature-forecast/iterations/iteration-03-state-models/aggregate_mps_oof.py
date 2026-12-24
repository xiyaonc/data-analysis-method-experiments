#!/usr/bin/env python3
"""把 MPS 筛选实验的分折预测聚合为完整 OOF，并输出 MSE 诊断。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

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

from result_paths import result_file  # noqa: E402


def main() -> None:
    fold_id = np.load(result_file(RESULTS, "metadata", "oof_splits.npz"))["fold_id"]
    target = np.load(ROOT / "data" / "学生包" / "train_y.npy").astype(np.float32)
    summaries = {}
    for name in ("gru_w96", "tcn96", "state_on_tcn96", "state_on_w96", "state_dual"):
        oof = np.full_like(target, np.nan, dtype=np.float32)
        fold_metrics = []
        for fold in range(5):
            val_idx = np.flatnonzero(fold_id == fold)
            pred_path = result_file(
                RESULTS, "screening", f"{name}_fold{fold}_pred.npy"
            )
            if not pred_path.exists():
                pred_path = result_file(
                    V2_RESULTS, "screening", f"{name}_fold{fold}_pred.npy"
                )
            pred = np.load(pred_path)
            if pred.shape != (len(val_idx), 96):
                raise ValueError(f"{name} fold {fold} 预测形状错误: {pred.shape}")
            oof[val_idx] = pred
            error = pred.astype(np.float64) - target[val_idx].astype(np.float64)
            fold_metrics.append(
                {
                    "mse": float(np.mean(error**2)),
                    "rmse": float(np.sqrt(np.mean(error**2))),
                    "mae": float(np.abs(error).mean()),
                }
            )
        if not np.isfinite(oof).all():
            raise FloatingPointError(f"{name} OOF 未覆盖全部样本或含非有限值。")
        error = oof.astype(np.float64) - target.astype(np.float64)
        np.save(result_file(RESULTS, "oof-predictions", f"{name}_oof.npy"), oof)
        summary = {
            "model": name,
            "shape": list(oof.shape),
            "overall": {
                "mse": float(np.mean(error**2)),
                "rmse": float(np.sqrt(np.mean(error**2))),
                "mae": float(np.abs(error).mean()),
                "bias": float(error.mean()),
            },
            "folds": fold_metrics,
        }
        result_file(RESULTS, "oof-predictions", f"{name}_metrics.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        summaries[name] = summary
        print(
            f"{name}: MSE={summary['overall']['mse']:.6f} "
            f"RMSE={summary['overall']['rmse']:.6f} "
            f"MAE={summary['overall']['mae']:.6f}"
        )


if __name__ == "__main__":
    main()
