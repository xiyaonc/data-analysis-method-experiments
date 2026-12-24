#!/usr/bin/env python3
"""分析 v2 候选模型的完整 5 折 OOF 预测、残差结构和折外堆叠收益。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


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
MODELS = (
    "v1_gru_b",
    "gru_w96",
    "tcn96",
    "state_on_tcn96",
    "state_on_w96",
    "state_dual",
    "tcn",
    "state_residual",
    "linear_lag",
    "lightgbm",
)
HORIZON = 96


def metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    error = pred.astype(np.float64) - target.astype(np.float64)
    centered = error - error.mean(axis=1, keepdims=True)
    denom = float(np.mean(centered**2))
    return {
        "mse": float(np.mean(error**2)),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean()),
        "residual_acf_lag1": float(np.mean(centered[:, :-1] * centered[:, 1:]) / denom)
        if denom > 0
        else float("nan"),
    }


def residual_acf(pred: np.ndarray, target: np.ndarray, lags: list[int]) -> dict[str, float]:
    error = pred.astype(np.float64) - target.astype(np.float64)
    error = error - error.mean(axis=1, keepdims=True)
    variance = float(np.mean(error**2))
    values = {}
    for lag in lags:
        values[str(lag)] = (
            float(np.mean(error[:, :-lag] * error[:, lag:]) / variance)
            if lag > 0
            else 1.0
        )
    return values


def simplex_weights(
    predictions: list[np.ndarray], target: np.ndarray, metric: str = "mae"
) -> np.ndarray:
    n_models = len(predictions)

    def objective(weights: np.ndarray) -> float:
        blend = sum(w * pred for w, pred in zip(weights, predictions))
        if metric == "mse":
            return float(np.mean((blend - target) ** 2))
        return float(np.abs(blend - target).mean())

    constraints = {"type": "eq", "fun": lambda w: float(w.sum() - 1.0)}
    bounds = [(0.0, 1.0)] * n_models
    initial = np.full(n_models, 1.0 / n_models)
    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 400, "disp": False},
    )
    if not result.success:
        raise RuntimeError(f"权重优化失败: {result.message}")
    weights = np.maximum(result.x, 0.0)
    return weights / weights.sum()


def main() -> None:
    splits = np.load(result_file(RESULTS, "metadata", "oof_splits.npz"))
    fold_id = splits["fold_id"]
    target = np.load(ROOT / "data" / "学生包" / "train_y.npy").astype(np.float32)
    predictions: dict[str, np.ndarray] = {}
    for name in MODELS:
        filename = f"{name}_oof.npy"
        pred_path = result_file(RESULTS, "oof-predictions", filename)
        if not pred_path.exists():
            pred_path = result_file(V2_RESULTS, "oof-predictions", filename)
        pred = np.load(pred_path)
        if pred.shape != target.shape or not np.isfinite(pred).all():
            raise ValueError(f"{name} 的 OOF 文件无效: {pred.shape}")
        predictions[name] = pred

    summary: dict[str, object] = {
        "n_samples": int(len(target)),
        "n_splits": int(splits["n_splits"]),
        "split_seed": int(splits["seed"]),
        "frozen_v1_reference": {
            "local_holdout_mae": 0.651145,
            "official_test_mae": 0.6485,
            "official_note": "v1 原文件与提交保持不变；v1_gru_b 已按相同结构在固定 5 折内逐折重训。",
        },
        "models": {},
    }

    for name, pred in predictions.items():
        error = pred.astype(np.float64) - target.astype(np.float64)
        per_horizon_mae = np.abs(error).mean(axis=0)
        per_fold = {}
        for fold in range(int(splits["n_splits"])):
            idx = fold_id == fold
            per_fold[str(fold)] = metrics(pred[idx], target[idx])
        summary["models"][name] = {
            **metrics(pred, target),
            "residual_acf": residual_acf(pred, target, [1, 2, 3, 4, 6, 8, 12, 24, 48]),
            "per_horizon_mae": {
                "min": float(per_horizon_mae.min()),
                "mean": float(per_horizon_mae.mean()),
                "max": float(per_horizon_mae.max()),
                "first_24": float(per_horizon_mae[:24].mean()),
                "hours_25_48": float(per_horizon_mae[24:48].mean()),
                "hours_49_72": float(per_horizon_mae[48:72].mean()),
                "hours_73_96": float(per_horizon_mae[72:].mean()),
            },
            "per_fold": per_fold,
        }

    errors = np.stack(
        [(predictions[name] - target).reshape(-1) for name in MODELS], axis=0
    ).astype(np.float64)
    error_corr = np.corrcoef(errors)
    summary["error_correlation"] = {
        "models": list(MODELS),
        "matrix": error_corr.tolist(),
    }

    pred_list = [predictions[name] for name in MODELS]
    equal_blend = np.mean(np.stack(pred_list, axis=0), axis=0)
    summary["equal_weight_blend"] = metrics(equal_blend, target)

    tcn_state_equal = 0.5 * (
        predictions["tcn"] + predictions["state_residual"]
    )
    summary["tcn_state_equal_blend"] = metrics(tcn_state_equal, target)

    # 全 OOF 上拟合得到的诊断权重；同时提供严格逐折的元模型交叉验证结果。
    full_weights = simplex_weights(pred_list, target)
    full_blend = sum(w * p for w, p in zip(full_weights, pred_list))
    summary["simplex_blend_in_sample_weights"] = {
        name: float(weight) for name, weight in zip(MODELS, full_weights)
    }
    summary["simplex_blend_in_sample"] = metrics(full_blend, target)

    meta_oof = np.full_like(target, np.nan, dtype=np.float32)
    fold_weights = {}
    for fold in range(int(splits["n_splits"])):
        train_mask = fold_id != fold
        val_mask = fold_id == fold
        train_preds = [p[train_mask] for p in pred_list]
        weights = simplex_weights(train_preds, target[train_mask])
        fold_weights[str(fold)] = {
            name: float(weight) for name, weight in zip(MODELS, weights)
        }
        meta_oof[val_mask] = sum(
            w * p[val_mask] for w, p in zip(weights, pred_list)
        )
    summary["nested_simplex_meta"] = {
        "fold_weights": fold_weights,
        "oof_metrics": metrics(meta_oof, target),
    }
    np.save(
        result_file(RESULTS, "oof-predictions", "meta_simplex_oof.npy"), meta_oof
    )

    # 正式指标为 MSE 时，使用相同逐折约束重新学习元权重。
    meta_mse_oof = np.full_like(target, np.nan, dtype=np.float32)
    fold_mse_weights = {}
    for fold in range(int(splits["n_splits"])):
        train_mask = fold_id != fold
        val_mask = fold_id == fold
        train_preds = [p[train_mask] for p in pred_list]
        weights = simplex_weights(train_preds, target[train_mask], metric="mse")
        fold_mse_weights[str(fold)] = {
            name: float(weight) for name, weight in zip(MODELS, weights)
        }
        meta_mse_oof[val_mask] = sum(
            w * p[val_mask] for w, p in zip(weights, pred_list)
        )
    summary["nested_simplex_mse_meta"] = {
        "fold_weights": fold_mse_weights,
        "oof_metrics": metrics(meta_mse_oof, target),
    }
    np.save(
        result_file(RESULTS, "oof-predictions", "meta_simplex_mse_oof.npy"),
        meta_mse_oof,
    )

    # 第三版最终集合包含宽 GRU、双主干状态模型与旧成员；在完整 OOF 上
    # 求解 MSE 单纯形权重，train_full_v3.py 随后据此生成测试集候选。
    final_names = (
        "v1_gru_b",
        "state_on_w96",
        "state_on_tcn96",
        "state_dual",
        "state_residual",
        "linear_lag",
    )
    final_weights = simplex_weights(
        [predictions[name] for name in final_names], target, metric="mse"
    )
    np.savez(
        result_file(RESULTS, "metadata", "meta_weights_mse_v3.npz"),
        names=np.array(final_names),
        weights=final_weights,
        full_oof_weights=final_weights,
    )

    output_path = result_file(RESULTS, "oof-predictions", "summary.json")
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print("完整 5 折 OOF 指标")
    for name in MODELS:
        m = summary["models"][name]
        print(
            f"  {name:15s} MSE={m['mse']:.6f} MAE={m['mae']:.6f} RMSE={m['rmse']:.6f} "
            f"ACF1={m['residual_acf_lag1']:.4f}"
        )
    print("\n残差相关系数矩阵（顺序: " + ", ".join(MODELS) + "）")
    print(np.round(error_corr, 4))
    print("\n等权全部模型:", summary["equal_weight_blend"])
    print("TCN+状态空间等权:", summary["tcn_state_equal_blend"])
    print("全 OOF 诊断权重:", summary["simplex_blend_in_sample_weights"])
    print("全 OOF 诊断融合:", summary["simplex_blend_in_sample"])
    print("严格逐折元模型权重:", fold_weights)
    print("严格逐折元模型 OOF:", summary["nested_simplex_meta"]["oof_metrics"])
    print("严格逐折 MSE 元模型权重:", fold_mse_weights)
    print("严格逐折 MSE 元模型 OOF:", summary["nested_simplex_mse_meta"]["oof_metrics"])
    print(f"\n已写入 {output_path}")


if __name__ == "__main__":
    main()
