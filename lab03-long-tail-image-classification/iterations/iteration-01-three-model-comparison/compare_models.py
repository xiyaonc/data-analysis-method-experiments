"""比较 3 个候选模型，统一多 seed 平均 + 5 折交叉验证，以 Macro-F1 选最优。"""
from __future__ import annotations

import json

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold

from cnn import Config, make_model, prepare_X, train_one_fold
from data import ensure_dirs, FIG, OUTPUT, load_train
from transfer import TransferConfig, extract_features, get_backbone, run_transfer_cv
from visualize import (
    plot_class_distribution,
    plot_class_samples,
    plot_confusion_matrix,
    plot_cv_comparison,
    plot_mean_images,
)


def run_cnn_multiseed(X: np.ndarray, y: np.ndarray, cfg: Config,
                      device: torch.device, seeds: tuple[int, ...] = (0, 1, 2),
                      n_splits: int = 5, cv_seed: int = 42) -> dict:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
    oof_probs = np.zeros((len(y), 10), dtype=np.float64)
    fold_f1s = []
    for fold, (tr, va) in enumerate(skf.split(X, y), start=1):
        seed_probs = np.zeros((len(va), 10), dtype=np.float64)
        seed_f1s = []
        for seed in seeds:
            model = make_model(cfg)
            _, meta = train_one_fold(model, X, y, tr, va, cfg, seed, device, verbose=False)
            seed_probs += meta["val_probs"]
            seed_f1s.append(meta["best_f1"])
        avg_probs = seed_probs / len(seeds)
        preds = avg_probs.argmax(axis=1)
        fold_f1 = f1_score(y[va], preds, average="macro", zero_division=0)
        fold_f1s.append(fold_f1)
        oof_probs[va] = avg_probs
        print(f"  fold {fold}: val_macroF1 {fold_f1:.4f} "
              f"(seed mean {np.mean(seed_f1s):.4f})", flush=True)
    oof_preds = oof_probs.argmax(axis=1)
    return {
        "oof_probs": oof_probs,
        "oof_preds": oof_preds,
        "oof_macro_f1": float(f1_score(y, oof_preds, average="macro", zero_division=0)),
        "oof_accuracy": float(accuracy_score(y, oof_preds)),
        "fold_f1s": fold_f1s,
        "mean_fold_f1": float(np.mean(fold_f1s)),
        "std_fold_f1": float(np.std(fold_f1s)),
    }


def _report(y: np.ndarray, preds: np.ndarray) -> dict:
    return classification_report(y, preds, labels=list(range(10)),
                                 target_names=[str(i) for i in range(10)],
                                 output_dict=True, zero_division=0)


def main() -> None:
    ensure_dirs()
    _, X, y = load_train()
    device = torch.device("cpu")

    plot_class_distribution(y)
    plot_class_samples(X, y)
    plot_mean_images(X, y)
    print("Saved class distribution / samples / mean images.")

    results: dict[str, dict] = {}
    reports: dict[str, dict] = {}

    # M1: 自定义轻量 CNN（从零训练）
    print("\n== Model 1: Custom CNN (from scratch) ==", flush=True)
    cnn_cfg = Config(name="custom_cnn", epochs=40, augment=False,
                     class_weight=True, label_smoothing=0.0, tta=True)
    Xp = prepare_X(X)
    cnn_res = run_cnn_multiseed(Xp, y, cnn_cfg, device, seeds=(0, 1, 2))
    results["CustomCNN"] = cnn_res
    reports["CustomCNN"] = _report(y, cnn_res["oof_preds"])
    plot_confusion_matrix(y, cnn_res["oof_preds"], "CustomCNN",
                          "Custom CNN confusion matrix (OOF)")

    # M2/M3: 迁移学习
    for cfg in [
        TransferConfig(name="ResNet18", backbone="resnet18", hidden=256,
                       dropout=0.5, epochs=150, lr=1e-3, weight_decay=1e-3,
                       pca_dim=None, seeds=(0, 1, 2)),
        TransferConfig(name="DenseNet121", backbone="densenet121", hidden=256,
                       dropout=0.6, epochs=150, lr=1e-3, weight_decay=1e-3,
                       pca_dim=None, seeds=(0, 1, 2)),
    ]:
        print(f"\n== Model: {cfg.name} (transfer) ==", flush=True)
        backbone, _ = get_backbone(cfg.backbone)
        print("  extracting backbone features ...", flush=True)
        F = extract_features(backbone, X, device)
        res = run_transfer_cv(F, y, cfg, device, n_splits=5, cv_seed=42)
        results[cfg.name] = res
        reports[cfg.name] = _report(y, res["oof_preds"])
        plot_confusion_matrix(y, res["oof_preds"], cfg.name,
                              f"{cfg.name} confusion matrix (OOF)")

    plot_cv_comparison(results)

    summary = {
        model: {
            "oof_macro_f1": results[model]["oof_macro_f1"],
            "oof_accuracy": results[model].get("oof_accuracy", float(accuracy_score(y, results[model]["oof_preds"]))),
            "mean_fold_f1": results[model]["mean_fold_f1"],
            "std_fold_f1": results[model]["std_fold_f1"],
        }
        for model in results
    }
    out = {
        "summary": summary,
        "classification_report": {m: reports[m] for m in results},
        "fold_f1s": {m: results[m]["fold_f1s"] for m in results},
    }
    (OUTPUT / "model_comparison.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n===== 模型比较总结 =====", flush=True)
    for m, s in summary.items():
        print(f"{m}: OOF Macro-F1 {s['oof_macro_f1']:.4f}  "
              f"Accuracy {s['oof_accuracy']:.4f}  "
              f"fold {s['mean_fold_f1']:.4f} +/- {s['std_fold_f1']:.4f}", flush=True)
    best = max(summary, key=lambda k: summary[k]["oof_macro_f1"])
    print(f"\nBest model by OOF Macro-F1: {best}", flush=True)


if __name__ == "__main__":
    main()
