"""数据探索、基线模型与 CNN 配置的交叉验证。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager

FONT_CANDIDATES = (
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
FONT_NAME = "DejaVu Sans"
for font_path in FONT_CANDIDATES:
    if Path(font_path).is_file():
        font_manager.fontManager.addfont(font_path)
        FONT_NAME = font_manager.FontProperties(fname=font_path).get_name()
        break
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report

from baselines import run_baselines
from cnn import MEAN, STD, Config, make_model, prepare_X, run_cv
from data import class_distribution, ensure_dirs, FIG, OUTPUT, load_train

plt.rcParams["font.family"] = FONT_NAME
plt.rcParams["axes.unicode_minus"] = False


def plot_distribution(y: np.ndarray) -> None:
    dist = class_distribution(y)
    labels = list(range(10))
    names = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]
    counts = [dist[c] for c in labels]
    plt.figure(figsize=(8, 4.5))
    bars = plt.bar(labels, counts, color=plt.cm.tab10(np.arange(10) / 10))
    for i, c in enumerate(counts):
        plt.text(i, c + 1.5, str(c), ha="center", va="bottom", fontsize=9)
    plt.xticks(labels, [f"{l} {n}" for l, n in zip(labels, names)], rotation=0)
    plt.xlabel("类别")
    plt.ylabel("样本数")
    plt.title("训练集类别分布（长尾分布）")
    plt.tight_layout()
    plt.savefig(FIG / "class_distribution.png", dpi=150)
    plt.close()


def plot_samples(X: np.ndarray, y: np.ndarray) -> None:
    names = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.6))
    for c in range(10):
        idx = np.where(y == c)[0][0]
        ax = axes[c // 5, c % 5]
        ax.imshow(X[idx])
        ax.set_title(f"{c} {names[c]}", fontsize=10)
        ax.axis("off")
    fig.suptitle("各类别示例图")
    plt.tight_layout()
    plt.savefig(FIG / "class_samples.png", dpi=150)
    plt.close()


def run_cnn_experiments(X: np.ndarray, y: np.ndarray) -> dict:
    Xp = prepare_X(X)
    device = torch.device("cpu")
    configs = [
        Config(name="cnn_v1_basic", epochs=40, augment=False, class_weight=False),
        Config(name="cnn_v2_aug", epochs=40, augment=True, class_weight=False),
        Config(name="cnn_v3_aug_cw", epochs=40, augment=True, class_weight=True,
               label_smoothing=0.05),
        Config(name="cnn_v4_aug_cw_tta", epochs=40, augment=True, class_weight=True,
               label_smoothing=0.05, tta=True),
    ]
    results = {}
    for cfg in configs:
        print(f"\n== {cfg.name} ==")
        model = make_model(cfg)
        res = run_cv(model, Xp, y, cfg, device, n_splits=5, seed=42, verbose=True)
        results[cfg.name] = res
        print(f"  OOF Macro-F1 {res['oof_macro_f1']:.4f} "
              f"(fold {res['mean_fold_f1']:.4f} +/- {res['std_fold_f1']:.4f})")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-baselines", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    _, X, y = load_train()
    dist = class_distribution(y)
    print("类别分布:", dist)

    plot_distribution(y)
    plot_samples(X, y)

    analysis = {
        "n_train": int(len(X)),
        "n_classes": 10,
        "class_distribution": dist,
        "image_size": list(X.shape[1:3]),
        "channels": int(X.shape[3]),
    }
    (OUTPUT / "analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if not args.skip_baselines:
        print("\n== 传统基线 ==")
        baselines = run_baselines(X, y)
        (OUTPUT / "baselines.json").write_text(
            json.dumps(baselines, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print("\n== CNN 配置 ==")
    cnn_results = run_cnn_experiments(X, y)
    (OUTPUT / "cnn_cv.json").write_text(
        json.dumps(cnn_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n完成。")


if __name__ == "__main__":
    main()
