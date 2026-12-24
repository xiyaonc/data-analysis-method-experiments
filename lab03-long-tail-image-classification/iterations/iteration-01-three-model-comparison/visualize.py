"""实验可视化（类别名保持英文）。"""
from __future__ import annotations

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
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from data import FIG


plt.rcParams["font.family"] = FONT_NAME
plt.rcParams["axes.unicode_minus"] = False

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]


def plot_class_distribution(y: np.ndarray) -> None:
    counts = [int((y == c).sum()) for c in range(10)]
    plt.figure(figsize=(9, 5))
    colors = plt.cm.tab10(np.arange(10) / 10)
    bars = plt.bar(CLASS_NAMES, counts, color=colors)
    for i, c in enumerate(counts):
        plt.text(i, c + 1.5, str(c), ha="center", va="bottom", fontsize=9)
    plt.ylabel("Number of samples")
    plt.title("Training set class distribution (long-tail)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(FIG / "class_distribution.png", dpi=150)
    plt.close()


def plot_class_samples(X: np.ndarray, y: np.ndarray) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(11, 5))
    for c in range(10):
        idx = np.where(y == c)[0][0]
        ax = axes[c // 5, c % 5]
        ax.imshow(X[idx])
        ax.set_title(f"{c}: {CLASS_NAMES[c]}", fontsize=10)
        ax.axis("off")
    fig.suptitle("One sample image per class")
    plt.tight_layout()
    plt.savefig(FIG / "class_samples.png", dpi=150)
    plt.close()


def plot_mean_images(X: np.ndarray, y: np.ndarray) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(11, 5))
    means = []
    for c in range(10):
        means.append(X[y == c].mean(axis=0))
    for c in range(10):
        ax = axes[c // 5, c % 5]
        ax.imshow(means[c].astype(np.uint8))
        ax.set_title(f"{c}: {CLASS_NAMES[c]}", fontsize=10)
        ax.axis("off")
    fig.suptitle("Mean image per class")
    plt.tight_layout()
    plt.savefig(FIG / "mean_images.png", dpi=150)
    plt.close()


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          name: str, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, xticks_rotation=45)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(FIG / f"confusion_matrix_{name}.png", dpi=150)
    plt.close()


def plot_cv_comparison(results: dict[str, dict]) -> None:
    names = list(results.keys())
    means = [results[n]["mean_fold_f1"] for n in names]
    stds = [results[n]["std_fold_f1"] for n in names]
    oofs = [results[n]["oof_macro_f1"] for n in names]
    x = np.arange(len(names))
    plt.figure(figsize=(8, 5))
    plt.bar(x, means, yerr=stds, capsize=5, color=plt.cm.viridis(np.linspace(0.25, 0.85, len(names))))
    plt.scatter(x, oofs, color="red", marker="D", s=55, label="OOF Macro-F1")
    plt.xticks(x, names, rotation=15, ha="right")
    plt.ylabel("Macro-F1")
    plt.title("5-fold CV Macro-F1 comparison (multi-seed averaged)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "cv_comparison.png", dpi=150)
    plt.close()
