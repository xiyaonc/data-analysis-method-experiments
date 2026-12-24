"""额外可视化：三模型每类 F1 对比。"""
from __future__ import annotations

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

from data import FIG, ROOT


plt.rcParams["font.family"] = FONT_NAME
plt.rcParams["axes.unicode_minus"] = False

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]


def main() -> None:
    comparison_path = (
        ROOT
        / "results"
        / "iteration-01-three-model-comparison"
        / "model_comparison.json"
    )
    data = json.loads(comparison_path.read_text(encoding="utf-8"))
    reports = data["classification_report"]
    models = list(reports.keys())
    x = np.arange(10)
    width = 0.28
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, model in enumerate(models):
        f1s = [reports[model][str(c)]["f1-score"] for c in range(10)]
        ax.bar(x + (i - 1) * width, f1s, width, label=model)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
    ax.set_ylabel("F1-score")
    ax.set_title("Per-class F1-score comparison (OOF)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG / "per_class_f1.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
