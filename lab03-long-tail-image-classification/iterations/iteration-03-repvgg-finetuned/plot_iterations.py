"""正式版本与最终模型的可视化。"""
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

from data import FIG, OUTPUT, ROOT


plt.rcParams["font.family"] = FONT_NAME
plt.rcParams["axes.unicode_minus"] = False
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]


def main() -> None:
    version_data = json.loads(
        (ROOT / "results" / "iterations.json").read_text(encoding="utf-8")
    )
    versions = version_data["versions"]
    labels = [v["version"] for v in versions]
    f1s = [v["oof_macro_f1"] for v in versions]
    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, f1s, color=plt.cm.viridis(np.linspace(0.25, 0.9, len(labels))))
    for b, v in zip(bars, f1s):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.4f}",
                 ha="center", fontsize=9)
    plt.ylim(0, 0.8)
    plt.ylabel("OOF Macro-F1")
    plt.title("Formal versions: OOF Macro-F1")
    plt.tight_layout()
    plt.savefig(FIG / "iteration_macro_f1.png", dpi=150)
    plt.close()

    final = json.loads(
        (OUTPUT / "repvgg_finetune_final.json").read_text(encoding="utf-8")
    )
    rep = final["classification_report"]
    plt.figure(figsize=(10, 5))
    vals = [rep[name]["f1-score"] for name in CLASS_NAMES]
    bars = plt.bar(CLASS_NAMES, vals, color=plt.cm.tab10(np.arange(10) / 10))
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}",
                 ha="center", fontsize=8)
    plt.ylim(0, 1.0)
    plt.ylabel("F1-score")
    plt.title("Final RepVGG-A0 fine-tuned model: per-class F1 (OOF)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(FIG / "repvgg_per_class_f1.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
