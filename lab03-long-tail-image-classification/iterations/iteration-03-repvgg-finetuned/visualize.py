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
