"""数据加载与预处理。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


EXPERIMENT_DIR = Path(__file__).resolve().parents[0]
ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "data" / "student_package"
OUTPUT = ROOT / "results" / "experiments" / EXPERIMENT_DIR.name
FIG = OUTPUT
METRICS = OUTPUT
REPORTS = ROOT / "results"


def load_train() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """读取训练集，返回 (df, X(N,32,32,3) uint8, y(N,) int64)。"""
    df = pd.read_csv(PACKAGE / "train.csv")
    images = []
    for image_id in df["image_id"]:
        with Image.open(PACKAGE / "train" / f"{image_id}.png") as im:
            images.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
    X = np.stack(images, axis=0)
    y = df["label"].to_numpy(dtype=np.int64)
    return df, X, y


def load_test_ids() -> list[str]:
    """按 sample_submission 顺序返回测试 image_id 列表。"""
    sub = pd.read_csv(PACKAGE / "sample_submission.csv")
    return sub["image_id"].astype(str).tolist()


def load_test_images(ids: list[str]) -> np.ndarray:
    images = []
    for image_id in ids:
        with Image.open(PACKAGE / "test" / f"{image_id}.png") as im:
            images.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
    return np.stack(images, axis=0)


def class_distribution(y: np.ndarray) -> dict[int, int]:
    return {c: int((y == c).sum()) for c in range(10)}


def compute_mean_std(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = X.astype(np.float32) / 255.0
    x = x.transpose(0, 3, 1, 2)  # N,C,H,W
    return x.mean(axis=(0, 2, 3)), x.std(axis=(0, 2, 3))


def ensure_dirs() -> None:
    for directory in (OUTPUT, FIG, METRICS, REPORTS):
        directory.mkdir(parents=True, exist_ok=True)
