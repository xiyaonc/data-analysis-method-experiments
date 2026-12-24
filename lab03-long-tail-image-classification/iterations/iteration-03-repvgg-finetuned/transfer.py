"""RepVGG-A0 微调所需的类别权重工具。"""
from __future__ import annotations

import numpy as np
import torch


def _class_weights(y: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y, minlength=10).astype(np.float32)
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.mean()
    return torch.from_numpy(weights.astype(np.float32))
