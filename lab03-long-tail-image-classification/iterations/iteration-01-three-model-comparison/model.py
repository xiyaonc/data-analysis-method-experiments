"""卷积神经网络模型。"""
from __future__ import annotations

import torch
from torch import nn


class Block(nn.Module):
    """Conv -> BN -> ReLU -> Conv -> BN -> ReLU -> MaxPool，可选 dropout。"""

    def __init__(self, in_c: int, out_c: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.dropout(x)
        return self.pool(x)


class CNN(nn.Module):
    """4 个卷积块 + 全局平均池化 + 全连接分类头。"""

    def __init__(self, widths: tuple[int, int, int, int] = (32, 64, 128, 256),
                 dropout: float = 0.2, fc_dropout: float = 0.5,
                 num_classes: int = 10) -> None:
        super().__init__()
        layers = []
        prev = 3
        for w in widths:
            layers.append(Block(prev, w, dropout=dropout))
            prev = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(fc_dropout),
            nn.Linear(prev, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.head(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
