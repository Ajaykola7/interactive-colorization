"""A small residual network that names what is in a 64 pixel image. Used to judge colours, not to make them."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, inside: int, outside: int, stride: int):
        super().__init__()
        self.conv1, self.norm1 = nn.Conv2d(inside, outside, 3, stride, 1, bias=False), nn.BatchNorm2d(outside)
        self.conv2, self.norm2 = nn.Conv2d(outside, outside, 3, 1, 1, bias=False), nn.BatchNorm2d(outside)
        self.skip = nn.Identity() if stride == 1 and inside == outside else nn.Sequential(nn.Conv2d(inside, outside, 1, stride, bias=False), nn.BatchNorm2d(outside))

    def forward(self, x):
        return F.relu(self.skip(x) + self.norm2(self.conv2(F.relu(self.norm1(self.conv1(x))))))


class Classifier(nn.Module):
    """ResNet-18 with a small first layer, as usual for small images."""

    def __init__(self, classes: int = 200, width: int = 64):
        super().__init__()
        layers, inside = [nn.Conv2d(3, width, 3, 2, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU()], width
        for level in range(4):
            outside = width * 2 ** level
            layers += [Block(inside, outside, 1 if level == 0 else 2), Block(outside, outside, 1)]
            inside = outside
        self.body, self.head = nn.Sequential(*layers), nn.Linear(inside, classes)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.head(self.body((rgb - 0.45) / 0.27).mean((2, 3)))
