"""The networks: the hint-aware colorizer, and two simple baselines."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _norm(channels: int) -> nn.BatchNorm2d:
    return nn.BatchNorm2d(channels)


class ResBlock(nn.Module):
    def __init__(self, inside: int, outside: int):
        super().__init__()
        self.norm1, self.conv1 = _norm(inside), nn.Conv2d(inside, outside, 3, padding=1)
        self.norm2, self.conv2 = _norm(outside), nn.Conv2d(outside, outside, 3, padding=1)
        self.skip = nn.Identity() if inside == outside else nn.Conv2d(inside, outside, 1)
        nn.init.zeros_(self.conv2.weight)            # the block starts as the identity, which trains more stably
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        return self.skip(x) + self.conv2(F.silu(self.norm2(h)))


class SelfAttention(nn.Module):
    """Lets distant parts of the image agree: the two ends of a bus should match."""

    def __init__(self, channels: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.norm = _norm(channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.out = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w).transpose(-1, -2).unbind(1)
        y = F.scaled_dot_product_attention(q, k, v)
        return x + self.out(y.transpose(-1, -2).reshape(b, c, h, w))


class Colorizer(nn.Module):
    """Residual U-Net with self-attention at the coarsest scale.

    Input: lightness plus colour hints (a, b, mask). Output: one score per
    colour bin for every pixel, or with outputs=2 a direct guess of (a, b).

    Colour varies slowly and the sharp detail is already in the lightness, so
    most of the work happens at half resolution and below. Only one thin layer
    each way runs at full resolution, to keep colour edges on object edges.
    """

    def __init__(self, outputs: int, widths=(32, 96, 160, 256), hints: bool = True):
        super().__init__()
        self.config = {"outputs": outputs, "widths": list(widths), "hints": hints}
        self.hints = hints
        self.stem = nn.Conv2d(4 if hints else 1, widths[0], 3, padding=1)
        self.shrink, self.down, self.up = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for inside, outside in zip(widths[:-1], widths[1:]):
            self.shrink.append(nn.Conv2d(inside, outside, 3, stride=2, padding=1))
            self.down.append(nn.Sequential(ResBlock(outside, outside), ResBlock(outside, outside)))
        deep = widths[-1]
        self.middle = nn.Sequential(SelfAttention(deep), ResBlock(deep, deep), SelfAttention(deep))
        for level in reversed(range(len(widths) - 1)):
            inside, outside = widths[level + 1] + widths[level], widths[level]
            if level == 0:
                outside = 2 * widths[0]
                self.up.append(nn.Sequential(nn.Conv2d(inside, outside, 3, padding=1)))
            else:
                self.up.append(nn.Sequential(ResBlock(inside, outside), ResBlock(outside, outside)))
        self.head = nn.Sequential(_norm(outside), nn.SiLU(), nn.Conv2d(outside, outputs, 1))

    @property
    def stride(self) -> int:
        """Image sides must be a multiple of this."""
        return 2 ** len(self.shrink)

    def forward(self, lightness: torch.Tensor, hints: torch.Tensor = None) -> torch.Tensor:
        if lightness.shape[-1] % self.stride or lightness.shape[-2] % self.stride:
            raise ValueError("image sides must be a multiple of %d" % self.stride)
        x = lightness / 50.0 - 1.0
        if self.hints:
            if hints is None:
                hints = lightness.new_zeros(lightness.shape[0], 3, *lightness.shape[2:])
            x = torch.cat([x, hints], dim=1)
        x = self.stem(x)
        kept = []
        for shrink, blocks in zip(self.shrink, self.down):
            kept.append(x)
            x = blocks(shrink(x))
        x = self.middle(x)
        for blocks in self.up:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = blocks(torch.cat([x, kept.pop()], dim=1))
        return self.head(x)


class PlainNet(nn.Module):
    """The textbook approach, as a baseline: a small convolutional
    encoder-decoder that predicts (a, b) directly with a tanh output, with or
    without U-Net skip connections."""

    def __init__(self, skips: bool, width: int = 64):
        super().__init__()
        self.config = {"skips": skips, "width": width}
        self.skips = skips

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        w = width
        self.encoder = nn.ModuleList([block(1, w), block(w, 2 * w), block(2 * w, 4 * w), block(4 * w, 8 * w)])
        self.widen = nn.ModuleList([nn.ConvTranspose2d(8 * w, 4 * w, 2, 2), nn.ConvTranspose2d(4 * w, 2 * w, 2, 2),
                                    nn.ConvTranspose2d(2 * w, w, 2, 2)])
        extra = 2 if skips else 1
        self.decoder = nn.ModuleList([block(extra * 4 * w, 4 * w), block(extra * 2 * w, 2 * w), block(extra * w, w)])
        self.head = nn.Conv2d(w, 2, 1)

    def forward(self, lightness: torch.Tensor, hints: torch.Tensor = None) -> torch.Tensor:
        x, kept = lightness / 50.0 - 1.0, []
        for level, blocks in enumerate(self.encoder):
            x = blocks(x if level == 0 else F.max_pool2d(x, 2))
            kept.append(x)
        for widen, blocks, skip in zip(self.widen, self.decoder, reversed(kept[:-1])):
            x = widen(x)
            x = blocks(torch.cat([x, skip], dim=1) if self.skips else x)
        return 110.0 * torch.tanh(self.head(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
