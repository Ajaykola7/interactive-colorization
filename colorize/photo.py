"""Colour a photo of any size with a network that only ever saw 64 pixel images.

Colour is smooth and the sharp detail is all in the lightness, which is already
known at full resolution. So the network colours a small copy, and the colours
are then scaled up along the edges of the full-size lightness (the fast guided
filter of He and Sun, 2015). Plain scaling would smear colour over edges.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F

from .checkpoint import Predictor
from .color import lab_to_rgb, rgb_to_lab
from .hints import user_hints

Hint = Tuple[float, float, float, float]        # x, y (fractions of the image), a, b


def guided_upsample(ab: torch.Tensor, small: torch.Tensor, large: torch.Tensor, radius: int = 2, smooth: float = 5.0) -> torch.Tensor:
    """Scale ab (B, 2, h, w) up to the size of `large` (B, 1, H, W), following the lightness `small` was made from.

    In every small window, colour is written as a straight line in lightness.
    Those lines are scaled up and applied to the full-size lightness.
    `smooth` is the lightness contrast (0 to 100) below which an edge is ignored.
    """
    def mean(x):
        return F.avg_pool2d(x, 2 * radius + 1, stride=1, padding=radius, count_include_pad=False)

    ml, mc = mean(small), mean(ab)
    slope = (mean(small * ab) - ml * mc) / (mean(small * small) - ml * ml + smooth ** 2)
    offset = mc - slope * ml
    slope, offset = (F.interpolate(mean(x), size=large.shape[-2:], mode="bilinear", align_corners=False) for x in (slope, offset))
    return slope * large + offset


def small_size(height: int, width: int, side: int, stride: int) -> Tuple[int, int]:
    """Size of the small copy: the shorter side near `side`, both a multiple of the network's stride, at most 3 times as long as wide."""
    scale = side / min(height, width)
    fit = lambda n: int(np.clip(round(n * scale / stride), side // stride, 3 * side // stride)) * stride          # noqa: E731
    return fit(height), fit(width)


class Painter:
    """Colours photos, and takes colour hints into account."""

    def __init__(self, predictor: Predictor, side: int = 64):
        self.predictor, self.side = predictor, side

    def _small(self, image: np.ndarray):
        image = np.array(image)
        if image.dtype != np.uint8 or image.ndim not in (2, 3) or min(image.shape[:2]) < 8:
            raise ValueError("expected an 8-bit image of at least 8 x 8 pixels")
        if image.ndim == 2:
            image = np.repeat(image[:, :, None], 3, axis=2)
        rgb = torch.from_numpy(image[:, :, :3].copy()).permute(2, 0, 1)[None].float() / 255.0
        lightness = rgb_to_lab(rgb)[:, :1]                              # whatever colour the photo had is dropped here
        size = small_size(*lightness.shape[-2:], self.side, 8)
        return lightness, F.interpolate(lightness, size=size, mode="bilinear", align_corners=False, antialias=True)

    def colorize(self, image: np.ndarray, hints: Sequence[Hint] = (), vividness: float = None) -> np.ndarray:
        """uint8 photo, grey or colour -> uint8 RGB of the same size."""
        lightness, small = self._small(image)
        given = user_hints(hints, *small.shape[-2:], radius=1) if hints else None
        ab, _ = self.predictor(small, given, vividness)
        ab = guided_upsample(ab.cpu(), small, lightness)
        rgb = lab_to_rgb(torch.cat([lightness, ab], dim=1))[0]
        return (rgb * 255.0).round().byte().permute(1, 2, 0).numpy()

    def suggest(self, image: np.ndarray, x: float, y: float, hints: Sequence[Hint] = (), count: int = 6):
        """Likely colours for one spot, best first: [(a, b, share), ...].

        These come from the raw output, where rare colours count for more: a
        palette should offer the red door and not five shades of grey."""
        if self.predictor.bins is None:
            raise ValueError("this model predicts one colour only, so it has nothing to suggest")
        _, small = self._small(image)
        given = user_hints(hints, *small.shape[-2:], radius=1) if hints else None
        _, logits = self.predictor(small, given)
        row, col = (min(int(f * n), n - 1) for f, n in ((y, small.shape[-2]), (x, small.shape[-1])))
        return self.predictor.bins.suggest(logits, row, col, count)
