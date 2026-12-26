"""Colour hints: small patches whose true colour the model is told."""
from __future__ import annotations

from typing import Sequence, Tuple

import torch

AB_SCALE = 110.0


def empty_hints(batch: int, height: int, width: int, device="cpu") -> torch.Tensor:
    """(B, 3, H, W): hinted a, hinted b (both divided by 110), and a 0/1 mask.

    The mask is needed because "no hint here" and "this is grey" would
    otherwise look the same."""
    return torch.zeros(batch, 3, height, width, device=device)


def random_hints(ab: torch.Tensor, counts: torch.Tensor, max_radius: int, generator: torch.Generator = None) -> torch.Tensor:
    """Simulate a user: reveal counts[i] square patches of image i.

    Each patch carries the mean true colour under it. Radius is uniform in
    0..max_radius (1 to 2r+1 pixels across).
    """
    batch, _, height, width = ab.shape
    hints = empty_hints(batch, height, width, ab.device)
    most = int(counts.max().item()) if counts.numel() else 0
    if most == 0:
        return hints

    def draw(high):
        return torch.randint(0, high, (batch, most), generator=generator,
                             device=generator.device if generator is not None else "cpu").to(ab.device)

    rows, cols, radius = draw(height), draw(width), draw(max_radius + 1)
    y = torch.arange(height, device=ab.device).view(1, height, 1)
    x = torch.arange(width, device=ab.device).view(1, 1, width)
    for k in range(most):
        inside = (((y - rows[:, k].view(-1, 1, 1)).abs() <= radius[:, k].view(-1, 1, 1))
                  & ((x - cols[:, k].view(-1, 1, 1)).abs() <= radius[:, k].view(-1, 1, 1))
                  & (counts.to(ab.device) > k).view(-1, 1, 1)).unsqueeze(1).to(ab.dtype)
        area = inside.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        color = (ab * inside).sum(dim=(2, 3), keepdim=True) / area
        hints[:, :2] = hints[:, :2] * (1.0 - inside) + inside * color / AB_SCALE
        hints[:, 2:] = torch.maximum(hints[:, 2:], inside)
    return hints


def training_counts(batch: int, generator: torch.Generator, none: float = 0.35, mean: float = 8.0, most: int = 40) -> torch.Tensor:
    """How many hints each training image gets: none for 35% of them, so the
    model also learns to work alone, and a geometric number for the rest."""
    u = torch.rand(batch, generator=generator).clamp_min(1e-12)
    count = 1 + torch.floor(torch.log(u) / torch.log(torch.tensor(1.0 - 1.0 / mean)))
    count = count.clamp(1, most).long()
    count[torch.rand(batch, generator=generator) < none] = 0
    return count


def user_hints(points: Sequence[Tuple[float, float, float, float]], height: int, width: int, radius: int = 1) -> torch.Tensor:
    """Hints from a person: (x, y, a, b) with x and y as fractions of the image size."""
    hints = empty_hints(1, height, width)
    for x, y, a, b in points:
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError("hint positions are fractions between 0 and 1")
        col, row = min(int(x * width), width - 1), min(int(y * height), height - 1)
        area = (0, slice(None), slice(max(0, row - radius), row + radius + 1), slice(max(0, col - radius), col + radius + 1))
        hints[area] = torch.tensor([a / AB_SCALE, b / AB_SCALE, 1.0]).view(3, 1, 1)
    return hints
