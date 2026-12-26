"""The ab plane cut into a grid of colour bins.

Predicting one average colour per pixel makes a model hedge: a car that could
be red or blue comes out grey-brown. Predicting a probability for every colour
bin lets it say "red or blue", and the decoder then commits to one. This
follows Zhang, Isola and Efros, "Colorful Image Colorization" (2016).
"""
from __future__ import annotations

import torch

from .color import rgb_to_lab

GRID = 10                # bin spacing, Lab units
HALF = 12                # bins run from -HALF*GRID to +HALF*GRID on each axis
NEIGHBOURS = 5           # a colour is spread over its 5 nearest bins
SIGMA = 5.0


def gamut_bins(steps: int = 64) -> torch.Tensor:
    """Centres (Q, 2) of the bins that some sRGB colour actually falls in.

    Most of the square ab grid is impossible on a screen, so it is left out.
    """
    axis = torch.linspace(0.0, 1.0, steps, dtype=torch.float64)
    r, g, b = torch.meshgrid(axis, axis, axis, indexing="ij")
    cube = torch.stack([r.reshape(-1), g.reshape(-1), b.reshape(-1)])[:, :, None]          # (3, N, 1)
    ab = rgb_to_lab(cube)[1:, :, 0].T
    cells = torch.unique(torch.round(ab / GRID).long(), dim=0)
    return (cells * GRID).to(torch.float32)


class ColorBins:
    """Converts ab colours to bin probabilities and back."""

    def __init__(self, centers: torch.Tensor = None, device="cpu"):
        self.centers = (gamut_bins() if centers is None else centers.float()).to(device)
        # Lookup table: every whole-number (a, b) -> its nearest bins and their weights.
        size = 2 * HALF * GRID + 1
        axis = torch.arange(size, dtype=torch.float32) - HALF * GRID
        points = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).reshape(-1, 2)
        near, index = torch.cdist(points, self.centers.cpu()).topk(NEIGHBOURS, dim=1, largest=False)
        weight = torch.exp(-near ** 2 / (2.0 * SIGMA ** 2))
        self._size = size
        self._index = index.to(device)
        self._weight = (weight / weight.sum(dim=1, keepdim=True)).to(device)

    def __len__(self) -> int:
        return self.centers.shape[0]

    def encode(self, ab: torch.Tensor):
        """(B, 2, H, W) -> bin indices and weights, each (B, 5, H, W). Weights sum to 1."""
        cell = (ab.round().long() + HALF * GRID).clamp(0, self._size - 1)
        flat = cell[:, 0] * self._size + cell[:, 1]
        return self._index[flat].permute(0, 3, 1, 2), self._weight[flat].permute(0, 3, 1, 2)

    def decode(self, logits: torch.Tensor, temperature: float = 0.38) -> torch.Tensor:
        """Annealed mean: sharpen the distribution, then take its average.

        temperature 1 gives the plain mean, which is safe and washed out. Near
        0 it gives the single most likely bin, which is vivid and blotchy.
        """
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        p = torch.softmax(logits / temperature, dim=1)
        return torch.einsum("bqhw,qc->bchw", p, self.centers.to(p.dtype))

    def suggest(self, logits: torch.Tensor, row: int, col: int, count: int = 5, spacing: float = 18.0, least: float = 0.005):
        """The most likely distinct colours for one pixel of one image:
        [(a, b, probability), ...], best first. Used as a palette in the demo.

        Colours closer than `spacing` count as one, and their probabilities add up."""
        p = torch.softmax(logits[0, :, row, col], dim=0).cpu()
        apart = torch.cdist(self.centers.cpu(), self.centers.cpu())
        chosen = []
        while len(chosen) < count:
            index = int(p.argmax())
            group = apart[index] < spacing
            share = p[group].sum().item()
            if share < least:
                break
            a, b = self.centers[index].tolist()
            chosen.append((a, b, share))
            p[group] = 0.0
        return chosen


def rebalancing_weights(frequency: torch.Tensor, mix: float = 0.5) -> torch.Tensor:
    """Loss weight per bin, so that rare vivid colours are not drowned out by
    sky, wall and skin. mix = 1 weights all bins equally. The average weight of
    a training pixel is 1."""
    p = frequency / frequency.sum()
    weight = 1.0 / ((1.0 - mix) * p + mix / p.numel())
    return weight / (p * weight).sum()
