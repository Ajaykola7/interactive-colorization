"""Image quality scores, one number per image.

RGB images must be in [0, 1], and that is checked. A classic mistake is to
score [0, 1] images with a peak value of 255: every PSNR then comes out
48.13 dB too high (20 * log10(255)) and SSIM sits near 1 whatever the picture
looks like.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .color import delta_e_2000, rgb_to_lab


def _check(*images: torch.Tensor) -> None:
    for image in images:
        if image.dim() != 4 or image.shape[1] != 3:
            raise ValueError("expected RGB images shaped (batch, 3, height, width)")
        if not image.is_floating_point() or image.min() < -1e-4 or image.max() > 1.0 + 1e-4:
            raise ValueError("RGB images must be floats in [0, 1]")
    if len({tuple(image.shape) for image in images}) > 1:
        raise ValueError("images must have the same shape")


def psnr(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Peak signal-to-noise ratio in dB, over all three RGB channels. Identical images give 100."""
    _check(predicted, target)
    mse = ((predicted - target) ** 2).mean(dim=(1, 2, 3))
    return -10.0 * torch.log10(mse.clamp_min(1e-10))


def ssim(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Structural similarity with the standard 11-pixel Gaussian window, averaged over channels."""
    _check(predicted, target)
    offset = torch.arange(11, dtype=predicted.dtype, device=predicted.device) - 5.0
    g = torch.exp(-offset ** 2 / (2.0 * 1.5 ** 2))
    g = g / g.sum()
    window = torch.outer(g, g).expand(3, 1, 11, 11)

    def blur(x):
        return F.conv2d(x, window, groups=3)

    mp, mt = blur(predicted), blur(target)
    vp = blur(predicted * predicted) - mp * mp
    vt = blur(target * target) - mt * mt
    cov = blur(predicted * target) - mp * mt
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    score = ((2.0 * mp * mt + c1) * (2.0 * cov + c2)) / ((mp * mp + mt * mt + c1) * (vp + vt + c2))
    return score.mean(dim=(1, 2, 3))


def color_error(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean CIEDE2000 difference: how far off the colours look to a person."""
    _check(predicted, target)
    return delta_e_2000(rgb_to_lab(predicted), rgb_to_lab(target)).mean(dim=(1, 2))


def colorfulness(image: torch.Tensor) -> torch.Tensor:
    """Hasler and Suesstrunk (2003), on the usual 0-255 scale. 0 is grey; a vivid photo is above 50."""
    _check(image)
    r, g, b = (255.0 * image).unbind(dim=1)
    rg, yb = r - g, 0.5 * (r + g) - b
    spread = torch.sqrt(rg.var(dim=(1, 2), unbiased=False) + yb.var(dim=(1, 2), unbiased=False))
    centre = torch.sqrt(rg.mean(dim=(1, 2)) ** 2 + yb.mean(dim=(1, 2)) ** 2)
    return spread + 0.3 * centre


def bootstrap_interval(values: torch.Tensor, resamples: int = 2000, seed: int = 0):
    """95% interval for the mean of per-image scores."""
    values = values.double().cpu()
    generator = torch.Generator().manual_seed(seed)
    means = torch.stack([values[torch.randint(0, len(values), (len(values),), generator=generator)].mean()
                         for _ in range(resamples)])
    low, high = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.float64))
    return values.mean().item(), low.item(), high.item()
