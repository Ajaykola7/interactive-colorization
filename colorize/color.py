"""sRGB <-> CIE Lab (D65) in PyTorch, and the CIEDE2000 colour difference.

Images are float tensors shaped (..., 3, H, W). RGB is in [0, 1]. Lab has L in
[0, 100] and a, b in roughly [-110, 110], in real Lab units: nothing here is
rescaled to [-1, 1] or squeezed into 8 bits, which is where colour code
usually goes wrong.
"""
from __future__ import annotations

import math

import torch

_RGB_TO_XYZ = ((0.4124564, 0.3575761, 0.1804375),
               (0.2126729, 0.7151522, 0.0721750),
               (0.0193339, 0.1191920, 0.9503041))
_WHITE = tuple(sum(row) for row in _RGB_TO_XYZ)          # so that RGB (1, 1, 1) is exactly a = b = 0
_DELTA = 6.0 / 29.0


def _matmul(matrix: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    return torch.einsum("ij,...jhw->...ihw", matrix, image)


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    linear = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb.clamp_min(0.0) + 0.055) / 1.055) ** 2.4)
    matrix = rgb.new_tensor(_RGB_TO_XYZ)
    white = rgb.new_tensor(_WHITE).view(3, 1, 1)
    t = _matmul(matrix, linear) / white
    f = torch.where(t > _DELTA ** 3, t.clamp_min(1e-8) ** (1.0 / 3.0), t / (3.0 * _DELTA ** 2) + 4.0 / 29.0)
    x, y, z = f.unbind(dim=-3)
    return torch.stack([116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)], dim=-3)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Inverse of rgb_to_lab. Colours outside the sRGB gamut are clipped to [0, 1]."""
    l, a, b = lab.unbind(dim=-3)
    y = (l + 16.0) / 116.0
    f = torch.stack([y + a / 500.0, y, y - b / 200.0], dim=-3)
    t = torch.where(f > _DELTA, f ** 3, 3.0 * _DELTA ** 2 * (f - 4.0 / 29.0))
    white = lab.new_tensor(_WHITE).view(3, 1, 1)
    inverse = torch.linalg.inv(torch.tensor(_RGB_TO_XYZ, dtype=torch.float64)).to(dtype=lab.dtype, device=lab.device)
    linear = _matmul(inverse, t * white).clamp(0.0, 1.0)
    return torch.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear.clamp_min(1e-8) ** (1.0 / 2.4) - 0.055)


def delta_e_2000(lab1: torch.Tensor, lab2: torch.Tensor) -> torch.Tensor:
    """Perceived difference between two colours, per pixel (Sharma et al., 2005).

    About 1 is just noticeable side by side; about 10 is plain at a glance.
    """
    l1, a1, b1 = lab1.unbind(dim=-3)
    l2, a2, b2 = lab2.unbind(dim=-3)
    mean_c = 0.5 * (torch.hypot(a1, b1) + torch.hypot(a2, b2))
    g = 0.5 * (1.0 - torch.sqrt(mean_c ** 7 / (mean_c ** 7 + 25.0 ** 7)))
    a1p, a2p = (1.0 + g) * a1, (1.0 + g) * a2
    c1, c2 = torch.hypot(a1p, b1), torch.hypot(a2p, b2)
    two_pi = 2.0 * math.pi
    h1, h2 = torch.atan2(b1, a1p) % two_pi, torch.atan2(b2, a2p) % two_pi
    no_hue = (c1 * c2) == 0.0

    dh = h2 - h1
    dh = torch.where(dh > math.pi, dh - two_pi, torch.where(dh < -math.pi, dh + two_pi, dh))
    dh = torch.where(no_hue, torch.zeros_like(dh), dh)
    dl, dc = l2 - l1, c2 - c1
    d_hue = 2.0 * torch.sqrt(c1 * c2) * torch.sin(0.5 * dh)

    mean_l, mean_cp = 0.5 * (l1 + l2), 0.5 * (c1 + c2)
    total = h1 + h2
    mean_h = torch.where((h1 - h2).abs() <= math.pi, 0.5 * total,
                         torch.where(total < two_pi, 0.5 * (total + two_pi), 0.5 * (total - two_pi)))
    mean_h = torch.where(no_hue, total, mean_h)

    rad = math.pi / 180.0
    t = (1.0 - 0.17 * torch.cos(mean_h - 30.0 * rad) + 0.24 * torch.cos(2.0 * mean_h)
         + 0.32 * torch.cos(3.0 * mean_h + 6.0 * rad) - 0.20 * torch.cos(4.0 * mean_h - 63.0 * rad))
    s_l = 1.0 + 0.015 * (mean_l - 50.0) ** 2 / torch.sqrt(20.0 + (mean_l - 50.0) ** 2)
    s_c = 1.0 + 0.045 * mean_cp
    s_h = 1.0 + 0.015 * mean_cp * t
    theta = 30.0 * rad * torch.exp(-((mean_h / rad - 275.0) / 25.0) ** 2)
    r_t = -torch.sin(2.0 * theta) * 2.0 * torch.sqrt(mean_cp ** 7 / (mean_cp ** 7 + 25.0 ** 7))
    tl, tc, th = dl / s_l, dc / s_c, d_hue / s_h
    return torch.sqrt((tl * tl + tc * tc + th * th + r_t * tc * th).clamp_min(0.0))
