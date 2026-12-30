"""Draw docs/examples.png: the two sample photos in samples/, coloured by every method.

    python3 scripts/examples.py        (once all four networks are trained)

No network saw these photos in training. Each is coloured at full size through colorize/photo.py.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from colorize.checkpoint import Predictor  # noqa: E402
from colorize.color import lab_to_rgb, rgb_to_lab  # noqa: E402
from colorize.photo import Painter, small_size  # noqa: E402

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PHOTOS, HINTS, COLUMNS = ("temple", "dahlia"), 10, 4
METHODS = (("CNN", "cnn"), ("U-Net", "unet"), ("This network, squared error", "ours-l2"), ("This network", "ours"))


def to_lab(photo):
    return rgb_to_lab(torch.from_numpy(photo.copy()).permute(2, 0, 1)[None].float() / 255.0)


def grey(photo):
    """The photo with its colour dropped: what every method is given."""
    lab = to_lab(photo)
    rgb = lab_to_rgb(torch.cat([lab[:, :1], torch.zeros_like(lab[:, 1:])], 1))[0]
    return (rgb * 255.0).round().byte().permute(1, 2, 0).numpy()


def true_hints(photo, count, side, generator):
    """`count` hints at random places, each the photo's own colour there, as a person who knew the colours could give."""
    lab = to_lab(photo)
    size = small_size(*lab.shape[-2:], side, 8)
    ab = F.interpolate(lab[:, 1:], size=size, mode="bilinear", align_corners=False, antialias=True)[0]
    rows, cols = (torch.randint(0, n, (count,), generator=generator).tolist() for n in size)
    return [((c + 0.5) / size[1], (r + 0.5) / size[0], float(ab[0, r, c]), float(ab[1, r, c])) for r, c in zip(rows, cols)]


def main():
    painters = {name: Painter(Predictor.load(os.path.join(HERE, "weights", name + ".pt"))) for _, name in METHODS}
    generator = torch.Generator().manual_seed(0)
    rows = 2 * len(PHOTOS)
    figure, axes = plt.subplots(rows, COLUMNS, figsize=(11.6, 8.5), dpi=110)
    figure.subplots_adjust(0.004, 0.004, 0.996, 0.968, 0.02, 0.14)
    for ax in axes.ravel():
        ax.set_axis_off()
    for index, name in enumerate(PHOTOS):
        with Image.open(os.path.join(HERE, "samples", name + ".jpg")) as image:
            photo = np.asarray(image.convert("RGB"))
        hints = true_hints(photo, HINTS, painters["ours"].side, generator)
        panels = [("Grey input", grey(photo), None)]
        panels += [(title, painters[key].colorize(photo), None) for title, key in METHODS]
        panels += [("This network, %d hints (dots)" % HINTS, painters["ours"].colorize(photo, hints), hints), ("Original", photo, None)]
        for ax, (title, picture, dots) in zip(axes[2 * index:2 * index + 2].ravel(), panels):
            ax.imshow(picture, interpolation="bilinear")
            ax.set_title(title, fontsize=10.5, color="#1f2430", pad=4)
            if dots:
                height, width = picture.shape[:2]
                ax.scatter([x * width for x, _, _, _ in dots], [y * height for _, y, _, _ in dots], s=14, facecolors="none", edgecolors="white", linewidths=1.2)
                ax.set_xlim(0, width)
                ax.set_ylim(height, 0)
    figure.savefig(os.path.join(HERE, "docs", "examples.png"), metadata={"Software": None})


if __name__ == "__main__":
    main()
