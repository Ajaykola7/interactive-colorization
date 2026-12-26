"""Colour a photo from the command line.

    python3 run.py photo.jpg                                     writes photo_color.png
    python3 run.py photo.jpg --hint 0.5,0.3,#b03020 --hint 0.1,0.1,#80a0d0

A hint is a position (as fractions of the width and height, from the top left) and a colour.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageOps

from colorize.checkpoint import Predictor
from colorize.color import rgb_to_lab
from colorize.photo import Painter

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_hint(text: str):
    try:
        x, y, color = text.split(",")
        rgb = [int(color.strip().lstrip("#")[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
        lab = rgb_to_lab(torch.tensor(rgb).view(3, 1, 1)).flatten().tolist()
        hint = float(x), float(y), lab[1], lab[2]
        if not (0 <= hint[0] <= 1 and 0 <= hint[1] <= 1):
            raise ValueError
        return hint
    except ValueError:
        raise argparse.ArgumentTypeError("%r is not x,y,#rrggbb with x and y between 0 and 1" % text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photo")
    parser.add_argument("--hint", type=parse_hint, action="append", default=[], metavar="X,Y,#RRGGBB")
    parser.add_argument("--out")
    parser.add_argument("--vividness", type=float, help="0 is cautious and rather grey, 1 is as vivid as it gets")
    parser.add_argument("--weights", default=os.path.join(HERE, "weights", "ours.pt"))
    arguments = parser.parse_args()
    out = arguments.out or os.path.splitext(arguments.photo)[0] + "_color.png"
    if os.path.abspath(out) == os.path.abspath(arguments.photo):
        sys.exit("that would overwrite the original")
    with Image.open(arguments.photo) as image:
        pixels = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    painter = Painter(Predictor.load(arguments.weights))
    Image.fromarray(painter.colorize(pixels, arguments.hint, arguments.vividness)).save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
