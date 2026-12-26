"""Every number in the README, from the 8,000 test images nothing was tuned on.

    python3 evaluate.py

Needs the four trained colorizers and the judge in weights/ (train.py, train_classifier.py).
Writes results/evaluation.json and prints the tables.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from colorize import metrics
from colorize.checkpoint import VIVIDNESS, Predictor
from colorize.classifier import Classifier
from colorize.color import lab_to_rgb
from colorize.data import load_validation, to_lab, to_rgb
from colorize.hints import random_hints
from train import DEFAULT_DATA, HERE, pick_device

HINT_COUNTS = (0, 1, 2, 5, 10, 20, 50)
BATCH = 200


class Judge:
    def __init__(self, path: str, device: str):
        data = torch.load(path, map_location="cpu", weights_only=True)
        self.names, self.model = data["names"], Classifier(len(data["names"])).to(device).eval()
        self.model.load_state_dict(data["state"])

    @torch.no_grad()
    def right(self, rgb: torch.Tensor, wnids) -> torch.Tensor:
        return (self.model(rgb).argmax(1).cpu() == torch.tensor([self.names.index(w) for w in wnids])).float()


def run(make_ab, images, wnids, judge, device):
    """Scores per image for a function that turns a Lab batch into ab channels."""
    scores = {k: [] for k in ("psnr", "ssim", "color_error", "colorfulness", "accuracy")}
    for start in range(0, len(images), BATCH):
        part = slice(start, start + BATCH)
        lab, truth = to_lab(images[part], device), to_rgb(images[part], device)
        out = lab_to_rgb(torch.cat([lab[:, :1], make_ab(lab)], 1))
        out = (out * 255).round() / 255                                    # as it would be saved
        for name, value in (("psnr", metrics.psnr(out, truth)), ("ssim", metrics.ssim(out, truth)), ("color_error", metrics.color_error(out, truth)),
                            ("colorfulness", metrics.colorfulness(out)), ("accuracy", judge.right(out, wnids[part]) if judge else torch.zeros(0))):
            scores[name].append(value.cpu())
    return {k: torch.cat(v) for k, v in scores.items() if sum(map(len, v))}


def choose_vividness(predictor, images, device) -> dict:
    """The most cautious setting whose pictures are still at least 90% as colourful as real photos, on the tuning images."""
    real = np.mean([metrics.colorfulness(to_rgb(images[i:i + BATCH], device)).mean().item() for i in range(0, len(images), BATCH)])
    curve = []
    for vividness in np.round(np.arange(0.0, 1.01, 0.05), 2).tolist():
        s = run(lambda lab: predictor(lab[:, :1], vividness=vividness)[0], images, None, None, device)
        curve.append({"vividness": vividness, **{k: v.mean().item() for k, v in s.items()}})
    chosen = min((row["vividness"] for row in curve if row["colorfulness"] >= 0.9 * real), default=1.0)
    return {"real_colorfulness": real, "chosen": chosen, "curve": curve}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=DEFAULT_DATA)
    args = parser.parse_args()
    device = pick_device()
    tuning, _, test, wnids = load_validation(args.data)
    weights = lambda name: os.path.join(HERE, "weights", name + ".pt")                          # noqa: E731
    models = {name: Predictor.load(weights(name), device) for name in ("cnn", "unet", "ours-l2", "ours")}
    judge = Judge(weights("judge"), device)

    vivid = choose_vividness(models["ours"], tuning, device)
    print("vividness chosen on the tuning images: %.2f (the default in the code is %.2f)\n" % (vivid["chosen"], VIVIDNESS))
    plain = lambda name: lambda lab: models[name](lab[:, :1])[0]                                # noqa: E731
    versions = {"No colour at all": lambda lab: torch.zeros_like(lab[:, 1:]),
                "CNN, mean squared error": plain("cnn"), "U-Net, mean squared error": plain("unet"),
                "This network, mean squared error": plain("ours-l2"),
                "This network, colour bins, cautious": lambda lab: models["ours"](lab[:, :1], vividness=0.0)[0],
                "This network, colour bins, default": lambda lab: models["ours"](lab[:, :1], vividness=vivid["chosen"])[0],
                "Original photo": lambda lab: lab[:, 1:]}
    table = {}
    print("| Method | PSNR (dB) | SSIM | Colour error | Colourfulness | Judge is right |\n|---|---|---|---|---|---|")
    for name, make_ab in versions.items():
        scores = run(make_ab, test, wnids, judge, device)
        table[name] = {k: metrics.bootstrap_interval(v) for k, v in scores.items()}
        cell = lambda k, f, scale=1: (f + " ± " + f) % (scale * table[name][k][0], scale * (table[name][k][2] - table[name][k][1]) / 2)      # noqa: E731
        print("| %s | %s | %s | %s | %s | %s |" % (name, cell("psnr", "%.2f"), cell("ssim", "%.3f"), cell("color_error", "%.2f"), cell("colorfulness", "%.1f"),
                                                 cell("accuracy", "%.1f", 100) + "%"), flush=True)

    hints = {}
    print("\n| Hints | " + " | ".join(str(n) for n in HINT_COUNTS) + " |\n|" + "---|" * (len(HINT_COUNTS) + 1))
    for name in ("ours-l2", "ours"):
        row = []
        for count in HINT_COUNTS:
            generator = torch.Generator().manual_seed(count)
            scores = run(lambda lab: models[name](lab[:, :1], random_hints(lab[:, 1:], torch.full((len(lab),), count), 1, generator), vivid["chosen"])[0], test, wnids, judge, device)
            row.append({"hints": count, **{k: metrics.bootstrap_interval(v, 500) for k, v in scores.items()}})
        hints[name] = row
        for key, label, form in (("psnr", "PSNR (dB)", "%.1f"), ("color_error", "colour error", "%.1f")):
            print("| %s, %s | " % (name, label) + " | ".join(form % r[key][0] for r in row) + " |", flush=True)

    with open(os.path.join(HERE, "results", "evaluation.json"), "w") as f:
        json.dump({"test_images": len(test), "vividness": vivid, "table": table, "hints": hints}, f, indent=1)


if __name__ == "__main__":
    main()
