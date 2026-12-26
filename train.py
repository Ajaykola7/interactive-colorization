"""Train a colorizer on Tiny ImageNet.

    python3 train.py --model ours        the hint-aware model with colour bins
    python3 train.py --model ours-l2     the same network, predicting (a, b) directly
    python3 train.py --model unet        baseline: plain U-Net with mean squared error
    python3 train.py --model cnn         baseline: the same without skip connections

The four runs share the data, the number of epochs, the optimiser and the
schedule, so differences come from the method.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch

from colorize import checkpoint, metrics
from colorize.bins import ColorBins, rebalancing_weights
from colorize.color import lab_to_rgb
from colorize.data import load_training, load_validation, to_lab, to_rgb
from colorize.hints import AB_SCALE, random_hints, training_counts
from colorize.model import Colorizer, PlainNet, count_parameters

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "..", "datasets", "tiny-imagenet", "tiny-imagenet-200")


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def build(kind: str, bins: ColorBins):
    if kind == "ours":
        return Colorizer(len(bins))
    if kind == "ours-l2":
        return Colorizer(2)
    return PlainNet(skips=kind == "unet")


def bin_frequency(images: np.ndarray, bins: ColorBins, device: str, sample: int = 20000) -> torch.Tensor:
    total = torch.zeros(len(bins), device=device)
    for chunk in np.array_split(images[:: max(1, len(images) // sample)], 100):
        index, weight = bins.encode(to_lab(chunk, device)[:, 1:])
        total.index_add_(0, index.reshape(-1), weight.reshape(-1))
    return total


def bin_loss(logits, ab, bins: ColorBins, weights):
    """Cross-entropy against the softly binned true colour, weighted by how rare that colour is."""
    index, weight = bins.encode(ab)
    log_p = torch.log_softmax(logits, dim=1)
    rarity = weights[index[:, 0]]                       # of the nearest bin
    return -((log_p.gather(1, index) * weight).sum(dim=1) * rarity).mean()


def evaluate(predictor: checkpoint.Predictor, images: np.ndarray, batch: int = 250) -> dict:
    total = {"psnr": 0.0, "colorfulness": 0.0}
    for start in range(0, len(images), batch):
        rgb = to_rgb(images[start:start + batch], predictor.device)
        lab = to_lab(images[start:start + batch], predictor.device)
        ab, _ = predictor(lab[:, :1])
        out = lab_to_rgb(torch.cat([lab[:, :1], ab], dim=1))
        total["psnr"] += metrics.psnr(out, rgb).sum().item()
        total["colorfulness"] += metrics.colorfulness(out).sum().item()
    return {k: v / len(images) for k, v in total.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=("ours", "ours-l2", "unet", "cnn"), default="ours")
    parser.add_argument("--data", default=DEFAULT_DATA, help="the unpacked tiny-imagenet-200 folder")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--limit", type=int, help="use only this many training images (for a quick check)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = pick_device()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    hint_rng = torch.Generator().manual_seed(args.seed)
    images = load_training(args.data)
    tuning, _, _, _ = load_validation(args.data)
    if args.limit:
        images = images[rng.permutation(len(images))[:args.limit]]

    bins = ColorBins(device=device)
    model = build(args.model, bins).to(device)
    average = copy.deepcopy(model).eval()                # running average of the weights; this is what gets saved
    decay = 0.999
    use_bins, use_hints = args.model == "ours", args.model.startswith("ours")
    weights = rebalancing_weights(bin_frequency(images, bins, device)) if use_bins else None
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(images) // args.batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    print("%s: %.2fM parameters, %d images, %d steps on %s" % (
        args.model, count_parameters(model) / 1e6, len(images), steps, device), flush=True)

    os.makedirs(os.path.join(HERE, "weights"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    history, started = [], time.time()
    for epoch in range(args.epochs):
        model.train()
        order, running = rng.permutation(len(images)), 0.0
        for i in range(len(images) // args.batch_size):
            chosen = np.sort(order[i * args.batch_size:(i + 1) * args.batch_size])
            batch = images[chosen]
            if rng.random() < 0.5:
                batch = batch[:, :, ::-1]
            lab = to_lab(batch, device)
            lightness, ab = lab[:, :1], lab[:, 1:]
            hints = random_hints(ab, training_counts(len(batch), hint_rng), 4, hint_rng) if use_hints else None
            out = model(lightness, hints)
            if use_bins:
                loss = bin_loss(out, ab, bins, weights)
            elif use_hints:
                loss = ((out - ab / AB_SCALE) ** 2).mean()
            else:
                loss = (((out - ab) / AB_SCALE) ** 2).mean()
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            with torch.no_grad():
                step = epoch * (len(images) // args.batch_size) + i
                d = min(decay, (1.0 + step) / (10.0 + step))
                for kept, new in zip(average.parameters(), model.parameters()):
                    kept.lerp_(new, 1.0 - d)
                for kept, new in zip(average.buffers(), model.buffers()):
                    kept.copy_(new)
            if i % 50 == 0:
                value = loss.item()
                if not math.isfinite(value):
                    raise RuntimeError("the loss is no longer finite at step %d" % step)
                running = value if running == 0.0 else 0.9 * running + 0.1 * value
        predictor = checkpoint.Predictor(average, bins if use_bins else None, device=device)
        scores = evaluate(predictor, tuning)
        history.append({"epoch": epoch + 1, "loss": running, "minutes": (time.time() - started) / 60.0, **scores})
        print("epoch %2d  loss %.5f  tuning PSNR %.2f dB  colourfulness %.1f  %.0f min" % (
            epoch + 1, running, scores["psnr"], scores["colorfulness"], history[-1]["minutes"]), flush=True)
        if not args.limit:
            checkpoint.save(os.path.join(HERE, "weights", args.model + ".pt"), "plain" if not use_hints else "colorizer",
                            average, bins if use_bins else None, weights)
            with open(os.path.join(HERE, "results", "history_%s.json" % args.model), "w") as f:
                json.dump(history, f, indent=1)


if __name__ == "__main__":
    main()
