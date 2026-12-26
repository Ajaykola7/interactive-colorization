"""Train the judge: a classifier on the original colour photos.

    python3 train_classifier.py

A good colouring should look right to it. It sees true colours in training, so
wrong or missing colours cost it accuracy. Needed only for evaluate.py.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

from colorize.classifier import Classifier
from colorize.data import load_training, load_training_labels, load_validation, to_rgb
from train import DEFAULT_DATA, HERE, pick_device


@torch.no_grad()
def accuracy(model, images, labels, device) -> float:
    right = sum((model(to_rgb(images[i:i + 250], device)).argmax(1).cpu().numpy() == labels[i:i + 250]).sum() for i in range(0, len(images), 250))
    return float(right) / len(images)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    device, rng = pick_device(), np.random.default_rng(0)
    torch.manual_seed(0)
    images, (labels, names) = load_training(args.data), load_training_labels(args.data)
    tuning, tuning_names, _, _ = load_validation(args.data)
    tuning_labels = np.array([names.index(n) for n in tuning_names])
    model, batch = Classifier(len(names)).to(device), 128
    optimiser = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
    steps = args.epochs * (len(images) // batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=0.1, total_steps=steps, pct_start=0.2)
    started = time.time()
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(images))
        for i in range(len(images) // batch):
            chosen = np.sort(order[i * batch:(i + 1) * batch])
            rgb = to_rgb(images[chosen], device)
            if rng.random() < 0.5:
                rgb = rgb.flip(3)
            dx, dy = rng.integers(0, 17, 2)                    # random crop, after padding by 8
            rgb = F.pad(rgb, (8, 8, 8, 8), mode="reflect")[:, :, dy:dy + 64, dx:dx + 64]
            loss = F.cross_entropy(model(rgb), torch.from_numpy(labels[chosen]).to(device), label_smoothing=0.1)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
        model.eval()
        print("epoch %2d  tuning accuracy %.1f%%  %.0f min" % (epoch + 1, 100 * accuracy(model, tuning, tuning_labels, device), (time.time() - started) / 60), flush=True)
    torch.save({"names": names, "state": {k: v.cpu() for k, v in model.state_dict().items()}}, os.path.join(HERE, "weights", "judge.pt"))


if __name__ == "__main__":
    main()
