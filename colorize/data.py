"""Tiny ImageNet as one array of images, held in memory."""
from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image

from .color import rgb_to_lab

TUNING_IMAGES = 2000        # of the 10,000 official validation images; the other 8,000 are the test set


def _load(paths: List[str], cache: str) -> np.ndarray:
    if os.path.exists(cache):
        images = np.load(cache)
        if len(images) == len(paths):
            return images
    images = np.empty((len(paths), 64, 64, 3), dtype=np.uint8)
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            images[i] = np.asarray(image.convert("RGB"))
    np.save(cache, images)
    return images


def _is_gray(images: np.ndarray) -> np.ndarray:
    """Black-and-white photos teach a colorizer that grey is always a safe answer."""
    def check(part):
        channels = part.astype(np.int16)
        return np.abs(channels - channels.mean(axis=3, keepdims=True)).max(axis=(1, 2, 3)) < 3.0

    # In pieces: all of Tiny ImageNet at once would need several gigabytes.
    return np.concatenate([check(images[i:i + 2000]) for i in range(0, len(images), 2000)])


def _training_files(root: str) -> List[Tuple[str, str]]:
    """(class id, path) of every training image, in a fixed order."""
    files = []
    for wnid in sorted(os.listdir(os.path.join(root, "train"))):
        folder = os.path.join(root, "train", wnid, "images")
        if os.path.isdir(folder):
            files += [(wnid, os.path.join(folder, name)) for name in sorted(os.listdir(folder)) if name.endswith(".JPEG")]
    return files


def load_training(root: str) -> np.ndarray:
    images = _load([path for _, path in _training_files(root)], os.path.join(root, "train_64.npy"))
    return images[~_is_gray(images)]


def load_training_labels(root: str) -> Tuple[np.ndarray, List[str]]:
    """Returns (a number for each image of load_training, the class id each number stands for)."""
    files = _training_files(root)
    names = sorted({wnid for wnid, _ in files})
    labels = np.array([names.index(wnid) for wnid, _ in files])
    images = _load([path for _, path in files], os.path.join(root, "train_64.npy"))
    return labels[~_is_gray(images)], names


def load_validation(root: str) -> Tuple[np.ndarray, List[str], np.ndarray, List[str]]:
    """Returns (tuning images, their class ids, test images, their class ids).

    The decoding temperature is chosen on the tuning images, and every number
    in the README comes from the test images, so nothing is tuned on the data
    it is scored on. The split is a fixed shuffle.
    """
    with open(os.path.join(root, "val", "val_annotations.txt")) as f:
        rows = [line.split("\t")[:2] for line in f if line.strip()]
    images = _load([os.path.join(root, "val", "images", name) for name, _ in rows], os.path.join(root, "val_64.npy"))
    labels = [wnid for _, wnid in rows]
    order = np.random.RandomState(0).permutation(len(rows))
    order = order[~_is_gray(images)[order]]
    tune, test = order[:TUNING_IMAGES], order[TUNING_IMAGES:]
    return images[tune], [labels[i] for i in tune], images[test], [labels[i] for i in test]


def to_rgb(images: np.ndarray, device="cpu") -> torch.Tensor:
    """uint8 (N, H, W, 3) -> float (N, 3, H, W) in [0, 1]"""
    return torch.from_numpy(np.ascontiguousarray(images)).to(device).permute(0, 3, 1, 2).float() / 255.0


def to_lab(images: np.ndarray, device="cpu") -> torch.Tensor:
    return rgb_to_lab(to_rgb(images, device))
