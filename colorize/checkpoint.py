"""Saving and loading trained models."""
from __future__ import annotations

from typing import Tuple

import torch

from .bins import ColorBins
from .hints import AB_SCALE
from .model import Colorizer, PlainNet

VIVIDNESS = 0.75        # chosen on the tuning images: the output is then about as colourful as real photos


def save(path: str, kind: str, model: torch.nn.Module, bins: ColorBins = None, rarity: torch.Tensor = None) -> None:
    """Weights are stored in half precision, which halves the file.

    The running statistics of the normalisation layers stay in full precision:
    a variance can exceed 65504, the largest half-precision number, and would
    silently be saved as infinity. Such a model still runs, and gives every
    pixel of every image the same colour.
    """
    learned = {name for name, _ in model.named_parameters()}
    state = {k: (v.detach().half() if k in learned else v.detach()).cpu().clone() for k, v in model.state_dict().items()}
    broken = [k for k, v in state.items() if not torch.isfinite(v).all()]
    if broken:
        raise ValueError("these weights are not finite once saved: %s" % ", ".join(broken))
    torch.save({"kind": kind, "config": model.config, "state": state,
                "centers": None if bins is None else bins.centers.cpu().clone(),
                "rarity": None if rarity is None else rarity.detach().float().cpu().clone()}, path)


class Predictor:
    """A trained model plus everything needed to turn lightness into colour.

    Training counts rare, vivid colours more than common ones (`rarity`), so the
    raw output leans towards them: skies turn yellow and leaves red. How much is
    known exactly, so it can be taken back. `vividness` says how much to keep:
    1 all of it, 0 none, which gives the model's honest and rather grey opinion.
    """

    def __init__(self, model: torch.nn.Module, bins: ColorBins = None, rarity: torch.Tensor = None, vividness: float = VIVIDNESS, device="cpu"):
        self.model, self.bins, self.vividness, self.device = model.to(device).eval(), bins, vividness, device
        self.log_rarity = None if rarity is None else torch.log(rarity.to(device)).view(1, -1, 1, 1)

    @classmethod
    def load(cls, path: str, device="cpu", vividness: float = VIVIDNESS) -> "Predictor":
        data = torch.load(path, map_location="cpu", weights_only=True)      # never runs code from the file
        model = PlainNet(**data["config"]) if data["kind"] == "plain" else Colorizer(**data["config"])
        model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in data["state"].items()})
        bins = None if data["centers"] is None else ColorBins(data["centers"], device)
        return cls(model, bins, data.get("rarity"), vividness, device)

    def tempered(self, logits: torch.Tensor, vividness: float) -> torch.Tensor:
        """Take back part of the lean towards rare colours."""
        return logits if self.log_rarity is None else logits - (1.0 - vividness) * self.log_rarity

    @torch.no_grad()
    def __call__(self, lightness: torch.Tensor, hints: torch.Tensor = None, vividness: float = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (ab, raw bin scores or None) for lightness (B, 1, H, W)."""
        out = self.model(lightness.to(self.device), None if hints is None else hints.to(self.device))
        if self.bins is None:
            return (out if isinstance(self.model, PlainNet) else AB_SCALE * out), None
        vividness = self.vividness if vividness is None else vividness
        return self.bins.decode(self.tempered(out, vividness)), out
