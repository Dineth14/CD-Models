"""Universal model adapter protocol.

An adapter wraps one upstream architecture and normalises everything the shared
engine needs.  The engine never touches upstream internals.

Normalised structure
--------------------
``forward`` returns the model's *raw* output (tensor / tuple / dict ...).  The
raw output is passed untouched to ``compute_loss`` so that model-specific
objectives (deep supervision, boundary heads, metric-learning terms) are
preserved, and to ``get_prediction_logits`` which returns the final binary
change logits shaped ``[B, 1, H, W]`` used for every metric.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def to_binary_logits(x: torch.Tensor, kind: str = "logits") -> torch.Tensor:
    """Convert a model's final prediction tensor to [B,1,H,W] changed-class logits.

    kind:
      "logits"   one-channel logits (or [B,H,W]) -> unchanged
      "probs"    one-channel probabilities in [0,1] -> logit(p)
      "logits2"  two-channel class logits  -> z_changed - z_unchanged  (== softmax prob)
      "logprobs2" two-channel log-probabilities -> same difference
      "distance" one-channel metric-learning distance map; legacy decision rule is d > 1, so logit = d - 1
    """
    if x.ndim == 3:
        x = x.unsqueeze(1)
    if x.ndim != 4:
        raise ValueError(f"expected 3-D/4-D prediction tensor, got shape {tuple(x.shape)}")
    if kind in ("logits2", "logprobs2"):
        if x.shape[1] != 2:
            raise ValueError(f"kind={kind} requires 2 channels, got {x.shape[1]}")
        return (x[:, 1:2] - x[:, 0:1]).float()
    if x.shape[1] != 1:
        raise ValueError(f"kind={kind} requires 1 channel, got {x.shape[1]}")
    x = x.float()
    if kind == "probs":
        p = x.clamp(1e-6, 1 - 1e-6)
        return torch.log(p) - torch.log1p(-p)
    if kind == "logits":
        return x
    if kind == "distance":
        return x - 1.0
    raise ValueError(f"unknown output kind '{kind}'")


class BCDModelAdapter(ABC):
    """Base class all adapters implement."""

    #: how the final prediction tensor is encoded (see ``to_binary_logits``)
    output_kind: str = "logits"
    #: set when the original protocol uses a fixed decision threshold
    native_threshold: float | None = None
    #: True -> the engine passes ``edge=`` (train/val edge target built from the sample's own mask) to compute_loss
    needs_edge_target: bool = False

    def get_edge_logits(self, outputs: Any) -> "torch.Tensor | None":
        """Auxiliary edge-head logits [B,1,H,W] if the model has one (logged separately; never used as the
        official change prediction), else None."""
        return None

    @abstractmethod
    def build_model(self, config: dict) -> nn.Module: ...

    def forward(self, model: nn.Module, image_t1: torch.Tensor, image_t2: torch.Tensor) -> Any:
        return model(image_t1, image_t2)

    @abstractmethod
    def final_prediction(self, outputs: Any) -> torch.Tensor:
        """Select the final prediction tensor from the raw output (before kind conversion)."""

    def get_prediction_logits(self, outputs: Any) -> torch.Tensor:
        return to_binary_logits(self.final_prediction(outputs), self.output_kind)

    @abstractmethod
    def compute_loss(self, outputs: Any, target: torch.Tensor, config: dict) -> dict[str, torch.Tensor]:
        """Return {'total': tensor, <name>: tensor, ...}.  ``target`` is [B,1,H,W] float in {0,1}."""

    def get_optimizer_groups(self, model: nn.Module, config: dict) -> list[dict] | None:
        """Param groups, or None to let the engine use ``model.parameters()``."""
        return None

    def load_pretrained(self, model: nn.Module, path: str) -> None:
        state = torch.load(path, map_location="cpu")
        state = state.get("model", state) if isinstance(state, dict) else state
        model.load_state_dict(state, strict=False)

    def get_model_metadata(self) -> dict:
        return {"adapter": type(self).__name__, "output_kind": self.output_kind}


def match_size(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if logits.shape[-2:] != target.shape[-2:]:
        return F.interpolate(logits, size=target.shape[-2:], mode="bilinear", align_corners=False)
    return logits
