"""Tiny built-in Siamese model, used ONLY by the test-suite and smoke tests (status TEST_ONLY)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from cdbench.losses.standard import bce_dice

from .base import BCDModelAdapter


class TinySiamese(nn.Module):
    def __init__(self, width: int = 8):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3, width, 3, padding=1), nn.ReLU(), nn.Conv2d(width, width, 3, padding=1), nn.ReLU())
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, a, b):
        return self.head(torch.abs(self.enc(a) - self.enc(b)))


class TinySiameseAdapter(BCDModelAdapter):
    def __init__(self, model_cfg: dict | None = None):
        self.width = (model_cfg or {}).get("width", 8)

    def build_model(self, config):
        return TinySiamese((config.get("model") or {}).get("width", self.width) if isinstance(config, dict) else self.width)

    def final_prediction(self, outputs):
        return outputs

    def compute_loss(self, outputs, target, config):
        return bce_dice(outputs, target)

    def get_model_metadata(self):
        return {**super().get_model_metadata(), "name": "tiny_siamese", "source": "built-in (tests only)"}
