"""Standardised-protocol losses (used only when the protocol says so)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def dice_loss_from_logits(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    denom = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1 - (2 * inter + eps) / (denom + eps)).mean()


def bce_dice(logits: torch.Tensor, target: torch.Tensor, bce_weight: float = 1.0,
             dice_weight: float = 1.0) -> dict[str, torch.Tensor]:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    dice = dice_loss_from_logits(logits, target)
    return {"total": bce_weight * bce + dice_weight * dice, "bce": bce.detach(), "dice": dice.detach()}
