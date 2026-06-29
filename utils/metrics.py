from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch


def _as_binary(preds: torch.Tensor, threshold: float) -> torch.Tensor:
    if preds.ndim == 4 and preds.shape[1] == 2:
        return torch.argmax(preds, dim=1, keepdim=True).float()
    if preds.ndim == 3:
        preds = preds.unsqueeze(1)
    if preds.dtype.is_floating_point:
        if float(preds.min()) < 0.0 or float(preds.max()) > 1.0:
            preds = torch.sigmoid(preds)
        return (preds >= threshold).float()
    return (preds > 0).float()


def _target(mask: torch.Tensor) -> torch.Tensor:
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    return (mask > 0).float()


@dataclass
class BinaryMetrics:
    threshold: float = 0.5
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        pred = _as_binary(preds.detach().cpu(), self.threshold).bool()
        tgt = _target(targets.detach().cpu()).bool()
        self.tp += int((pred & tgt).sum().item())
        self.fp += int((pred & ~tgt).sum().item())
        self.fn += int((~pred & tgt).sum().item())
        self.tn += int((~pred & ~tgt).sum().item())

    def compute(self) -> Dict[str, float]:
        eps = 1e-8
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        iou = self.tp / (self.tp + self.fp + self.fn + eps)
        oa = (self.tp + self.tn) / (self.tp + self.fp + self.fn + self.tn + eps)
        total = self.tp + self.fp + self.fn + self.tn
        pe = (
            ((self.tp + self.fp) * (self.tp + self.fn))
            + ((self.fn + self.tn) * (self.fp + self.tn))
        ) / ((total * total) + eps)
        kappa = (oa - pe) / (1.0 - pe + eps)
        precision_0 = self.tn / (self.tn + self.fn + eps)
        recall_0 = self.tn / (self.tn + self.fp + eps)
        f1_0 = 2 * precision_0 * recall_0 / (precision_0 + recall_0 + eps)
        iou_0 = self.tn / (self.tn + self.fp + self.fn + eps)
        return {
            "threshold": self.threshold,
            "f1": f1,
            "iou": iou,
            "precision": precision,
            "recall": recall,
            "oa": oa,
            "kappa": kappa,
            "f1_0": f1_0,
            "iou_0": iou_0,
            "tp": float(self.tp),
            "fp": float(self.fp),
            "fn": float(self.fn),
            "tn": float(self.tn),
        }


def compute_binary_metrics(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    metrics = BinaryMetrics(threshold=threshold)
    metrics.update(preds, targets)
    return metrics.compute()


def compute_binary_cd_metrics(pred, target, threshold: float = 0.5, logits: bool = False) -> Dict[str, float]:
    if isinstance(pred, np.ndarray):
        pred_t = torch.from_numpy(pred)
    else:
        pred_t = pred.detach().cpu() if hasattr(pred, "detach") else torch.as_tensor(pred)
    if isinstance(target, np.ndarray):
        target_t = torch.from_numpy(target)
    else:
        target_t = target.detach().cpu() if hasattr(target, "detach") else torch.as_tensor(target)
    if logits and pred_t.dtype.is_floating_point:
        pred_t = torch.sigmoid(pred_t)
    return compute_binary_metrics(pred_t, target_t, threshold=threshold)

