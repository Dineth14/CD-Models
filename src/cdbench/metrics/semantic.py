"""Semantic (pixel-level) binary change detection metrics.

Positive class = changed pixels.  All primary metrics are computed from
dataset-level accumulated confusion counts; per-batch / per-image values are
never averaged to produce the headline numbers.

Zero-denominator convention (documented, explicit, recorded in ``undefined``):
    any ratio whose denominator is 0 is reported as 0.0.
For dataset-level counts this only happens when the dataset has no changed
pixels at all (recall/IoU/F1) or the model predicts no change anywhere
(precision), which are degenerate cases worth flagging rather than hiding.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

METRIC_PROTOCOL_ID = "SEM_GLOBAL_CHANGED_CLASS_V1"


def _ratio(num: float, den: float) -> tuple[float, bool]:
    """Return (value, undefined).  ``undefined`` is True if den == 0."""
    if den == 0:
        return 0.0, True
    return float(num) / float(den), False


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> dict:
    """Compute semantic metrics from confusion counts (changed class = positive)."""
    tp, fp, fn, tn = int(tp), int(fp), int(fn), int(tn)
    undefined: list[str] = []
    precision, u = _ratio(tp, tp + fp)
    if u:
        undefined.append("precision")
    recall, u = _ratio(tp, tp + fn)
    if u:
        undefined.append("recall")
    f1, u = _ratio(2 * tp, 2 * tp + fp + fn)
    if u:
        undefined.append("f1")
    iou, u = _ratio(tp, tp + fp + fn)
    if u:
        undefined.append("iou")
    oa, u = _ratio(tp + tn, tp + tn + fp + fn)
    if u:
        undefined.append("oa")
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "oa": oa,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "undefined": undefined,
    }


@dataclass
class ConfusionAccumulator:
    """Dataset-level confusion matrix accumulator for binary masks."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def update(self, pred: np.ndarray, target: np.ndarray) -> tuple[int, int, int, int]:
        """Add a batch of binary masks (any shape, values 0/1 or bool)."""
        p = np.asarray(pred).astype(bool)
        t = np.asarray(target).astype(bool)
        if p.shape != t.shape:
            raise ValueError(f"pred shape {p.shape} != target shape {t.shape}")
        tp = int(np.count_nonzero(p & t))
        fp = int(np.count_nonzero(p & ~t))
        fn = int(np.count_nonzero(~p & t))
        tn = int(p.size - tp - fp - fn)
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.tn += tn
        return tp, fp, fn, tn

    def compute(self) -> dict:
        return metrics_from_counts(self.tp, self.fp, self.fn, self.tn)

    def as_dict(self) -> dict:
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn}
