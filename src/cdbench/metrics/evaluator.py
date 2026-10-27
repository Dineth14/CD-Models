"""One authoritative evaluator used for validation and test of every model."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .boundary import BoundaryAccumulator, LegacyBoundaryAccumulator
from .semantic import ConfusionAccumulator, metrics_from_counts
from .threshold import ThresholdSweep


class MetricAccumulator:
    """Accumulates semantic + boundary metrics at a fixed threshold.

    ``update`` takes the model's changed-class probabilities [B,1,H,W] (float)
    and the binary target [B,1,H,W].
    """

    def __init__(self, threshold: float = 0.5, boundary_tolerance: float = 2.0,
                 legacy_bf1: bool = False, keep_per_image: bool = False):
        self.threshold = threshold
        self.confusion = ConfusionAccumulator()
        self.boundary = BoundaryAccumulator(tolerance=boundary_tolerance)
        self.legacy = LegacyBoundaryAccumulator(tolerance=int(boundary_tolerance)) if legacy_bf1 else None
        self.keep_per_image = keep_per_image
        self.per_image: list[dict] = []

    def update(self, prob: np.ndarray, target: np.ndarray, sample_ids=None) -> None:
        pred = np.asarray(prob) >= self.threshold
        tgt = np.asarray(target).astype(bool)
        brecs = self.boundary.update(pred, tgt)
        self.confusion.update(pred, tgt)
        if self.legacy is not None:
            self.legacy.update(pred, tgt)
        if self.keep_per_image:
            for i in range(pred.shape[0]):
                c = metrics_from_counts(
                    np.count_nonzero(pred[i] & tgt[i]), np.count_nonzero(pred[i] & ~tgt[i]),
                    np.count_nonzero(~pred[i] & tgt[i]), np.count_nonzero(~pred[i] & ~tgt[i]))
                rec = {"sample_id": sample_ids[i] if sample_ids is not None else len(self.per_image),
                       **{k: c[k] for k in ("tp", "fp", "fn", "tn", "precision", "recall", "f1", "iou")},
                       **brecs[i]}
                self.per_image.append(rec)

    def compute(self) -> dict:
        out = self.confusion.compute()
        b = self.boundary.compute()
        out["threshold"] = self.threshold
        out["bf1"] = b["bf1"]
        out["boundary"] = b
        if self.legacy is not None:
            out["legacy_bf1"] = self.legacy.compute()
        return out

    def write_per_image_csv(self, path: Path) -> None:
        if not self.per_image:
            return
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(self.per_image[0]))
            w.writeheader()
            w.writerows(self.per_image)


class ValidationAccumulator:
    """Validation pass: histogram sweep picks the threshold, then BF1 at that threshold.

    Probabilities are kept in float16 CPU memory (memory ~ 128 KiB / 256x256 image)
    so Boundary F1 can be computed once the threshold is known, without a second
    forward pass.  Pass ``fixed_threshold`` to skip the sweep (native protocols).
    """

    def __init__(self, fixed_threshold: float | None = None, n_bins: int = 1000,
                 boundary_tolerance: float = 2.0, compute_boundary: bool = True):
        self.fixed = fixed_threshold
        self.sweep = ThresholdSweep(n_bins)
        self.boundary_tolerance = boundary_tolerance
        self.compute_boundary = compute_boundary
        self._probs: list[np.ndarray] = []
        self._targets: list[np.ndarray] = []

    def update(self, prob: np.ndarray, target: np.ndarray) -> None:
        prob = np.asarray(prob, dtype=np.float32)
        tgt = np.asarray(target).astype(bool)
        self.sweep.update(prob, tgt)
        if self.compute_boundary:
            self._probs.append(prob.astype(np.float16))
            self._targets.append(tgt)

    def compute(self) -> dict:
        if self.fixed is not None:
            k = int(round(self.fixed * self.sweep.n_bins))
            out = metrics_from_counts(*self.sweep.counts_at(k))
            out["threshold"] = float(self.fixed)
            out["threshold_source"] = "fixed"
        else:
            out = self.sweep.best()
            out["threshold_source"] = "validation_sweep"
        if self.compute_boundary and self._probs:
            acc = MetricAccumulator(threshold=out["threshold"], boundary_tolerance=self.boundary_tolerance)
            for p, t in zip(self._probs, self._targets):
                acc.update(p.astype(np.float32), t)
            b = acc.boundary.compute()
            out["bf1"] = b["bf1"]
            out["boundary"] = b
        else:
            out["bf1"] = None
        return out
