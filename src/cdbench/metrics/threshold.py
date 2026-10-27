"""Validation-time decision-threshold selection.

Probabilities (sigmoid of the final [B,1,H,W] logits) are histogrammed into
``n_bins`` equal-width bins separately for changed and unchanged pixels.  The
confusion counts at every candidate threshold ``k / n_bins`` follow from a
cumulative sum, so the sweep is exact on the bin grid and costs one pass.

Selection rule (deterministic): maximise changed-class F1; ties are broken by
the threshold closest to 0.5, then by the smaller threshold.
"""
from __future__ import annotations

import numpy as np

from .semantic import metrics_from_counts


class ThresholdSweep:
    def __init__(self, n_bins: int = 1000):
        self.n_bins = n_bins
        self.pos = np.zeros(n_bins, dtype=np.int64)  # changed pixels per prob bin
        self.neg = np.zeros(n_bins, dtype=np.int64)  # unchanged pixels per prob bin

    def update(self, prob: np.ndarray, target: np.ndarray) -> None:
        p = np.clip(np.asarray(prob, dtype=np.float32).ravel(), 0.0, 1.0)
        t = np.asarray(target).astype(bool).ravel()
        idx = np.minimum((p * self.n_bins).astype(np.int64), self.n_bins - 1)
        self.pos += np.bincount(idx[t], minlength=self.n_bins)
        self.neg += np.bincount(idx[~t], minlength=self.n_bins)

    def thresholds(self) -> np.ndarray:
        return np.arange(self.n_bins) / self.n_bins

    def counts_at(self, k: int) -> tuple[int, int, int, int]:
        """Counts for predicting changed when prob >= k/n_bins (bin index >= k)."""
        tp = int(self.pos[k:].sum())
        fp = int(self.neg[k:].sum())
        fn = int(self.pos[:k].sum())
        tn = int(self.neg[:k].sum())
        return tp, fp, fn, tn

    def best(self) -> dict:
        """Return {'threshold', 'f1', ...} maximising F1 on the accumulated data."""
        pos_ge = np.cumsum(self.pos[::-1])[::-1]
        neg_ge = np.cumsum(self.neg[::-1])[::-1]
        total_pos = int(self.pos.sum())
        tp = pos_ge.astype(np.float64)
        fp = neg_ge.astype(np.float64)
        fn = total_pos - tp
        denom = 2 * tp + fp + fn
        f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
        ths = self.thresholds()
        best = f1.max()
        cand = np.flatnonzero(f1 >= best - 1e-12)
        k = int(cand[np.lexsort((ths[cand], np.abs(ths[cand] - 0.5)))[0]])
        out = metrics_from_counts(*self.counts_at(k))
        out["threshold"] = float(ths[k])
        return out
