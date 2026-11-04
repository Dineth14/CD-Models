"""Boundary-F1 tolerance sensitivity on FROZEN binary masks.

Only the matching radius changes between rows.  Boundary extraction (one-pixel inner boundary, 4-connected structuring element),
the exact Euclidean distance transform, the ``<= tau`` match rule and the global pooling over boundary pixels are the repository's own
``BF1_EUCLID_TOL2_GLOBAL_V1`` code (``cdbench.metrics.boundary``); ``ToleranceSweep`` computes the two distance transforms of an image once
and reads every tolerance from them, so it is numerically identical to running ``BoundaryAccumulator(tolerance=tau)`` once per tau.
Semantic counts (TP/FP/FN/TN, F1, IoU) are accumulated once from the same masks and are therefore constant across tau by construction.

NOTE: this is the cdbench BF1 definition.  It is NOT interchangeable with another project's BF1 (e.g. a legacy max-pool or square-window
definition); compare numbers only with values produced by this same evaluator.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from .boundary import BF1_PROTOCOL_ID, extract_boundary

DEFAULT_TAUS = (2, 3, 4, 5)


@dataclass
class ToleranceSweep:
    taus: tuple = DEFAULT_TAUS
    reference_tau: float = 2
    n_images: int = 0
    n_pred_b: int = 0
    n_ref_b: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    matched_pred: dict = field(default_factory=dict)
    matched_ref: dict = field(default_factory=dict)

    def __post_init__(self):
        self.taus = tuple(sorted(float(t) for t in self.taus))
        if self.reference_tau not in self.taus:
            raise ValueError("reference_tau must be one of taus")
        self.matched_pred = {t: 0 for t in self.taus}
        self.matched_ref = {t: 0 for t in self.taus}

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        """Add masks shaped [H,W], [B,H,W] or [B,1,H,W] (already thresholded; never re-thresholded per tau)."""
        p = np.asarray(pred).astype(bool)
        t = np.asarray(target).astype(bool)
        if p.shape != t.shape:
            raise ValueError(f"pred shape {p.shape} != target shape {t.shape}")
        if p.ndim == 2:
            p, t = p[None], t[None]
        elif p.ndim == 4:
            p, t = p[:, 0], t[:, 0]
        for pi, ti in zip(p, t):
            self.n_images += 1
            self.tp += int(np.count_nonzero(pi & ti)); self.fp += int(np.count_nonzero(pi & ~ti))
            self.fn += int(np.count_nonzero(~pi & ti)); self.tn += int(np.count_nonzero(~pi & ~ti))
            pb, rb = extract_boundary(pi), extract_boundary(ti)
            npb, nrb = int(pb.sum()), int(rb.sum())
            self.n_pred_b += npb; self.n_ref_b += nrb
            if npb == 0 or nrb == 0:
                continue                                  # same convention as match_counts: nothing can match
            d_to_ref = ndi.distance_transform_edt(~rb)
            d_to_pred = ndi.distance_transform_edt(~pb)
            for tau in self.taus:
                self.matched_pred[tau] += int(np.count_nonzero(pb & (d_to_ref <= tau)))
                self.matched_ref[tau] += int(np.count_nonzero(rb & (d_to_pred <= tau)))

    def compute(self) -> dict:
        rows = []
        for tau in self.taus:
            p = self.matched_pred[tau] / self.n_pred_b if self.n_pred_b else 0.0
            r = self.matched_ref[tau] / self.n_ref_b if self.n_ref_b else 0.0
            rows.append({"tau_px": tau, "boundary_precision": p, "boundary_recall": r, "bf1": (2 * p * r / (p + r)) if (p + r) else 0.0,
                         "matched_pred_boundary_px": self.matched_pred[tau], "matched_ref_boundary_px": self.matched_ref[tau],
                         "pct_pred_boundary_matched": 100 * p, "pct_ref_boundary_matched": 100 * r})
        ref = next(x for x in rows if x["tau_px"] == self.reference_tau)
        for x in rows:
            x["delta_bf1_pp_vs_ref"] = 100 * (x["bf1"] - ref["bf1"])
            x["delta_bf1_abs_vs_ref"] = x["bf1"] - ref["bf1"]
        # a larger radius can only add matches: any decrease means a bug, reported instead of smoothed away
        mono = all(b["matched_pred_boundary_px"] >= a["matched_pred_boundary_px"] and b["matched_ref_boundary_px"] >= a["matched_ref_boundary_px"]
                   for a, b in zip(rows, rows[1:]))
        sp = self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0
        sr = self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0
        return {"protocol_id": BF1_PROTOCOL_ID, "aggregation": "global_pooled_boundary_pixels", "reference_tau_px": self.reference_tau,
                "n_images": self.n_images, "n_pred_boundary_px": self.n_pred_b, "n_ref_boundary_px": self.n_ref_b,
                "monotone_nondecreasing_in_tau": mono, "rows": rows,
                "semantic": {"tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn, "precision": sp, "recall": sr,
                             "f1": (2 * sp * sr / (sp + sr)) if (sp + sr) else 0.0,
                             "iou": self.tp / (self.tp + self.fp + self.fn) if (self.tp + self.fp + self.fn) else 0.0,
                             "oa": (self.tp + self.tn) / max(1, self.tp + self.fp + self.fn + self.tn)}}
