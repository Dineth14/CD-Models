"""Boundary F1 (BF1) computed from the final binary semantic mask.

Reference definition (protocol id ``BF1_EUCLID_TOL2_GLOBAL_V1``)
----------------------------------------------------------------
* Boundary of a mask = mask pixels that are not in the binary erosion of the
  mask by the 3x3 cross (4-connected) element, i.e. the one-pixel *inner*
  contour.  Pixels outside the image are treated as foreground during the
  erosion, so an object touching the image edge gets no artificial contour
  along the edge: only foreground/background transitions inside the image are
  boundaries.
* A predicted boundary pixel is *matched* if a reference boundary pixel exists
  within Euclidean distance <= ``tolerance`` (default 2 px), measured with an
  exact Euclidean distance transform.  Likewise for reference boundary pixels.
* boundary precision = matched predicted boundary px / predicted boundary px
  boundary recall    = matched reference boundary px / reference boundary px
  BF1 = 2PR / (P + R)
* Primary aggregation = GLOBAL: matched/total pixel counts are pooled over the
  whole split before the ratios are taken, mirroring the dataset-level
  confusion-matrix convention used for F1/IoU.  An empty prediction on an
  image with reference boundaries therefore adds to the recall denominator
  and cannot inflate BF1.
* Diagnostics: per-image BF1 mean over images with non-empty reference
  boundary (empty prediction scores 0 there), and counts of empty / jointly
  empty masks.  Images whose reference *and* prediction are both empty carry
  no boundary evidence and are excluded from the per-image mean (they are
  counted, never scored as 1.0).

The legacy CD-Models BF1 (3x3-eroded boundary, square max-pool tolerance
window) is kept as ``LegacyBoundaryAccumulator`` under the separate protocol
id ``BF1_LEGACY_MAXPOOL_TOL2_GLOBAL``; its values are NOT comparable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

BF1_PROTOCOL_ID = "BF1_EUCLID_TOL2_GLOBAL_V1"
LEGACY_BF1_PROTOCOL_ID = "BF1_LEGACY_MAXPOOL_TOL2_GLOBAL"

_CROSS = ndi.generate_binary_structure(2, 1)


def extract_boundary(mask: np.ndarray) -> np.ndarray:
    """One-pixel inner boundary of a 2-D binary mask (see module docstring)."""
    m = np.asarray(mask).astype(bool)
    if m.ndim != 2:
        raise ValueError(f"expected 2-D mask, got shape {m.shape}")
    eroded = ndi.binary_erosion(m, structure=_CROSS, border_value=1)
    return m & ~eroded


def match_counts(pred_b: np.ndarray, ref_b: np.ndarray, tolerance: float) -> tuple[int, int, int, int]:
    """Return (matched_pred, n_pred, matched_ref, n_ref) boundary pixel counts."""
    n_pred = int(pred_b.sum())
    n_ref = int(ref_b.sum())
    if n_pred == 0 or n_ref == 0:
        return 0, n_pred, 0, n_ref
    dist_to_ref = ndi.distance_transform_edt(~ref_b)
    dist_to_pred = ndi.distance_transform_edt(~pred_b)
    matched_pred = int(np.count_nonzero(pred_b & (dist_to_ref <= tolerance)))
    matched_ref = int(np.count_nonzero(ref_b & (dist_to_pred <= tolerance)))
    return matched_pred, n_pred, matched_ref, n_ref


def _prf(matched_pred: int, n_pred: int, matched_ref: int, n_ref: int) -> tuple[float, float, float]:
    p = matched_pred / n_pred if n_pred else 0.0
    r = matched_ref / n_ref if n_ref else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


def boundary_f1_single(pred: np.ndarray, ref: np.ndarray, tolerance: float = 2.0) -> dict:
    """BF1 for one image pair (2-D binary masks)."""
    mp, npred, mr, nref = match_counts(extract_boundary(pred), extract_boundary(ref), tolerance)
    p, r, f = _prf(mp, npred, mr, nref)
    return {"boundary_precision": p, "boundary_recall": r, "bf1": f,
            "n_pred_boundary": npred, "n_ref_boundary": nref,
            "matched_pred": mp, "matched_ref": mr}


@dataclass
class BoundaryAccumulator:
    """Global-pooled Euclidean BF1 with empty-mask bookkeeping."""

    tolerance: float = 2.0
    matched_pred: int = 0
    n_pred: int = 0
    matched_ref: int = 0
    n_ref: int = 0
    n_images: int = 0
    n_gt_empty: int = 0
    n_pred_empty: int = 0
    n_both_empty: int = 0
    n_gt_nonempty: int = 0
    _per_image_bf1_nonempty_gt: list = field(default_factory=list)

    def update(self, pred: np.ndarray, target: np.ndarray) -> list[dict]:
        """Add a batch of masks shaped [B,H,W] or [B,1,H,W] (or one [H,W]).

        Returns one per-image record per sample.  "Empty" refers to the mask
        itself having no changed pixel, not to the boundary being empty.
        """
        p = np.asarray(pred).astype(bool)
        t = np.asarray(target).astype(bool)
        if p.shape != t.shape:
            raise ValueError(f"pred shape {p.shape} != target shape {t.shape}")
        if p.ndim == 2:
            p, t = p[None], t[None]
        elif p.ndim == 4:
            if p.shape[1] != 1:
                raise ValueError("expected channel dim of size 1")
            p, t = p[:, 0], t[:, 0]
        elif p.ndim != 3:
            raise ValueError(f"unsupported mask rank {p.ndim}")
        records = []
        for pi, ti in zip(p, t):
            gt_empty = not ti.any()
            pred_empty = not pi.any()
            mp, npred, mr, nref = match_counts(extract_boundary(pi), extract_boundary(ti), self.tolerance)
            self.matched_pred += mp
            self.n_pred += npred
            self.matched_ref += mr
            self.n_ref += nref
            self.n_images += 1
            self.n_gt_empty += gt_empty
            self.n_pred_empty += pred_empty
            self.n_both_empty += gt_empty and pred_empty
            self.n_gt_nonempty += not gt_empty
            pr, rc, f = _prf(mp, npred, mr, nref)
            if not gt_empty:
                self._per_image_bf1_nonempty_gt.append(f)
            records.append({"boundary_precision": pr, "boundary_recall": rc, "bf1": f,
                            "gt_empty": gt_empty, "pred_empty": pred_empty})
        return records

    def compute(self) -> dict:
        p, r, f = _prf(self.matched_pred, self.n_pred, self.matched_ref, self.n_ref)
        nonempty = self._per_image_bf1_nonempty_gt
        return {
            "protocol_id": BF1_PROTOCOL_ID,
            "tolerance_px": self.tolerance,
            "aggregation": "global_pooled_boundary_pixels",
            "bf1": f,
            "boundary_precision": p,
            "boundary_recall": r,
            "bf1_image_mean_nonempty_gt": float(np.mean(nonempty)) if nonempty else None,
            "n_images": self.n_images,
            "n_gt_empty": self.n_gt_empty,
            "n_pred_empty": self.n_pred_empty,
            "n_both_empty": self.n_both_empty,
            "n_gt_nonempty": self.n_gt_nonempty,
            "n_pred_boundary_px": self.n_pred,
            "n_ref_boundary_px": self.n_ref,
        }


@dataclass
class LegacyBoundaryAccumulator:
    """Re-implementation of the legacy CD-Models BF1 (max-pool window).

    Boundary = mask minus its (2*1+1)^2 square-eroded mask; tolerance is a
    square (Chebyshev) dilation window, NOT a Euclidean distance.  Provided only
    so legacy numbers can be reproduced / labelled; never used for ranking new runs.
    """

    tolerance: int = 2
    matched_pred: int = 0
    n_pred: int = 0
    matched_ref: int = 0
    n_ref: int = 0

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        p = np.asarray(pred).astype(bool)
        t = np.asarray(target).astype(bool)
        if p.ndim == 2:
            p, t = p[None], t[None]
        elif p.ndim == 4:
            p, t = p[:, 0], t[:, 0]
        sq = np.ones((3, 3), bool)
        win = np.ones((2 * self.tolerance + 1,) * 2, bool)
        for pi, ti in zip(p, t):
            pb = pi & ~ndi.binary_erosion(pi, structure=sq, border_value=1)
            tb = ti & ~ndi.binary_erosion(ti, structure=sq, border_value=1)
            self.matched_pred += int(np.count_nonzero(pb & ndi.binary_dilation(tb, structure=win)))
            self.matched_ref += int(np.count_nonzero(tb & ndi.binary_dilation(pb, structure=win)))
            self.n_pred += int(pb.sum())
            self.n_ref += int(tb.sum())

    def compute(self) -> dict:
        eps = 1e-8
        p = self.matched_pred / (self.n_pred + eps)
        r = self.matched_ref / (self.n_ref + eps)
        return {"protocol_id": LEGACY_BF1_PROTOCOL_ID, "bf1": 2 * p * r / (p + r + eps),
                "boundary_precision": p, "boundary_recall": r}
