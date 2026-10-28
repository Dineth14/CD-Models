"""Optional boundary diagnostics.  NOT part of the primary protocol (F1/IoU/OA/BF1); precise definitions:

boundary_iou(pred, ref, d)     Boundary IoU (Cheng et al., CVPR 2021 style).  For a mask M, the d-pixel boundary band is
                               M minus erosion(M, d) where erosion uses the 3x3 CROSS element applied d times
                               (image border treated as foreground, as in BF1).  BIoU = |Bp ∩ Bg| / |Bp ∪ Bg| using the
                               bands of the prediction and the reference.  Both bands empty -> NaN ("undefined").
hausdorff95(pred, ref)         95th percentile of the symmetric set of Euclidean distances (px) between BF1 boundary pixels:
                               {d(p, Bg) for p in Bp} ∪ {d(g, Bp) for g in Bg}.  Either boundary empty -> NaN.
contour_fragmentation(pred)    number of 8-connected components of the predicted mask / number of 8-connected components of
                               the reference mask (per image; reference with 0 components -> NaN).  1.0 = same object count;
                               >1 means fragmentation, <1 merging.
boundary_by_object_size        BF1 contribution stratified by reference-object area: each reference 8-connected component is
                               assigned to a size bin by pixel area (small < 64 px, medium 64-1024, large > 1024 at 256x256); a
                               reference boundary pixel belongs to its component.  Reports, per bin, the fraction of that bin's
                               reference boundary pixels matched by a predicted boundary pixel within `tolerance` (a per-bin
                               boundary RECALL) and the object count.  Predicted pixels have no object identity, so no per-bin
                               precision is defined.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .boundary import extract_boundary

CROSS = ndi.generate_binary_structure(2, 1)
EIGHT = ndi.generate_binary_structure(2, 2)
SIZE_BINS = (("small", 0, 64), ("medium", 64, 1025), ("large", 1025, 10**9))


def _band(mask: np.ndarray, d: int) -> np.ndarray:
    m = mask.astype(bool)
    er = ndi.binary_erosion(m, structure=CROSS, iterations=d, border_value=1)
    return m & ~er


def boundary_iou(pred: np.ndarray, ref: np.ndarray, d: int = 2) -> float:
    bp, bg = _band(pred, d), _band(ref, d)
    union = (bp | bg).sum()
    return float("nan") if union == 0 else float((bp & bg).sum() / union)


def hausdorff95(pred: np.ndarray, ref: np.ndarray) -> float:
    bp, bg = extract_boundary(pred).astype(bool), extract_boundary(ref).astype(bool)
    if not bp.any() or not bg.any():
        return float("nan")
    d_to_g = ndi.distance_transform_edt(~bg)
    d_to_p = ndi.distance_transform_edt(~bp)
    return float(np.percentile(np.concatenate([d_to_g[bp], d_to_p[bg]]), 95))


def contour_fragmentation(pred: np.ndarray, ref: np.ndarray) -> float:
    n_ref = ndi.label(ref.astype(bool), structure=EIGHT)[1]
    return float("nan") if n_ref == 0 else float(ndi.label(pred.astype(bool), structure=EIGHT)[1] / n_ref)


def boundary_by_object_size(pred: np.ndarray, ref: np.ndarray, tolerance: float = 2.0) -> dict:
    """-> {bin: {"objects": n, "ref_boundary_px": n, "matched_px": n}} (sum over images to pool, then divide)."""
    lab, n = ndi.label(ref.astype(bool), structure=EIGHT)
    bp = extract_boundary(pred).astype(bool)
    near_pred = ndi.distance_transform_edt(~bp) <= tolerance if bp.any() else np.zeros_like(bp)
    out = {b: {"objects": 0, "ref_boundary_px": 0, "matched_px": 0} for b, _, _ in SIZE_BINS}
    for i in range(1, n + 1):
        comp = lab == i
        area = int(comp.sum())
        name = next(b for b, lo, hi in SIZE_BINS if lo <= area < hi)
        cb = extract_boundary(comp).astype(bool)
        out[name]["objects"] += 1
        out[name]["ref_boundary_px"] += int(cb.sum())
        out[name]["matched_px"] += int((cb & near_pred).sum())
    return out


def pool_size_stats(per_image: list[dict]) -> dict:
    tot = {b: {"objects": 0, "ref_boundary_px": 0, "matched_px": 0} for b, _, _ in SIZE_BINS}
    for d in per_image:
        for b in tot:
            for k in tot[b]:
                tot[b][k] += d[b][k]
    for b, v in tot.items():
        v["boundary_recall"] = (v["matched_px"] / v["ref_boundary_px"]) if v["ref_boundary_px"] else float("nan")
    return tot
