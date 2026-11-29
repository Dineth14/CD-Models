"""Shared helpers for the qualitative-figure pipeline: mask stores, per-image metrics, boundary extraction.

All six models are scored by ONE implementation (cdbench.metrics.boundary: 1-px inner boundary, Euclidean 2-px tolerance) from saved
binary masks, so F1/BF1 are directly comparable across models.  Test-image rankings are for figure selection only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "scripts/qualitative/qualitative_config.yaml"


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(open(path))


def load_masks(npz: Path) -> tuple[list[str], np.ndarray]:
    d = np.load(npz, allow_pickle=False)
    shape = tuple(int(x) for x in d["shape"])
    m = np.unpackbits(d["packed"], axis=1)[:, : shape[1] * shape[2]].reshape(shape).astype(bool)
    return [str(s) for s in d["stems"]], m


def per_image_metrics(pred: np.ndarray, gt: np.ndarray, tol: float = 2.0) -> dict:
    """Semantic F1 and boundary F1 of one image pair (both 2-D bool).  BF1 is None when the reference has no boundary."""
    from cdbench.metrics.boundary import boundary_f1_single
    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    b = boundary_f1_single(pred, gt, tol)
    bf1 = b["bf1"] if b["n_ref_boundary"] > 0 else None
    return {"tp": tp, "fp": fp, "fn": fn, "f1": f1, "bf1": bf1, "n_ref_boundary": b["n_ref_boundary"], "n_pred_boundary": b["n_pred_boundary"]}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(path, "w"), indent=1, default=str)
