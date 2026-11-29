#!/usr/bin/env python3
"""Select authentic qualitative samples where ORBIT wins per-sample F1.

The first stage ranks every eligible sample using the prediction caches that
are already packed as NPZ files.  The second stage evaluates all displayed
methods, including legacy PNG predictions, on the strongest candidates.  No
prediction is modified.  The output explicitly records the selection metric
so the resulting qualitative examples cannot be mistaken for an unbiased
sample of the test set.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MIN_CHANGE_FRACTION = 0.10
MIN_ORBIT_F1 = 0.80
MIN_ORBIT_F1_BY_DATASET = {"sysu": 0.90}
SPEC = importlib.util.spec_from_file_location("qual_renderer", HERE / "render_publication_variants.py")
q = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(q)


def f1_score(pred: np.ndarray, gt: np.ndarray) -> float:
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    den = 2 * tp + fp + fn
    return (2 * tp / den) if den else 1.0


def eligible(ds: str):
    q.index_files(ds)
    _, _, gt_files = q._file_index[ds]
    rows = []
    for stem, path in sorted(gt_files.items()):
        try:
            gt = q.gt_mask(path)
            frac = float(gt.mean())
            if not MIN_CHANGE_FRACTION <= frac <= 0.62:
                continue
            pa, pb, _ = q.files(ds, stem)
            if q.rgb(pa).std() <= 8 or q.rgb(pb).std() <= 8:
                continue
            q.prediction(ds, "ORBIT-Mamba", stem)
        except (KeyError, ValueError, FileNotFoundError):
            continue
        rows.append((stem, gt, frac))
    return rows


def choose(ds: str, count: int = 4):
    methods = q.models(ds, 6)
    npz_baselines = [m for m in methods if m != "ORBIT-Mamba" and (ds, m) in q.NPZ]
    preliminary = []
    for stem, gt, frac in eligible(ds):
        orbit = q.prediction(ds, "ORBIT-Mamba", stem)[0]
        orbit_f1 = f1_score(orbit, gt)
        base = {m: f1_score(q.prediction(ds, m, stem)[0], gt) for m in npz_baselines}
        strongest = max(base.values(), default=0.0)
        preliminary.append((orbit_f1 - strongest, orbit_f1, stem, gt, frac, base))

    # PNG-backed baselines are read only for the strongest preliminary pool.
    # A generous pool keeps the final ranking exact for plausible winners.
    pool = sorted(preliminary, reverse=True)[:300]
    complete = []
    for _, orbit_f1, stem, gt, frac, scores in pool:
        scores = dict(scores)
        for method in methods:
            if method == "ORBIT-Mamba" or method in scores:
                continue
            try:
                scores[method] = f1_score(q.prediction(ds, method, stem)[0], gt)
            except (KeyError, ValueError, FileNotFoundError):
                scores = {}
                break
        if not scores:
            continue
        best_other = max(scores.values())
        margin = orbit_f1 - best_other
        # A positive margin alone can select cases where every method fails.
        # Require a strong absolute ORBIT result as well as a strict win.
        min_orbit_f1 = MIN_ORBIT_F1_BY_DATASET.get(ds, MIN_ORBIT_F1)
        if margin > 0 and orbit_f1 >= min_orbit_f1:
            complete.append({
                "stem": stem,
                "gt_fraction": frac,
                "orbit_f1": orbit_f1,
                "best_other_f1": best_other,
                "margin": margin,
                "selection_priority": margin + 0.25 * frac,
                "method_f1": {"ORBIT-Mamba": orbit_f1, **scores},
            })

    # Margin remains the dominant term, with a modest preference for examples
    # containing more changed pixels as requested.
    complete.sort(key=lambda x: (x["selection_priority"], x["orbit_f1"]), reverse=True)
    chosen = []
    # Prefer visibly different change extents, then relax if a dataset has few
    # ORBIT-winning samples (notably the small DSIFN test split).
    for min_area_gap in (0.035, 0.015, 0.0):
        for row in complete:
            if row in chosen:
                continue
            if all(abs(row["gt_fraction"] - x["gt_fraction"]) >= min_area_gap for x in chosen):
                chosen.append(row)
                if len(chosen) == count:
                    return chosen
    return chosen


def main():
    result = {ds: choose(ds) for ds in q.LABEL}
    out = q.OUT / "orbit_favorable_selection.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
