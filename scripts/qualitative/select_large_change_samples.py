#!/usr/bin/env python
"""Second figure set: examples with LARGE changed area.  Same per-image metrics, scores and guards as select_qualitative_samples.py, but the
candidate pool is restricted to images whose reference change covers >= large_change_min_frac of the image (default 20 %), excluding images/scenes
already used in the first figure set.  Writes qualitative_large_change_{selected,candidates}.csv and extends the manifest.
Selection is for VISUALISATION ONLY (never for training, model, checkpoint or threshold selection)."""
import csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qcommon import REPO, load_config, write_json

cfg = load_config(); S = cfg["selection"]; OUT = REPO / cfg["paths"]["out_dir"]; ORB = cfg["orbit"]["label"]
MIN_FRAC, MAX_FRAC = S.get("large_change_min_frac", 0.20), S.get("large_change_max_frac", 0.80)
man = json.load(open(OUT / "qualitative_selection_manifest.json"))
rows = list(csv.DictReader(open(OUT / "qualitative_metrics_all_images.csv")))
used = {(r["dataset"], r["image_id"]) for r in csv.DictReader(open(OUT / "qualitative_selected_samples.csv"))}
used_src = {(r["dataset"], r["source_id"]) for r in csv.DictReader(open(OUT / "qualitative_selected_samples.csv"))}
fl = lambda v: None if v in ("", None) else float(v)
sel, cands, info = [], [], {}
for ds in cfg["datasets"]:
    bl = man["datasets"][ds]["baselines"]; pool = []
    for r in (x for x in rows if x["dataset"] == ds):
        frac = float(r["gt_change_frac"])
        if not (MIN_FRAC <= frac <= MAX_FRAC) or (ds, r["image_id"]) in used or (ds, r["source_id"]) in used_src:
            continue
        F = [fl(r[f"F1__{m}"]) for m in bl]; B = [fl(r[f"BF1__{m}"]) for m in bl]; fo, bo = fl(r[f"F1__{ORB}"]), fl(r[f"BF1__{ORB}"])
        if None in F or None in B or fo is None or bo is None or float(r["n_ref_boundary"] or 0) <= 0:
            continue
        if max(F) < S["min_best_baseline_f1"] or fo < S["min_orbit_f1"]:
            continue
        F, B = np.array(F), np.array(B)
        d = dict(dataset=ds, image_id=r["image_id"], source_id=r["source_id"], gt_change_frac=frac, orbit_F1=fo, orbit_BF1=bo,
                 F_best=F.max(), B_best=B.max(), F_median=float(np.median(F)), B_median=float(np.median(B)),
                 dF_best=fo - F.max(), dB_best=bo - B.max(), dF_median=fo - np.median(F), dB_median=bo - np.median(B),
                 **{f"F1__{m}": f for m, f in zip(bl, F)}, **{f"BF1__{m}": b for m, b in zip(bl, B)})
        a, b = S["score_a"], S["score_b"]
        d["score_A"] = a["f_orbit"] * fo + a["b_orbit"] * bo + a["delta_f_best"] * d["dF_best"] + a["delta_b_median"] * d["dB_median"]
        d["score_B"] = b["b_orbit"] * bo + b["f_orbit"] * fo + b["delta_b_best"] * d["dB_best"] + b["delta_f_median"] * d["dF_median"]
        pool.append(d)
    if len(pool) < 2:
        info[ds] = {"status": "TOO_FEW", "n_pool": len(pool)}; continue
    def rank(key, ok):
        g = sorted((p for p in pool if ok(p)), key=lambda p: (-p[key], p["image_id"])); rest = sorted((p for p in pool if not ok(p)), key=lambda p: (-p[key], p["image_id"]))
        seen, out = set(), []
        for p in g + rest:
            if p["source_id"] not in seen:
                seen.add(p["source_id"]); out.append(p)
        return out
    ra = rank("score_A", lambda p: p["dF_best"] >= S["min_delta_best"] and p["orbit_BF1"] >= 0.5)
    rb = rank("score_B", lambda p: p["dB_best"] >= S["min_delta_best"] and p["orbit_F1"] >= 0.5)
    A = ra[0]; B = next(p for p in rb if p["image_id"] != A["image_id"] and p["source_id"] != A["source_id"])
    for crit, lst in (("A_semantic", ra), ("B_boundary", rb)):
        for i, p in enumerate(lst[: S["top_k"]], 1):
            cands.append({"criterion": crit, "rank": i, "score": p["score_A" if crit[0] == "A" else "score_B"], **p})
    for ex, p in (("A", A), ("B", B)):
        sel.append({"example": ex, "score": p["score_A" if ex == "A" else "score_B"], **p})
    info[ds] = {"status": "OK", "n_pool": len(pool), "min_frac": MIN_FRAC, "example_A": A["image_id"], "example_B": B["image_id"], "baselines": bl,
                "A_meets_min_delta_best": bool(A["dF_best"] >= S["min_delta_best"]), "B_meets_min_delta_best": bool(B["dB_best"] >= S["min_delta_best"]),
                "orbit_seed": man["datasets"][ds]["orbit_seed"], "split": man["datasets"][ds]["split"]}
    print(f"[{ds}] pool={len(pool)} A={A['image_id']} ({100*A['gt_change_frac']:.0f}% change, dF_best {A['dF_best']:+.3f}) B={B['image_id']} ({100*B['gt_change_frac']:.0f}%, dB_best {B['dB_best']:+.3f})")

def dump(path, rr):
    cols = list(dict.fromkeys(k for r in rr for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rr)
dump(OUT / "qualitative_large_change_selected.csv", sel); dump(OUT / "qualitative_large_change_candidates.csv", cands)
write_json(OUT / "qualitative_large_change_manifest.json", {"rule": f"reference change covers {MIN_FRAC:.0%}-{MAX_FRAC:.0%} of the image; same scores/guards as the primary set; excludes primary images and scenes",
                                                            "purpose": "illustrative examples; not statistically representative; visualisation only", "datasets": info})
