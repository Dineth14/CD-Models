#!/usr/bin/env python
"""Third figure set: images on which ORBIT-Mamba's F1 AND BF1 are both very high (author request), two per dataset, informative contrast.

Pool: reference change 5-60 % of the image (meaningful but not near-whole-image), F1/BF1 defined for all six models, images and scenes not
already used in the primary figures.  Tier: min(ORBIT F1, ORBIT BF1) >= 0.95 (DSIFN-CD cannot reach it - its best per-image BF1 is ~0.66 - so its tier
is the top-5 by min(F1,BF1)).  Within the tier, rank by the margin over the best baseline (dF_best + dB_best); Example 1 = top, Example 2 = best
remaining image from a different scene and, where possible, a different change-size bin.  VISUALISATION ONLY; not representative; not for model selection."""
import csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qcommon import REPO, load_config, write_json

cfg = load_config(); S = cfg["selection"]; OUT = REPO / cfg["paths"]["out_dir"]; ORB = cfg["orbit"]["label"]
LO, HI, TIER, TOPK_FALLBACK = 0.05, 0.60, 0.95, 5
man = json.load(open(OUT / "qualitative_selection_manifest.json"))["datasets"]
rows = list(csv.DictReader(open(OUT / "qualitative_metrics_all_images.csv")))
prim = list(csv.DictReader(open(OUT / "qualitative_selected_samples.csv")))
used = {(r["dataset"], r["image_id"]) for r in prim}; used_src = {(r["dataset"], r["source_id"]) for r in prim}
fl = lambda v: None if v in ("", None) else float(v)
sel, cands, info = [], [], {}
for ds in cfg["datasets"]:
    bl = man[ds]["baselines"]; pool = []
    for r in (x for x in rows if x["dataset"] == ds):
        fr = float(r["gt_change_frac"])
        if not (LO <= fr <= HI) or (ds, r["image_id"]) in used or (ds, r["source_id"]) in used_src:
            continue
        F = [fl(r[f"F1__{m}"]) for m in bl]; B = [fl(r[f"BF1__{m}"]) for m in bl]; fo, bo = fl(r[f"F1__{ORB}"]), fl(r[f"BF1__{ORB}"])
        if None in F or None in B or fo is None or bo is None:
            continue
        pool.append(dict(dataset=ds, image_id=r["image_id"], source_id=r["source_id"], gt_change_frac=fr, orbit_F1=fo, orbit_BF1=bo,
                         orbit_min=min(fo, bo), F_best=max(F), B_best=max(B), dF_best=fo - max(F), dB_best=bo - max(B),
                         **{f"F1__{m}": f for m, f in zip(bl, F)}, **{f"BF1__{m}": b for m, b in zip(bl, B)}))
    tier = [p for p in pool if p["orbit_min"] >= TIER]; rule = f"min(F1,BF1) >= {TIER}; ranked by margin over the best baseline (dF_best + dB_best)"
    if len(tier) < 6:
        ahead = [p for p in pool if p["dF_best"] >= 0 and p["dB_best"] >= 0]          # ORBIT-Mamba at least as good as every baseline on F1 and BF1
        base = ahead if len(ahead) >= 2 else pool
        tier = sorted(base, key=lambda p: (-p["orbit_min"], p["image_id"]))[:TOPK_FALLBACK * 2]
        rule = ("fallback (0.95 unreachable on this dataset): images where ORBIT-Mamba is >= the best baseline on both F1 and BF1, ranked by ORBIT-Mamba min(F1,BF1)"
                if base is ahead else "fallback (0.95 unreachable): ranked by ORBIT-Mamba min(F1,BF1) only")
        for p in tier:
            p["score"] = p["orbit_min"]
    else:
        for p in tier:
            p["score"] = p["dF_best"] + p["dB_best"]
        tier.sort(key=lambda p: (-p["score"], p["image_id"]))
    seen, uniq = set(), []
    for p in tier:
        if p["source_id"] not in seen:
            seen.add(p["source_id"]); uniq.append(p)
    bins = S["size_bins"]; sb = lambda f: sum(f > b for b in bins)
    E1 = uniq[0]; rest = [p for p in uniq[1:] if p["image_id"] != E1["image_id"]]
    E2 = next((p for p in rest if sb(p["gt_change_frac"]) != sb(E1["gt_change_frac"])), rest[0])
    for i, p in enumerate(uniq[: S["top_k"]], 1):
        cands.append({"rank": i, **p})
    for k, p in ((1, E1), (2, E2)):
        sel.append({"example": k, **p})
    info[ds] = {"status": "OK", "pool": len(pool), "tier_rule": rule, "tier_size": len(tier), "baselines": bl, "orbit_seed": man[ds]["orbit_seed"],
                "split": man[ds]["split"], "example_1": E1["image_id"], "example_2": E2["image_id"]}
    print(f"[{ds}] pool={len(pool)} tier={len(tier)} ({rule})")
    for k, p in ((1, E1), (2, E2)):
        print(f"   {k}: {p['image_id']} change {100*p['gt_change_frac']:.0f}% ORBIT F1 {p['orbit_F1']:.3f} BF1 {p['orbit_BF1']:.3f} | best baseline F1 {p['F_best']:.3f} BF1 {p['B_best']:.3f} | dF {p['dF_best']:+.3f} dB {p['dB_best']:+.3f}")
def dump(path, rr):
    cols = list(dict.fromkeys(k for r in rr for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rr)
dump(OUT / "qualitative_high_score_selected.csv", sel); dump(OUT / "qualitative_high_score_candidates.csv", cands)
write_json(OUT / "qualitative_high_score_manifest.json", {"rule": __doc__, "datasets": info})
