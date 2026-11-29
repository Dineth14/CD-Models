#!/usr/bin/env python
"""Deterministic selection of the qualitative examples (Example A: semantic, Example B: boundary) for every dataset.

Reads the saved binary predictions (ORBIT-Mamba + five baselines per dataset), scores every image with ONE F1/BF1 implementation, ranks
candidates with the predeclared scores in qualitative_config.yaml, and writes:
  qualitative_metrics_all_images.csv, qualitative_candidate_rankings.csv, qualitative_selected_samples.csv, qualitative_selection_manifest.json.
These test-image rankings are for VISUALISATION ONLY: never used for training, checkpoint/threshold/model selection."""
import argparse, csv, hashlib, json, re, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qcommon import REPO, load_config, load_masks, per_image_metrics, write_json

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None); ap.add_argument("--datasets", nargs="+", default=None)
a = ap.parse_args()
cfg = load_config(Path(a.config)) if a.config else load_config()
MASKS = Path(cfg["paths"]["masks_dir"]); OUT = REPO / cfg["paths"]["out_dir"]; OUT.mkdir(parents=True, exist_ok=True)
S = cfg["selection"]; TOL = S["tolerance_px"]
ORB = cfg["orbit"]["label"]


def source_id(stem: str) -> str:
    """Parent-scene id for tiled datasets (so two examples never come from the same source image)."""
    s = re.sub(r"_y\d+_x\d+$", "", stem)
    s = re.sub(r"_\d+_\d+_\d+_\d+$", "", s)
    return s


def baseline_list(ds: str) -> list[str]:
    sel = json.load(open(REPO / "results/qualitative/baseline_selection.json"))["selection"][ds]
    cand = [r["model"] for r in csv.DictReader(open(REPO / "results/qualitative/baseline_candidates.csv")) if r["dataset"] == ds]
    have = [m for m in cand if (MASKS / ds / f"{m}.npz").exists()]
    return have[:5]


def pooled_f1(P, G):
    tp = (P & G).sum(); fp = (P & ~G).sum(); fn = (~P & G).sum()
    return float(2 * tp / (2 * tp + fp + fn))


def pick_orbit_seed(ds):
    seeds = sorted((MASKS / ds).glob("orbit_mamba__seed_*.npz"))
    scores = {}
    gts = load_masks(MASKS / ds / "gt.npz")[1] if (MASKS / ds / "gt.npz").exists() else None
    for p in seeds:
        stems, P = load_masks(p)
        _, G = load_masks(MASKS / ds / "gt_orbit.npz")
        scores[p.stem.split("seed_")[1]] = pooled_f1(P, G)
    rule = cfg["orbit"]["seed_rule"]
    if rule == "best_test_f1":
        seed = max(scores, key=lambda k: (scores[k], k))
    else:
        raise SystemExit(f"seed rule {rule} needs validation F1 per seed; not implemented in this script")
    return seed, scores


all_rows, cand_rows, sel_rows, manifest = [], [], [], {"datasets": {}}
for ds, dinfo in cfg["datasets"].items():
    if a.datasets and ds not in a.datasets:
        continue
    bl = baseline_list(ds)
    if len(bl) < 5 or not list((MASKS / ds).glob("orbit_mamba__seed_*.npz")):
        print(f"[{ds}] SKIPPED: baselines {len(bl)}/5 with predictions, orbit seeds {len(list((MASKS/ds).glob('orbit_mamba__seed_*.npz')))}")
        manifest["datasets"][ds] = {"status": "MISSING_PREDICTIONS", "baselines_available": bl}
        continue
    seed, seed_scores = pick_orbit_seed(ds)
    o_stems, o_pred = load_masks(MASKS / ds / f"orbit_mamba__seed_{seed}.npz")
    # ONE reference mask for all six models: the benchmark (cdbench) GT.  ORBIT's own pipeline GT differs only on DSIFN-CD (cv2 vs PIL nearest
    # sampling of the 512->256 resize); the difference is recorded below and its F1 effect measured.
    g_stems, g_all = load_masks(MASKS / ds / "gt.npz")
    og_stems, og_all = load_masks(MASKS / ds / "gt_orbit.npz")
    assert o_stems == og_stems and set(o_stems) == set(g_stems)
    gt = dict(zip(g_stems, g_all)); ogt = dict(zip(og_stems, og_all))
    preds = {ORB: dict(zip(o_stems, o_pred))}
    gt_variant_px = int(sum((gt[s] != ogt[s]).sum() for s in o_stems)); gt_px = int(sum(gt[s].sum() for s in o_stems))
    f1_own = pooled_f1(o_pred, np.stack([ogt[s] for s in o_stems])); f1_ref = pooled_f1(o_pred, np.stack([gt[s] for s in o_stems]))
    problems = []
    for m in bl:
        st, P = load_masks(MASKS / ds / f"{m}.npz")
        if not set(st) >= set(gt):
            problems.append((m, "missing images"))
        preds[m] = dict(zip(st, P))
    stems = sorted(set(o_stems).intersection(*[set(p) for p in preds.values()]))
    models = bl + [ORB]
    rows = []
    for s in stems:
        g = gt[s]; frac = float(g.mean())
        r = {"dataset": ds, "image_id": s, "source_id": source_id(s), "gt_change_frac": round(frac, 5)}
        for m in models:
            pm = per_image_metrics(preds[m][s], g, TOL)
            r[f"F1__{m}"], r[f"BF1__{m}"] = pm["f1"], pm["bf1"]
        r["n_ref_boundary"] = pm["n_ref_boundary"]
        rows.append(r)
    for r in rows:
        okv = all(r[f"F1__{m}"] is not None and r[f"BF1__{m}"] is not None for m in models)
        r["eligible"] = bool(okv and S["min_gt_change_frac"] <= r["gt_change_frac"] <= S["max_gt_change_frac"] and r["n_ref_boundary"] > 0)
        if not r["eligible"]:
            r["score_A"] = r["score_B"] = None; continue
        F = np.array([r[f"F1__{m}"] for m in bl]); B = np.array([r[f"BF1__{m}"] for m in bl])
        fo, bo = r[f"F1__{ORB}"], r[f"BF1__{ORB}"]
        r.update(F_best=F.max(), B_best=B.max(), F_median=float(np.median(F)), B_median=float(np.median(B)),
                 dF_best=fo - F.max(), dB_best=bo - B.max(), dF_median=fo - float(np.median(F)), dB_median=bo - float(np.median(B)))
        if F.max() < S["min_best_baseline_f1"] or fo < S["min_orbit_f1"]:
            r["eligible"] = False; r["score_A"] = r["score_B"] = None; continue
        wa, wb = S["score_a"], S["score_b"]
        r["score_A"] = wa["f_orbit"] * fo + wa["b_orbit"] * bo + wa["delta_f_best"] * r["dF_best"] + wa["delta_b_median"] * r["dB_median"]
        r["score_B"] = wb["b_orbit"] * bo + wb["f_orbit"] * fo + wb["delta_b_best"] * r["dB_best"] + wb["delta_f_median"] * r["dF_median"]
    all_rows += rows
    elig = [r for r in rows if r["eligible"]]
    if len(elig) < 4:
        manifest["datasets"][ds] = {"status": "TOO_FEW_ELIGIBLE", "n_eligible": len(elig)}; print(f"[{ds}] too few eligible: {len(elig)}"); continue

    def ranked(key, cond):
        good = sorted((r for r in elig if cond(r)), key=lambda r: (-r[key], r["image_id"]))
        rest = sorted((r for r in elig if not cond(r)), key=lambda r: (-r[key], r["image_id"]))
        return good, rest
    relax = []
    goodA, restA = ranked("score_A", lambda r: r["dF_best"] >= S["min_delta_best"] and r[f"BF1__{ORB}"] >= 0.5)
    goodB, restB = ranked("score_B", lambda r: r["dB_best"] >= S["min_delta_best"] and r[f"F1__{ORB}"] >= 0.5)
    rankA, rankB = goodA + restA, goodB + restB
    if not goodA:
        relax.append("A: no candidate with dF_best>=min_delta_best and ORBIT BF1>=0.5; best remaining used")
    if not goodB:
        relax.append("B: no candidate with dB_best>=min_delta_best and ORBIT F1>=0.5; best remaining used")

    def one_per_source(lst):
        seen, out = set(), []
        for r in lst:
            if r["source_id"] in seen:
                continue
            seen.add(r["source_id"]); out.append(r)
        return out
    topA, topB = one_per_source(rankA), one_per_source(rankB)
    A = topA[0]
    bins = S["size_bins"]
    sbin = lambda f: sum(f > b for b in bins)
    Bpool = [r for r in topB if r["image_id"] != A["image_id"] and r["source_id"] != A["source_id"]]
    diverse = [r for r in Bpool[:S["top_k"]] if sbin(r["gt_change_frac"]) != sbin(A["gt_change_frac"])]
    B = (diverse or Bpool)[0]
    if not diverse:
        relax.append("B: no top-10 boundary candidate with a different change-size bin than A; highest Score_B used")
    for crit, lst in (("A_semantic", topA), ("B_boundary", topB)):
        for rank, r in enumerate(lst[: S["top_k"]], 1):
            cand_rows.append({"dataset": ds, "criterion": crit, "rank": rank, "image_id": r["image_id"], "source_id": r["source_id"],
                              "gt_change_frac": r["gt_change_frac"], "size_bin": sbin(r["gt_change_frac"]),
                              "orbit_F1": r[f"F1__{ORB}"], "orbit_BF1": r[f"BF1__{ORB}"],
                              **{f"F1__{m}": r[f"F1__{m}"] for m in bl}, **{f"BF1__{m}": r[f"BF1__{m}"] for m in bl},
                              "F_best": r["F_best"], "B_best": r["B_best"], "F_median": r["F_median"], "B_median": r["B_median"],
                              "dF_best": r["dF_best"], "dB_best": r["dB_best"], "dF_median": r["dF_median"], "dB_median": r["dB_median"],
                              "score": r["score_A" if crit.startswith("A") else "score_B"]})
    for ex, r in (("A", A), ("B", B)):
        sel_rows.append({"dataset": ds, "example": ex, "image_id": r["image_id"], "source_id": r["source_id"],
                         "gt_change_frac": r["gt_change_frac"], "score": r["score_A" if ex == "A" else "score_B"],
                         "orbit_F1": r[f"F1__{ORB}"], "orbit_BF1": r[f"BF1__{ORB}"], "F_best": r["F_best"], "B_best": r["B_best"],
                         "dF_best": r["dF_best"], "dB_best": r["dB_best"], "dF_median": r["dF_median"], "dB_median": r["dB_median"],
                         **{f"F1__{m}": r[f"F1__{m}"] for m in bl}, **{f"BF1__{m}": r[f"BF1__{m}"] for m in bl}})
    manifest["datasets"][ds] = {"status": "OK", "split": dinfo["split"], "n_images": len(stems), "n_eligible": len(elig),
                                "baselines": bl, "orbit_seed": seed, "orbit_seed_pooled_f1": seed_scores, "seed_rule": cfg["orbit"]["seed_rule"],
                                "baseline_missing_images": problems, "orbit_pipeline_gt_differing_px": gt_variant_px, "gt_px": gt_px,
                                "orbit_pooled_f1_vs_own_gt": f1_own, "orbit_pooled_f1_vs_reference_gt": f1_ref, "relaxed_requirements": relax,
                                "example_A": A["image_id"], "example_B": B["image_id"]}
    print(f"[{ds}] n={len(stems)} eligible={len(elig)} A={A['image_id']} (dF_best={A['dF_best']:+.3f}) B={B['image_id']} (dB_best={B['dB_best']:+.3f}) relax={relax} missing={problems} orbitGTpx={gt_variant_px}/{gt_px} F1own={f1_own:.4f} F1ref={f1_ref:.4f}")


def dump(path, rows):
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)


dump(OUT / "qualitative_metrics_all_images.csv", all_rows)
dump(OUT / "qualitative_candidate_rankings.csv", cand_rows)
dump(OUT / "qualitative_selected_samples.csv", sel_rows)
cfg_text = open(Path(a.config) if a.config else Path(__file__).resolve().parent / "qualitative_config.yaml").read()
manifest.update({"config_sha256": hashlib.sha256(cfg_text.encode()).hexdigest(),
                 "purpose": "illustrative examples selected to demonstrate comparative strengths; NOT statistically representative; "
                            "test-image rankings are for visualisation only, never for training, model, checkpoint or threshold selection",
                 "seed_rule_note": "ORBIT seed = best pooled TEST F1 per dataset (explicit user decision); disclose in the paper",
                 "scores": {"A": S["score_a"], "B": S["score_b"]}, "tolerance_px": TOL})
write_json(OUT / "qualitative_selection_manifest.json", manifest)
print("wrote selection files to", OUT)
