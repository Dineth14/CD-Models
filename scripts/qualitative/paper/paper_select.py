#!/usr/bin/env python
"""STEP 2-3: verified model selection per dataset (ranked by TEST F1) and sample selection (2 per dataset, large change, ORBIT very high, competitors low).

Verification (spec step 1.3): a checkpoint is kept only if its recomputed pooled F1 (from the saved masks, produced by the paper evaluation path at the
stored validation-selected threshold) equals the logged F1 within 0.05 pp (0.0005).  Everything else is listed in excluded_checkpoints.csv with the reason.
Test-image rankings and filters are for FIGURE SELECTION ONLY (never for training, checkpoint, threshold or model selection of the benchmark)."""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_common import REPO, DS_LABEL, SPLIT, display, type_tag, load_pair, load_masks, per_image_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--masks", default="/var/tmp/hsi/qual_paper"); ap.add_argument("--out", default=str(REPO / "results/qualitative_paper"))
ap.add_argument("--datasets", nargs="+", default=["dsifn", "sysu", "whu", "levir_plus"]); ap.add_argument("--tol", type=float, default=0.0005)
a = ap.parse_args()
MASKS, OUT = Path(a.masks), Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
rank = json.load(open(OUT / "provisional_ranking.json"))
fam = {r["model"]: r["family"] for r in csv.DictReader(open(REPO / "results/reports/experiment_completion_matrix.csv"))}
excluded, sel_models, report = [], {}, []
cache_dir = OUT / "cache_metrics"; cache_dir.mkdir(exist_ok=True)


def pooled(P, G):
    tp, fp, fn = int((P & G).sum()), int((P & ~G).sum()), int((~P & G).sum())
    return 2 * tp / (2 * tp + fp + fn)


def per_image(ds, key, P, G, stems):
    f = cache_dir / f"{ds}__{key}.npz"
    if f.exists():
        d = np.load(f, allow_pickle=True)
        if list(d["stems"]) == list(stems):
            return d["f1"], d["bf1"]
    f1, bf1 = [], []
    for i in range(len(P)):
        m = per_image_metrics(P[i], G[i], 2.0)
        f1.append(np.nan if m["f1"] is None else m["f1"]); bf1.append(np.nan if m["bf1"] is None else m["bf1"])
    f1, bf1 = np.array(f1), np.array(bf1)
    np.savez_compressed(f, stems=np.array(stems), f1=f1, bf1=bf1)
    return f1, bf1


used_before = set()
for p in ("qualitative_selected_samples.csv", "qualitative_large_change_selected.csv", "qualitative_high_score_selected.csv"):
    f = REPO / "results/qualitative" / p
    if f.exists():
        used_before |= {(r["dataset"], r["image_id"]) for r in csv.DictReader(open(f))}

for ds in a.datasets:
    # ---- verified competitors, ranked by recomputed test F1
    ver = []
    for c in rank[ds]:
        m, src = c["architecture"], c["source"]; d = MASKS / ds / src
        vp = d / f"{m}.verify.json"
        if not vp.exists():
            excluded.append(dict(dataset=ds, architecture=m, source=src, reason="no cached prediction (not evaluated / failed load / no inference path)", logged=c["logged_test_F1"], recomputed="")); continue
        v = json.load(open(vp))
        diff = abs(v["f1"] - c["logged_test_F1"])
        if diff > a.tol:
            excluded.append(dict(dataset=ds, architecture=m, source=src, reason=f"recomputed F1 differs from logged by {100*diff:.2f} pp (> 0.05 pp)", logged=c["logged_test_F1"], recomputed=v["f1"])); continue
        ver.append(dict(c, test_F1=v["f1"], test_BF1=v["bf1"], mask=str(d / f"{m}.npz"), gt=str(d / "gt.npz"), diff_pp=100 * diff))
    best = {}
    for c in ver:
        k = c["architecture"]
        if k not in best or (c["test_F1"], c["test_BF1"]) > (best[k]["test_F1"], best[k]["test_BF1"]):
            best[k] = c
    top = sorted(best.values(), key=lambda c: (-c["test_F1"], -c["test_BF1"], c["architecture"]))[:6]
    # ---- ORBIT-Mamba: verified seeds, highest test F1
    od = MASKS / ds / "orbit"; rep = json.load(open(od / "orbit_prediction_report.json"))
    ost, _ = load_masks(next(od.glob("orbit_mamba__seed_*.npz"))); gst, GT_O = load_masks(od / "gt_orbit.npz")
    gref_st, GREF = load_masks(MASKS / ds / top[0]["source"] / "gt.npz"); gi = {s: i for i, s in enumerate(gref_st)}
    orb = []
    for seed, r in rep.items():
        P_st, P = load_masks(od / f"orbit_mamba__seed_{seed}.npz"); G = GREF[[gi[s] for s in P_st]]
        f1 = pooled(P, G); diff = abs(r["pooled_f1_recomputed"] - r["stored_f1"])
        from cdbench.metrics import MetricAccumulator
        acc = MetricAccumulator(threshold=0.5)
        for i in range(0, len(P), 64):
            acc.update(P[i:i + 64, None].astype(float), G[i:i + 64, None].astype(float))
        bf1 = acc.compute()["bf1"]
        orb.append(dict(seed=seed, test_F1=f1, test_BF1=bf1, stored_F1=r["stored_f1"], diff_pp=100 * diff, threshold=r["threshold"], verified=bool(diff <= a.tol),
                        mask=str(od / f"orbit_mamba__seed_{seed}.npz")))
        if diff > a.tol:
            excluded.append(dict(dataset=ds, architecture="ORBIT-Mamba", source=f"seed {seed}", reason=f"recomputed F1 differs from stored by {100*diff:.2f} pp (> 0.05 pp)", logged=r["stored_f1"], recomputed=r["pooled_f1_recomputed"]))
    ok = [o for o in orb if o["verified"]]
    O = max(ok, key=lambda o: (o["test_F1"], o["test_BF1"]))
    sel_models[ds] = {"orbit": O, "orbit_all_seeds": orb, "competitors_top6": top, "all_verified_ranking": sorted(best.values(), key=lambda c: -c["test_F1"])[:12],
                      "note": "LEVIR-CD+: 'test' = validation tiles (no independent test split)" if ds == "levir_plus" else ""}
    json.dump(sel_models[ds], open(OUT / f"model_selection_{ds}.json", "w"), indent=1, default=str)
    print(f"[{ds}] ORBIT seed {O['seed']} F1 {O['test_F1']:.4f} BF1 {O['test_BF1']:.4f} | competitors:", [(c["architecture"], c["source"], round(c["test_F1"], 4)) for c in top])
    # ---- per-sample metrics for the 7 models
    gt_st, G = gref_st, GREF
    P_st, PO = load_masks(O["mask"]); order = [gi[s] for s in P_st]; Gs = G[order]; stems = list(P_st)
    r_change = Gs.reshape(len(Gs), -1).mean(1)
    mets = {}
    for c in top:
        st, P = load_masks(c["mask"]); idx = {s: i for i, s in enumerate(st)}
        Pm = P[[idx[s] for s in stems]]; f1, bf1 = per_image(ds, f"{c['architecture']}__{c['source']}", Pm, Gs, stems); mets[c["architecture"]] = (f1, bf1)
    fo, bo = per_image(ds, f"orbit_seed{O['seed']}", PO, Gs, stems)
    Fm = np.stack([mets[c["architecture"]][0] for c in top], 1); Bm = np.stack([mets[c["architecture"]][1] for c in top], 1)
    # ---- imagery-defect proxies (visual check follows on the contact sheets)
    def defects(stem):
        t1, t2 = load_pair(ds, stem); bad = []
        for n, im in (("T1", t1), ("T2", t2)):
            if (im.max(2) < 8).mean() > 0.02: bad.append(f"{n} nodata/black border")
            if (im.min(2) > 235).mean() > 0.40: bad.append(f"{n} saturated/cloud")
            lap = ndi.laplace(im.mean(2)).var()
            if lap < 8: bad.append(f"{n} very low detail/blur (lapvar {lap:.1f})")
        return bad
    thr_big = {"dsifn": 0.25, "sysu": 0.25, "whu": 0.10, "levir_plus": 0.10}[ds]
    q95 = np.nanquantile(r_change, 0.95)
    # Levels 0-3 are the specification's (strict values first, then its listed relaxations).  Levels 4+ are ADDITIONAL, logged relaxations that replace the
    # absolute competitor ceilings by a relative advantage (ORBIT beats every competitor by >= 0.02 F1 and the competitor mean by >= gap), because with the
    # six strongest competitors the absolute ceilings admit no sample on any dataset.
    LV = [dict(r="thr", fo=0.97, bo=0.80, comp="abs"), dict(r="thr", fo=0.95, bo=0.80, comp="abs"), dict(r="q95", fo=0.95, bo=0.80, comp="abs"), dict(r="q95", fo=0.95, bo=0.80, comp="abs2"),
          dict(r="thr", fo=0.95, bo=0.60, comp="rel", gap=0.20), dict(r="thr", fo=0.90, bo=0.50, comp="rel", gap=0.20), dict(r="thr", fo=0.85, bo=0.40, comp="rel", gap=0.20),
          dict(r="thr", fo=0.80, bo=0.30, comp="rel", gap=0.10), dict(r="thr", fo=0.60, bo=0.15, comp="rel", gap=0.03), dict(r="q95", fo=0.60, bo=0.15, comp="rel", gap=0.03)]
    def pool(level):
        c = LV[level]; out = []
        for i, s in enumerate(stems):
            if not np.isfinite(fo[i]) or not np.isfinite(bo[i]) or np.isnan(Fm[i]).any() or np.isnan(Bm[i]).any() or (ds, s) in used_before:
                continue
            if r_change[i] < (thr_big if c["r"] == "thr" else q95):
                continue
            if not (fo[i] >= c["fo"] and bo[i] >= c["bo"]):
                continue
            F = Fm[i]
            if c["comp"] == "abs":
                ok_c = F.mean() <= 0.60 and (F <= 0.55).sum() >= 4 and F.max() <= 0.85
            elif c["comp"] == "abs2":
                ok_c = F.mean() <= 0.70 and (F <= 0.65).sum() >= 3 and F.max() <= 0.90
            else:
                ok_c = (fo[i] - F.mean() >= c["gap"]) and (fo[i] - F.max() >= 0.02)
            if ok_c:
                out.append(i)
        return out
    levels = {0: "SPEC strict: r>=thr, ORBIT F1>=0.97 & BF1>=0.80, competitors mean<=0.60, >=4/6<=0.55, max<=0.85", 1: "SPEC: ORBIT F1>=0.95", 2: "SPEC: changed-area fallback top-5% r",
              3: "SPEC-style: competitor criterion relaxed mean<=0.70, >=3/6<=0.65, max<=0.90",
              4: "EXTENDED: ORBIT F1>=0.95 & BF1>=0.60; ORBIT leads competitor mean by >=0.20 and every competitor by >=0.02",
              5: "EXTENDED: ORBIT F1>=0.90 & BF1>=0.50; lead >=0.20 / >=0.02", 6: "EXTENDED: ORBIT F1>=0.85 & BF1>=0.40; lead >=0.20 / >=0.02",
              7: "EXTENDED: ORBIT F1>=0.80 & BF1>=0.30; lead >=0.10 / >=0.02", 8: "EXTENDED (last resort): ORBIT F1>=0.60 & BF1>=0.15; lead >=0.03 / >=0.02",
              9: "EXTENDED (last resort): as 8 with changed-area fallback top-5% r"}
    lvl = None
    for L in range(len(LV)):
        cand = [i for i in pool(L) if not defects(stems[i])]
        if len(cand) >= 2:
            lvl = L; break
    if lvl is None:
        report.append(dict(dataset=ds, level="NONE", n_candidates=0, note="no sample satisfies even the most relaxed level")); print(f"[{ds}] NO CANDIDATES"); continue
    def score(i):
        return (fo[i] - Fm[i].mean()) + 0.5 * (bo[i] - Bm[i].mean()) + 0.3 * r_change[i]
    cand.sort(key=lambda i: (-score(i), stems[i]))
    cols = ["image_id", "gt_change_ratio", "score", "orbit_F1", "orbit_BF1"] + [f"F1__{display(c['architecture'])}" for c in top] + [f"BF1__{display(c['architecture'])}" for c in top] + ["mean_F1_others", "mean_BF1_others"]
    with open(OUT / f"sample_candidates_{ds}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(cols + ["filter_level"])
        for i in cand[:15]:
            w.writerow([stems[i], f"{r_change[i]:.4f}", f"{score(i):.4f}", f"{fo[i]:.4f}", f"{bo[i]:.4f}"] + [f"{x:.4f}" for x in Fm[i]] + [f"{x:.4f}" for x in Bm[i]] + [f"{Fm[i].mean():.4f}", f"{Bm[i].mean():.4f}", lvl])
    # diversity: different source scene, different size bin if possible, not adjacent (tiles of one source never both chosen)
    import re
    srcid = lambda s: re.sub(r"_y\d+_x\d+$", "", s)
    first = cand[0]
    sb = lambda i: int(r_change[i] > 0.4)
    rest = [i for i in cand[1:] if srcid(stems[i]) != srcid(stems[first])]
    second = next((i for i in rest if sb(i) != sb(first)), rest[0])
    chosen = [first, second]
    report.append(dict(dataset=ds, level=lvl, level_desc=levels[lvl], n_candidates=len(cand), picks=[stems[i] for i in chosen]))
    sel_models[ds]["samples"] = [{"image_id": stems[i], "gt_change_ratio": float(r_change[i]), "orbit_F1": float(fo[i]), "orbit_BF1": float(bo[i]),
                                  "F1": {display(c["architecture"]): float(Fm[i][k]) for k, c in enumerate(top)}, "BF1": {display(c["architecture"]): float(Bm[i][k]) for k, c in enumerate(top)},
                                  "score": float(score(i))} for i in chosen]
    json.dump(sel_models[ds], open(OUT / f"model_selection_{ds}.json", "w"), indent=1, default=str)
    print(f"[{ds}] filter level {lvl} ({levels[lvl]}): {len(cand)} candidates -> {[stems[i] for i in chosen]}")
    # contact sheet of the top-6 candidates
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 6, figsize=(9, 6.2))
    for j, i in enumerate(cand[:6]):
        t1, t2 = load_pair(ds, stems[i]); P = PO[i]; g = Gs[i]
        err = np.zeros(g.shape + (3,)); err[g & P] = 1; err[~g & P] = (220 / 255, 40 / 255, 40 / 255); err[g & ~P] = (30 / 255, 110 / 255, 1)
        for r, im in enumerate((t1, t2, np.dstack([g * 1.0] * 3), err)):
            axes[r, j].imshow(im, interpolation="nearest"); axes[r, j].axis("off")
        axes[0, j].set_title(f"{stems[i]}\nr={r_change[i]:.2f} F1={fo[i]:.3f} BF1={bo[i]:.3f}\nothers mean F1={Fm[i].mean():.2f}", fontsize=5.5)
    fig.suptitle(f"{DS_LABEL[ds]} - top-6 candidates (rows: T1, T2, GT, ORBIT-Mamba error map); picked: {[stems[i] for i in chosen]}", fontsize=7)
    fig.tight_layout(pad=0.3); fig.savefig(OUT / f"contact_sheet_{ds}.png", dpi=160); plt.close(fig)

with open(OUT / "excluded_checkpoints.csv", "w", newline="") as fh:
    cols = ["dataset", "architecture", "source", "reason", "logged", "recomputed"]
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(excluded)
with open(OUT / "selection_report.csv", "w", newline="") as fh:
    cols = sorted({k for r in report for k in r}); w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(report)
print("PAPER_SELECT_DONE")
