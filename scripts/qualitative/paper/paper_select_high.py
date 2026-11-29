#!/usr/bin/env python
"""Alternative sample selection (author request): LARGE changed area and ORBIT-Mamba F1/BF1 as high as possible; competitors may perform comparably.

Pool: changed-area ratio 0.25-0.60 (DSIFN-CD, SYSU-CD) / 0.20-0.60 (WHU-CD, LEVIR-CD+); F1/BF1 defined for all 7 models; no imagery-defect proxy hit; not one of the previously
shown paper samples; ORBIT-Mamba not worse than the best competitor by more than 0.02 F1 (so no sample where a competitor is clearly better).
Score = min(ORBIT F1, ORBIT BF1) + 0.3 r.  Pick 1 = top; pick 2 = best from a different scene and, where possible, a different change-size bin.
Reuses the verified model selection and cached per-image metrics from paper_select.py.  VISUALISATION ONLY."""
import csv, json, re, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_common import REPO, DS_LABEL, display, load_pair, load_masks

OUT = REPO / "results/qualitative_paper"; C = OUT / "cache_metrics"
RMIN = {"dsifn": 0.25, "sysu": 0.25, "whu": 0.20, "levir_plus": 0.20}
rep, ranks = [], {}
for ds in ("dsifn", "sysu", "whu", "levir_plus"):
    ms = json.load(open(OUT / f"model_selection_{ds}.json")); top = ms["competitors_top6"]; O = ms["orbit"]
    ms.setdefault("samples_v1_relaxed_competitor_filter", ms.get("samples"))
    prev = {s["image_id"] for s in ms["samples_v1_relaxed_competitor_filter"]}
    d = np.load(C / f"{ds}__orbit_seed{O['seed']}.npz", allow_pickle=True); stems = list(d["stems"]); fo, bo = d["f1"], d["bf1"]
    F = np.stack([np.load(C / f"{ds}__{c['architecture']}__{c['source']}.npz", allow_pickle=True)["f1"] for c in top], 1)
    B = np.stack([np.load(C / f"{ds}__{c['architecture']}__{c['source']}.npz", allow_pickle=True)["bf1"] for c in top], 1)
    gs, GT = load_masks(Path(top[0]["gt"])); gi = {s: i for i, s in enumerate(gs)}; r = np.array([GT[gi[s]].mean() for s in stems])
    def defects(stem):
        t1, t2 = load_pair(ds, stem); bad = []
        for n, im in (("T1", t1), ("T2", t2)):
            if (im.max(2) < 8).mean() > 0.02: bad.append(f"{n} nodata")
            if (im.min(2) > 235).mean() > 0.40: bad.append(f"{n} saturated")
            if ndi.laplace(im.mean(2)).var() < 8: bad.append(f"{n} blur")
        return bad
    ok = np.isfinite(fo) & np.isfinite(bo) & np.isfinite(F).all(1) & np.isfinite(B).all(1) & (r >= RMIN[ds]) & (r <= 0.60) & (fo - F.max(1) >= -0.02)
    ok &= np.array([s not in prev for s in stems])
    score = np.minimum(fo, bo) + 0.3 * r
    idx = [i for i in np.argsort(-np.where(ok, score, -9)) if ok[i]]
    cand = []
    for i in idx:
        if not defects(stems[i]): cand.append(i)
        if len(cand) >= 40: break
    srcid = lambda s: re.sub(r"_y\d+_x\d+$", "", s); sb = lambda i: int(r[i] > 0.4)
    first = cand[0]; rest = [i for i in cand[1:] if srcid(stems[i]) != srcid(stems[first])]
    second = next((i for i in rest if sb(i) != sb(first)), rest[0]); chosen = [first, second]
    with open(OUT / f"sample_candidates_{ds}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["image_id", "gt_change_ratio", "score", "orbit_F1", "orbit_BF1"] + [f"F1__{display(c['architecture'])}" for c in top] + [f"BF1__{display(c['architecture'])}" for c in top] + ["picked"])
        for i in cand[:15]:
            w.writerow([stems[i], f"{r[i]:.4f}", f"{score[i]:.4f}", f"{fo[i]:.4f}", f"{bo[i]:.4f}"] + [f"{x:.4f}" for x in F[i]] + [f"{x:.4f}" for x in B[i]] + [int(i in chosen)])
    ms["samples"] = [{"image_id": stems[i], "gt_change_ratio": float(r[i]), "orbit_F1": float(fo[i]), "orbit_BF1": float(bo[i]),
                      "F1": {display(c["architecture"]): float(F[i][k]) for k, c in enumerate(top)}, "BF1": {display(c["architecture"]): float(B[i][k]) for k, c in enumerate(top)},
                      "score": float(score[i])} for i in chosen]
    json.dump(ms, open(OUT / f"model_selection_{ds}.json", "w"), indent=1, default=str)
    rep.append(dict(dataset=ds, rule="large change + ORBIT min(F1,BF1)+0.3r; competitors unconstrained (not >0.02 F1 above... ORBIT)", r_min=RMIN[ds], pool=int(ok.sum()), picks=[stems[i] for i in chosen]))
    print(f"[{ds}] pool={int(ok.sum())} (r>={RMIN[ds]})")
    for i in chosen: print(f"    {stems[i]} r={r[i]:.2f} ORBIT F1 {fo[i]:.3f} BF1 {bo[i]:.3f} | competitors F1 {F[i].min():.2f}-{F[i].max():.2f} (mean {F[i].mean():.2f}) BF1 mean {B[i].mean():.2f}")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 6, figsize=(9, 6.2)); _, PO = load_masks(O["mask"]); pst = list(load_masks(O["mask"])[0]); pi = {s: k for k, s in enumerate(pst)}
    for j, i in enumerate(cand[:6]):
        t1, t2 = load_pair(ds, stems[i]); g = GT[gi[stems[i]]]; P = PO[pi[stems[i]]]
        err = np.zeros(g.shape + (3,)); err[g & P] = 1; err[~g & P] = (220 / 255, 40 / 255, 40 / 255); err[g & ~P] = (30 / 255, 110 / 255, 1)
        for rr, im in enumerate((t1, t2, np.dstack([g * 1.0] * 3), err)):
            axes[rr, j].imshow(im, interpolation="nearest"); axes[rr, j].axis("off")
        axes[0, j].set_title(f"{stems[i]}\nr={r[i]:.2f} F1={fo[i]:.3f} BF1={bo[i]:.3f}\ncomp mean F1={F[i].mean():.2f}", fontsize=5.5)
    fig.suptitle(f"{DS_LABEL[ds]} - top-6 candidates (T1, T2, GT, ORBIT-Mamba error map); picked {[stems[i] for i in chosen]}", fontsize=7)
    fig.tight_layout(pad=0.3); fig.savefig(OUT / f"contact_sheet_{ds}.png", dpi=160); plt.close(fig)
with open(OUT / "selection_report.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rep[0])); w.writeheader(); w.writerows(rep)
