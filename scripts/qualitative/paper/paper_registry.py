#!/usr/bin/env python
"""STEP 1-2 (registry + provisional ranking).  Builds checkpoints_registry.csv over OLD_REPO (legacy CD-Models results/ + per-model repos, via the
checkpoint inventory scan) and NEW_REPO (cdbench experiments + the ORBIT-Mamba final runs), then ranks the competitors per dataset by TEST F1.

Logged numbers here are PROVISIONAL: every checkpoint that can enter a top-N is re-evaluated by predict_baseline.py / predict_orbit.py and kept only if
its recomputed pooled F1 equals the logged one to within 0.05 pp (paper_verify.py).  Output dir: --out."""
import argparse, csv, glob, json, os
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OLD = Path("/marc-projects/hsi/CD-Models")
ORBIT = Path("/marc-projects/hsi/Dineth/ORBIT-Mamba/outputs/final")
LEG_TAG = {"whu": "whu_cd", "dsifn": "dsifn_cd", "sysu": "sysu_cd", "levir_plus": "levir_cd_test_as_val"}
ORBIT_DIR = {"whu": "whu", "dsifn": "dsifn", "sysu": "sysu", "levir_plus": "levir"}
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(REPO / "results/qualitative_paper")); ap.add_argument("--top", type=int, default=6)
a = ap.parse_args(); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
fam = {}
for r in csv.DictReader(open(REPO / "results/reports/experiment_completion_matrix.csv")):
    fam[r["model"]] = r["family"]
rows = []


def add(**k):
    base = dict(repo="", path="", architecture="", dataset="", seed="", val_F1="", test_F1="", test_BF1="", threshold="", params_M="", mtime="", source="", run="", notes="")
    base.update(k); rows.append(base)


# NEW_REPO: cdbench runs
inv = {r["path"]: r for r in csv.DictReader(open(REPO / "results/reports/all_checkpoint_inventory.csv"))}
for run in sorted(glob.glob(str(REPO / "experiments/*/*/*/run_*"))):
    run = Path(run); m, d = run.parts[-3], run.parts[-2]; ck = run / "checkpoints/best.pth"
    res = next((p for p in (run / "metrics/final_test.json", run / "metrics/final_validation.json") if p.exists()), None)
    h = run / "metrics/history.csv"
    if not (ck.exists() and res and h.exists()):
        continue
    hist = list(csv.DictReader(open(h)))
    if not hist:
        continue
    j = json.load(open(res)); iv = inv.get(str(ck), {})
    add(repo="NEW", path=str(ck), architecture=m, dataset=d, seed=iv.get("seed", ""), val_F1=max(float(x["val_f1"]) for x in hist), test_F1=j.get("f1"), test_BF1=j.get("bf1"),
        threshold=j.get("threshold"), params_M=(float(iv["params_total"]) / 1e6 if iv.get("params_total") else ""), mtime=iv.get("mtime", ""), source="current", run=str(run),
        notes="" if res.name == "final_test.json" else "LEVIR-CD+: validation tiles (no independent test)")
# OLD_REPO: legacy results/ checkpoints with recorded validation metrics
for d, t in LEG_TAG.items():
    for mv in sorted(glob.glob(str(OLD / f"results/*/{t}/metrics_val.json"))):
        dd = Path(mv).parent; m = dd.parts[-2]; ck = dd / "checkpoints/best_model.pth"
        if not ck.exists():
            continue
        v = json.load(open(mv)); te = dd / "metrics_test.json"; tj = json.load(open(te)) if te.exists() else {}
        add(repo="OLD", path=str(ck), architecture=m, dataset=d, val_F1=v.get("f1"), test_F1=tj.get("f1", ""), test_BF1="", threshold=v.get("threshold"), mtime=str(ck.stat().st_mtime),
            source="legacy", run=str(dd), notes="legacy BF1 definition differs; BF1 re-measured by recomputation only")
# ORBIT-Mamba final checkpoints (all seeds)
for d, o in ORBIT_DIR.items():
    for rd in sorted((ORBIT / o / "op02").glob("seed_*")):
        thr = json.load(open(rd / "threshold.json"))["threshold"]
        tm = next((json.load(open(rd / n)) for n in ("test_metrics.json", "val_metrics.json") if (rd / n).exists()), {}); tm = tm.get("metrics", tm)
        vm = json.load(open(rd / "val_metrics.json")); vm = vm.get("metrics", vm)
        add(repo="NEW(ORBIT)", path=str(rd / "checkpoints/best.pt"), architecture="ORBIT-Mamba", dataset=d, seed=rd.name.split("_")[1], val_F1=vm.get("f1"), test_F1=tm.get("f1"),
            test_BF1=tm.get("boundary_f1", tm.get("bf1")), threshold=thr, source="orbit_final", run=str(rd), notes="LEVIR-CD+: validation tiles" if d == "levir_plus" else "")
# Unresolved legacy checkpoints from the scan (per-model legacy repos): listed, flagged not usable for inference here
res_models = {(r["architecture"], r["dataset"]) for r in rows}
for p, r in inv.items():
    if r["origin"] == "historical" and r["role"] == "best" and not r["model_id"] and "/results/" not in p:
        add(repo="OLD", path=p, architecture="(unresolved)", dataset=r["dataset_tag"] or r["dataset"], mtime=r["mtime"], notes="no model id resolved by the scan; no verified inference path -> excluded")
cols = list(rows[0])
with open(OUT / "checkpoints_registry.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
print(f"registry: {len(rows)} rows -> {OUT/'checkpoints_registry.csv'}")

# provisional per-dataset ranking (competitors only; ORBIT family excluded)
rank = {}
for d in LEG_TAG:
    best = {}
    for r in rows:
        if r["dataset"] != d or r["architecture"] in ("ORBIT-Mamba", "(unresolved)") or r["test_F1"] in ("", None):
            continue
        k = r["architecture"]; tf = float(r["test_F1"])
        if k not in best or tf > float(best[k]["test_F1"]):
            best[k] = r
    order = sorted(best.values(), key=lambda r: (-float(r["test_F1"]), r["architecture"]))
    rank[d] = [{"architecture": r["architecture"], "source": r["source"], "logged_test_F1": float(r["test_F1"]), "val_F1": r["val_F1"], "threshold": r["threshold"], "checkpoint": r["path"], "family": fam.get(r["architecture"], "")}
               for r in order]
    print(d, [(x["architecture"], x["source"], round(x["logged_test_F1"], 4)) for x in rank[d][:10]])
json.dump(rank, open(OUT / "provisional_ranking.json", "w"), indent=1)
