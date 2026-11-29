#!/usr/bin/env python
"""WHU-CD test results of every model with a usable checkpoint (best validation F1 per model across current cdbench runs and legacy CD-Models
checkpoints) plus ORBIT-Mamba (all seeds).  Metrics are pooled over the 762 test images at each model's stored/recorded threshold;
BF1 = cdbench pooled Euclidean 2-px boundary F1.  Writes results/qualitative/whu_cd_results.{csv,md}."""
import csv, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qcommon import REPO, load_config, load_masks
from cdbench.metrics import MetricAccumulator

cfg = load_config(); MASKS = Path(cfg["paths"]["masks_dir"]) / "whu"; OUT = REPO / cfg["paths"]["out_dir"]
KEYS = ("f1", "iou", "precision", "recall", "oa", "bf1")
rows = []
for r in csv.DictReader(open(OUT / "baseline_candidates.csv")):
    if r["dataset"] != "whu":
        continue
    m = r["model"]; res = None
    if r["source"] == "current":
        p = Path(r["run"]) / "metrics" / "final_test.json"
        res = json.load(open(p)) if p.exists() else None
    if res is None and (MASKS / f"{m}.verify.json").exists():
        res = json.load(open(MASKS / f"{m}.verify.json"))
    if res is None:
        continue
    rows.append({"model": m, "source": r["source"], "val_f1": float(r["val_f1"]), "threshold": res.get("threshold", r["threshold"]), **{k: float(res[k]) for k in KEYS}})
# ORBIT-Mamba: pooled metrics recomputed from the saved final masks with the same metric code
st, G = load_masks(MASKS / "gt.npz")
for p in sorted(MASKS.glob("orbit_mamba__seed_*.npz")):
    s2, P = load_masks(p); gi = {x: i for i, x in enumerate(st)}; Gp = G[[gi[x] for x in s2]]     # align by image id (loaders order differently)
    acc = MetricAccumulator(threshold=0.5)
    for i in range(0, len(P), 64):
        acc.update(P[i:i + 64, None].astype(float), Gp[i:i + 64, None].astype(float))
    r = acc.compute(); seed = p.stem.split("seed_")[1]
    rows.append({"model": f"ORBIT-Mamba (seed {seed})", "source": "orbit_final", "val_f1": float("nan"), "threshold": float(np.load(p)["threshold"]), **{k: float(r[k]) for k in KEYS}})
rows.sort(key=lambda r: -r["f1"])
with open(OUT / "whu_cd_results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
md = ["# WHU-CD test results (762 test images, pooled; each model at its stored/recorded threshold)", "",
      "| Rank | Model | Source | Val F1 | Thr | F1 | IoU | Precision | Recall | OA | BF1 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for i, r in enumerate(rows, 1):
    v = "-" if r["val_f1"] != r["val_f1"] else f"{r['val_f1']:.4f}"
    md.append(f"| {i} | {r['model']} | {r['source']} | {v} | {r['threshold']:.3g} | " + " | ".join(f"{r[k]:.4f}" for k in KEYS) + " |")
(OUT / "whu_cd_results.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
