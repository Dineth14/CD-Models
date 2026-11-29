#!/usr/bin/env python
"""Aggregate per-run test (or validation if no test split) metrics into one table per dataset.
Uses the latest run per (model,dataset) that has final_test.json (else final_validation.json, labelled VAL)."""
import glob, json, os, collections, csv, sys
R = "experiments"; best = {}
for d in glob.glob(f"{R}/*/*/*/run_*"):
    fam, model, ds, run = d.split("/")[1:]
    for kind, fn in (("test", "final_test.json"), ("val", "final_validation.json")):
        p = f"{d}/metrics/{fn}"
        if os.path.exists(p):
            k = (ds, model)
            cand = (kind == "test", os.path.getmtime(p), p, fam, run, kind)
            if k not in best or cand[:2] > best[k][:2]: best[k] = cand
rows = collections.defaultdict(list)
for (ds, model), (_, _, p, fam, run, kind) in best.items():
    m = json.load(open(p))
    rows[ds].append((m["f1"], model, fam, kind, m, run))
out = []
for ds in sorted(rows):
    out.append(f"\n### {ds}\n\n| Model | Family | Split | F1 | IoU | Precision | Recall | OA | BF1 | Run |\n|---|---|---|---|---|---|---|---|---|---|")
    for f1, model, fam, kind, m, run in sorted(rows[ds], key=lambda r: -r[0]):
        out.append(f"| {model} | {fam} | {kind} | {m['f1']:.4f} | {m['iou']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['oa']:.4f} | {m.get('bf1',float('nan')):.4f} | {run} |")
txt = "\n".join(out); print(txt)
open("results/reports/test_results_by_dataset.md", "w").write(txt + "\n")
