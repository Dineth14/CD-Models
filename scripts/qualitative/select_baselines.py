#!/usr/bin/env python
"""Pick the five baselines per dataset for the ORBIT-Mamba qualitative figures.

Predeclared rule (validation only, never test): for every (model, dataset) take the candidate with the highest validation F1, from
  * current cdbench runs   (history.csv best val_f1; threshold stored with the checkpoint, verified by final_test/final_validation.json), and
  * legacy CD-Models runs  (results/<model>/<dataset>/metrics_val.json; threshold recorded there, checkpoint best_model.pth),
then keep the five strongest distinct models.  Output: results/qualitative/baseline_candidates.csv and baseline_selection.json.
"""
import csv, json, glob, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LEGACY = Path("/marc-projects/hsi/CD-Models/results")
LEG_DS = {"whu": "whu_cd", "dsifn": "dsifn_cd", "sysu": "sysu_cd", "levir_plus": "levir_cd_test_as_val"}
EXCLUDE = {"orbit_mamba"}
N_BASE = 5


def current_candidates():
    for run in sorted(glob.glob(str(REPO / "experiments/*/*/*/run_*"))):
        run = Path(run)
        model, ds = run.parts[-3], run.parts[-2]
        best = run / "checkpoints" / "best.pth"
        hist = run / "metrics" / "history.csv"
        res = next((p for p in (run / "metrics" / "final_test.json", run / "metrics" / "final_validation.json") if p.exists()), None)
        if not (best.exists() and hist.exists() and res):
            continue
        rows = list(csv.DictReader(open(hist)))
        if not rows:
            continue
        val = max(float(r["val_f1"]) for r in rows)
        thr = json.load(open(res)).get("threshold")
        yield dict(model=model, dataset=ds, source="current", run=str(run), checkpoint=str(best), val_f1=val, threshold=thr,
                   family=run.parts[-4])


def legacy_candidates():
    for ds, tag in LEG_DS.items():
        for mdir in sorted(LEGACY.glob(f"*/{tag}")):
            model = mdir.parent.name
            mv, ck = mdir / "metrics_val.json", mdir / "checkpoints" / "best_model.pth"
            if not (mv.exists() and ck.exists()):
                continue
            d = json.load(open(mv))
            if d.get("f1") is None or d.get("threshold") is None:
                continue
            yield dict(model=model, dataset=ds, source="legacy", run=str(mdir), checkpoint=str(ck), val_f1=float(d["f1"]),
                       threshold=float(d["threshold"]), family="legacy", legacy_epoch=d.get("best_epoch"))


def main():
    cands = list(current_candidates()) + list(legacy_candidates())
    best = {}
    for c in cands:
        if c["model"] in EXCLUDE:
            continue
        k = (c["model"], c["dataset"])
        if k not in best or c["val_f1"] > best[k]["val_f1"]:
            best[k] = c
    out = REPO / "results/qualitative"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["dataset", "model", "source", "val_f1", "threshold", "family", "legacy_epoch", "run", "checkpoint"]
    sel = {}
    with open(out / "baseline_candidates.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols + ["rank", "selected"], extrasaction="ignore")
        w.writeheader()
        for ds in LEG_DS:
            rows = sorted((c for (m, d), c in best.items() if d == ds), key=lambda c: (-c["val_f1"], c["model"]))
            sel[ds] = rows[:N_BASE]
            for i, c in enumerate(rows, 1):
                w.writerow({**c, "rank": i, "selected": i <= N_BASE})
    json.dump({"rule": "highest validation F1 per (model, dataset) across current and legacy candidates; top 5 distinct models",
               "selection": {d: [{k: c[k] for k in ("model", "source", "val_f1", "threshold", "checkpoint")} for c in v] for d, v in sel.items()}},
              open(out / "baseline_selection.json", "w"), indent=1)
    for ds, v in sel.items():
        print(ds, [(c["model"], c["source"], round(c["val_f1"], 4)) for c in v])


if __name__ == "__main__":
    main()
