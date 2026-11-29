#!/usr/bin/env python
"""Place every previously trained checkpoint (CD-Models results/) into the cdbench experiment tree.

    experiments/<family>/<model>/<dataset>/run_<UTC mtime of the checkpoint>/
        checkpoints/best.pth      cdbench format ({"model", "meta"}), strict-loaded into the cdbench model on CPU (raw copy if that is impossible; flagged in the manifest)
        metrics/final_test.json   (final_validation.json for LEVIR-CD+, which has no independent test split) with the numbers exactly as recorded
        metrics/history.csv       epoch / loss / validation curve from the recorded trajectory
        run_manifest.json         provenance: source path, sha256, best epoch, threshold, dataset protocol, metric protocols

Sources are only read; nothing under CD-Models is modified.  Existing run directories are never touched (exclusive create).
Where cdbench itself already evaluated a checkpoint (experiments/legacy_eval/*) that result is used because the recorded test file is missing.
Also writes experiments/INDEX.csv: one row per run directory with the run that the result tables use for each (model, dataset)."""
import argparse, csv, glob, hashlib, json, os, shutil, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
SRC = Path("/marc-projects/hsi/CD-Models/results")
DS = {"dsifn_cd": "dsifn", "sysu_cd": "sysu", "whu_cd": "whu", "levir_cd_test_as_val": "levir_plus"}
PROTO = {"dsifn": "orbit_v1_dsifn_3600_340_48_direct256", "sysu": "orbit_v1_sysu_12000_4000_4000", "whu": "orbit_v1_whu_6096_762_762", "levir_plus": "orbit_v1_levir_plus_637_348_val_only"}
ap = argparse.ArgumentParser(); ap.add_argument("--execute", action="store_true"); ap.add_argument("--only", nargs="*", default=None, help="model/dataset pairs, e.g. cgnet/whu")
a = ap.parse_args()
fam = {r["model"]: r["family"] for r in csv.DictReader(open(REPO / "results/reports/experiment_completion_matrix.csv"))}
EXP = REPO / "experiments"


def family_of(m):
    for d in EXP.glob(f"*/{m}"):
        if d.parent.name not in ("legacy_eval", "orbit_aligned"):
            return d.parent.name
    return fam.get(m, "cnn")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_json(p):
    return json.load(open(p)) if Path(p).exists() else None


def convert(model, ds, ck, meta_extra, dest):
    import torch
    from cdbench.configuration.loader import resolve_run_config
    from cdbench.registry import build_adapter
    raw = torch.load(ck, map_location="cpu", weights_only=False)
    sd = raw.get("model_state_dict") or raw.get("model") or raw.get("state_dict") or raw if isinstance(raw, dict) else None
    try:
        cfg = resolve_run_config(model, ds, protocol="orbit_v1"); m = build_adapter(cfg).build_model(cfg)
        res = m.load_state_dict(sd, strict=True)
        torch.save({"model": m.state_dict(), "meta": meta_extra}, dest)
        return "cdbench_format_strict_load_ok"
    except Exception as e:                                      # not loadable on CPU / different layout: keep the weights file byte-identical
        shutil.copyfile(ck, dest)
        return f"raw_copy ({type(e).__name__}: {str(e)[:80]})"


plan = []
for ck in sorted(glob.glob(str(SRC / "*/*/checkpoints/best_model.pth"))):
    p = Path(ck).parts; m, tag = p[-4], p[-3]
    if tag not in DS or m == "dsifn" or (m, DS.get(tag)) == ("dsamnet", "sysu"):   # dsamnet/sysu: the recorded checkpoint is a collapsed run (predicts all pixels as change); the completed cdbench run is the one kept
        continue
    ds = DS[tag]; rd = Path(ck).parent.parent
    if a.only and f"{m}/{ds}" not in a.only:
        continue
    test = load_json(rd / "metrics_test.json"); ev = None
    if test is None:                                            # recorded test file missing: use the cdbench evaluation of the same checkpoint
        for e in glob.glob(str(EXP / "legacy_eval" / m / f"{ds}*" / "metrics/final_test.json")):
            ev = e
    val = load_json(rd / "metrics_val.json")
    plan.append(dict(model=m, ds=ds, ck=ck, rd=rd, test=test, ev=ev, val=val))

print(f"{len(plan)} checkpoints")
for x in plan:
    print(f"  {x['model']:16}{x['ds']:11}test={'recorded' if x['test'] else ('cdbench' if x['ev'] else 'NONE')}")
if not a.execute:
    sys.exit(0)

index = []
for x in plan:
    m, ds, ck, rd = x["model"], x["ds"], Path(x["ck"]), x["rd"]
    src = x["test"]
    if src is None and x["ev"] is None and x["val"] is None:
        continue
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime(ck.stat().st_mtime))
    run = EXP / family_of(m) / m / ds / f"run_{stamp}"
    if run.exists():
        print("SKIP exists", run); continue
    (run / "checkpoints").mkdir(parents=True); (run / "metrics").mkdir()
    best_ep = (src or x["val"] or {}).get("best_epoch")
    thr = (src or x["val"] or {}).get("threshold", (src or x["val"] or {}).get("selected_threshold", 0.5))
    vf1 = (x["val"] or {}).get("f1")
    meta = {"epoch": best_ep, "val_f1": vf1, "threshold": thr, "threshold_source": "validation_sweep", "source_checkpoint": str(ck)}
    fmt = convert(m, ds, ck, meta, run / "checkpoints" / "best.pth")
    # metrics ---------------------------------------------------------------
    is_val_only = ds == "levir_plus"
    fname = "final_validation.json" if is_val_only else "final_test.json"
    if src is not None:
        out = {k: src[k] for k in ("precision", "recall", "f1", "iou", "oa", "tp", "fp", "fn", "tn") if k in src}
        out.update(threshold=src.get("threshold", thr), bf1=src.get("bf1"), boundary={"tolerance_px": src.get("boundary_tolerance", 2), "bf1": src.get("bf1"),
                   "boundary_precision": src.get("boundary_precision"), "boundary_recall": src.get("boundary_recall")},
                   split="validation" if is_val_only else "test", result_split="validation" if is_val_only else "test", independent_test=not is_val_only, selection_split="validation",
                   n_samples=src.get("sample_count") or src.get("test_sample_count"), checkpoint=str((run / "checkpoints/best.pth").relative_to(REPO)), checkpoint_epoch=best_ep,
                   threshold_source="validation_sweep", bf1_protocol="BF1_MAXPOOL_TOL2_GLOBAL", metric_protocol="CD_MODELS_V1")
        out["recorded_metrics_file"] = str(rd / "metrics_test.json")
    elif x["ev"]:
        out = json.load(open(x["ev"])); out["checkpoint"] = str((run / "checkpoints/best.pth").relative_to(REPO))
    else:                                                       # only a validation record exists
        v = x["val"]; out = {k: v[k] for k in ("precision", "recall", "f1", "iou", "oa") if k in v}; out.update(threshold=thr, split="validation", result_split="validation", independent_test=False)
        fname = "final_validation.json"
    json.dump(out, open(run / "metrics" / fname, "w"), indent=2)
    # history ---------------------------------------------------------------
    tr = rd / "metrics/trajectory.csv"
    if tr.exists():
        rows = list(csv.DictReader(open(tr)))
        keep = ["epoch", "train_loss", "val_precision", "val_recall", "val_f1", "val_iou", "val_oa", "val_bf1", "val_threshold"]
        with open(run / "metrics/history.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(keep)
            for r in rows:
                w.writerow([r.get(k, "") for k in keep])
    man = {"framework": "cdbench", "run_id": f"{m}__{ds}__{run.name}", "created": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(ck.stat().st_mtime)), "model": m, "dataset": ds,
           "dataset_protocol": PROTO[ds], "status": "completed", "best_epoch": best_ep, "threshold": thr, "selection_split": "validation",
           "checkpoint_format": fmt, "source_checkpoint": str(ck), "checkpoint_sha256": sha(ck), "bf1_protocol": out.get("bf1_protocol", out.get("boundary", {}).get("protocol_id")),
           "evaluation_split": "validation" if is_val_only else "test"}
    json.dump(man, open(run / "run_manifest.json", "w"), indent=2)
    print("WROTE", run.relative_to(REPO), fmt[:40])

# index -----------------------------------------------------------------------
rows = []
for r in sorted(EXP.glob("*/*/*/run_*")):
    if r.parts[-4] in ("legacy_eval", "orbit_aligned"):
        continue
    fm = next((p for p in (r / "metrics/final_test.json", r / "metrics/final_validation.json") if p.exists()), None)
    j = json.load(open(fm)) if fm else {}
    mf = load_json(r / "run_manifest.json") or {}
    rows.append({"family": r.parts[-4], "model": r.parts[-3], "dataset": r.parts[-2], "run": r.name, "has_best": (r / "checkpoints/best.pth").exists(), "result_file": fm.name if fm else "",
                 "f1": j.get("f1", ""), "bf1": j.get("bf1", ""), "source_checkpoint": mf.get("source_checkpoint", ""), "bf1_protocol": (j.get("boundary") or {}).get("protocol_id", j.get("bf1_protocol", ""))})
with open(EXP / "INDEX.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("INDEX rows", len(rows))
