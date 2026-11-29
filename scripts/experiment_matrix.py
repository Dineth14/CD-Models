#!/usr/bin/env python
"""Registered models x the four ORBIT datasets -> completion matrix, missing-run list and an executable command plan.

Reads only: the model registry, experiments/*/*/*/run_*, and process/log liveness.  Writes the three report files under results/reports/.
A cell is COMPLETED_AND_VERIFIED only when its final evaluation file exists, its sample count equals the expected split size, and the
evaluated checkpoint epoch equals the run's best validation epoch.
"""
from __future__ import annotations

import csv
import os
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from cdbench.registry import load_specs  # noqa: E402

DATASETS = ["dsifn", "sysu", "whu", "levir_plus"]
EXPECTED_N = {"dsifn": 48, "sysu": 4000, "whu": 762, "levir_plus": 5568}          # evaluated split size (test; LEVIR+ = validation)
EVAL_FILE = {"dsifn": "final_test.json", "sysu": "final_test.json", "whu": "final_test.json", "levir_plus": "final_validation.json"}
DATA_ENV = {"dsifn": "CDBENCH_DATA_DSIFN", "sysu": "CDBENCH_DATA_SYSU", "levir_plus": "CDBENCH_DATA_LEVIR_PLUS", "whu": "CDBENCH_DATA_WHU"}
LIVE_WINDOW_S = 15 * 60                                                             # a 'training' run whose log changed within this window is live


# Historical (legacy CD-Models) best checkpoints count as "done" for a NOT_STARTED cell (user decision 2026-11-08: models that already have an old
# checkpoint are not retrained). Dataset names are mapped conservatively; ambiguous legacy tags (levir, levir_val_as_test, wildfire*) are NOT mapped.
HIST_DS_MAP = {"dsifn": "dsifn", "sysu": "sysu", "levir_cd_test_as_val": "levir_plus", "whu_cd": "whu", "WHU": "whu", "whu": "whu"}
_HIST = None


def historical_best(model, ds):
    global _HIST
    if _HIST is None:
        _HIST = {}
        inv = REPO / "results" / "reports" / "all_checkpoint_inventory.csv"
        if inv.exists():
            for r in csv.DictReader(open(inv)):
                if r["origin"] == "historical" and r["role"] == "best" and r["model_id"] and r["load_status"].startswith("RESTRICTED_OK"):
                    d = HIST_DS_MAP.get(r["dataset"] or r["dataset_tag"])
                    if d:
                        _HIST.setdefault((r["model_id"], d), []).append(r["path"])
    return _HIST.get((model, ds), [])


def runs_of(model, ds):
    return sorted((REPO / "experiments").glob(f"*/{model}/{ds}/run_*"))


def hist(run):
    p = run / "metrics" / "history.csv"
    return list(csv.DictReader(open(p))) if p.exists() else []


def classify(model, ds, spec):
    if spec.status in ("SOURCE_UNVERIFIED", "NOT_IMPLEMENTED", "UNVERIFIED"):
        return "MODEL_UNVERIFIED", "", f"registry status {spec.status}"
    if spec.status == "ENV_BLOCKED":
        return "DEPENDENCY_BLOCKED", "", "registry status ENV_BLOCKED"
    if ds == "whu":
        root = os.environ.get("CDBENCH_DATA_WHU", "/marc-projects/hsi/Datasets/WHU-CD")
        if not os.access(os.path.join(root, "train", "A"), os.R_OK | os.X_OK):
            return "DATASET_BLOCKED", "", f"WHU-CD folder not readable ({root}); set CDBENCH_DATA_WHU"
    best = None
    for run in runs_of(model, ds):
        man = json.load(open(run / "run_manifest.json")) if (run / "run_manifest.json").exists() else {}
        st = man.get("status")
        H = hist(run)
        bf = max((float(h["val_f1"]) for h in H), default=None)
        be = max(H, key=lambda h: float(h["val_f1"]))["epoch"] if H else None
        ev = run / "metrics" / EVAL_FILE[ds]
        log = run / "logs" / "train.log"
        fresh = log.exists() and time.time() - log.stat().st_mtime < LIVE_WINDOW_S
        has_best = (run / "checkpoints" / "best.pth").exists()
        if ev.exists():
            e = json.load(open(ev))
            ok = e.get("n_samples") == EXPECTED_N[ds] and not e.get("truncated") and str(e.get("checkpoint_epoch")) == str(be)
            state = "COMPLETED_AND_VERIFIED" if ok else "REQUIRES_INVESTIGATION"
            note = f"F1 {e['f1']:.4f} on {e.get('result_split')} (n={e.get('n_samples')}, ckpt epoch {e.get('checkpoint_epoch')}, best epoch {be})"
        elif st == "early_stopped":
            state, note = ("EARLY_STOPPED_EVALUATION_PENDING" if has_best else "REQUIRES_INVESTIGATION"), f"stopped after epoch {len(H)}, best epoch {be} (val F1 {bf:.4f})"
        elif st in ("training", None) and fresh:
            state, note = "TRAINING", f"epoch {len(H)}, best {bf if bf is None else round(bf, 4)} at {be}"
        elif st == "completed":
            state, note = "CHECKPOINT_AVAILABLE", "completed without a verifiable final evaluation file"
        elif st in ("training", "interrupted", "failed", "test_failed"):
            state = "FAILED_RECOVERABLE"
            note = f"status {st}; " + (f"latest.pth at epoch {len(H)}, resumable" if (run / "checkpoints" / "latest.pth").exists() else "no resumable checkpoint")
        else:
            state, note = "REQUIRES_INVESTIGATION", f"status {st}"
        rank = ["COMPLETED_AND_VERIFIED", "EARLY_STOPPED_EVALUATION_PENDING", "TRAINING", "CHECKPOINT_AVAILABLE", "REQUIRES_INVESTIGATION", "FAILED_RECOVERABLE"]
        key = rank.index(state)
        if best is None or key < best[0]:
            best = (key, state, run.name, note)
    if best:
        return (best[1], best[2], best[3])
    hist_ck = historical_best(model, ds)
    if hist_ck:
        return ("HISTORICAL_CHECKPOINT", "", f"{len(hist_ck)} legacy best checkpoint(s) accepted, not retrained (model id inferred from keys); e.g. {hist_ck[0]}")
    return ("NOT_STARTED", "", "")


def main():
    specs = {n: s for n, s in load_specs().items() if s.status != "TEST_ONLY"}
    out = REPO / "results" / "reports"; out.mkdir(parents=True, exist_ok=True)
    rows, missing = [], []
    for name, s in sorted(specs.items(), key=lambda kv: (kv[1].family, kv[0])):
        for ds in DATASETS:
            st, run, note = classify(name, ds, s)
            rows.append(dict(model=name, family=s.family, registry_status=s.status, environment=s.environment, dataset=ds, cell_state=st, run=run, note=note))
            if st in ("NOT_STARTED", "FAILED_RECOVERABLE"):
                missing.append((name, s, ds, st, run, note))
    with open(out / "experiment_completion_matrix.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows, missing


BUILD_CHECK = REPO / "results" / "reports" / "model_build_check.csv"      # parameter counts from a CPU build of every READY model (no forward pass)
FAMILY_ORDER = {"cnn": 0, "transformer": 1, "mamba": 2, "edge_aware": 3, "foundation": 4}
DS_ORDER = {"dsifn": 0, "levir_plus": 1, "sysu": 2}


def observed_peak_gb(model):
    peaks = [float(h["peak_gpu_mem_mb"]) for run in (REPO / "experiments").glob(f"*/{model}/*/run_*") for h in hist(run) if h.get("peak_gpu_mem_mb")]
    return max(peaks) / 1024 if peaks else None


def params_m(model):
    if BUILD_CHECK.exists():
        for r in csv.DictReader(open(BUILD_CHECK)):
            if r["model"] == model and r["params_m"]:
                return float(r["params_m"])
    return None


def memory_need(model):
    """(need_gb, basis).  Observed peak allocated x1.3 + 1.5 GB (CUDA context + allocator cache), else a coarse parameter-count class."""
    pk = observed_peak_gb(model)
    if pk is not None:
        return round(pk * 1.3 + 1.5, 1), f"OBSERVED peak allocated {pk:.1f} GB in this repo's runs"
    pm = params_m(model)
    if pm is None:
        return 16.0, "UNVERIFIED default (no observation, parameter count unknown)"
    return (8.0 if pm < 20 else 14.0 if pm < 60 else 20.0), f"UNVERIFIED estimate from {pm:.1f}M parameters (no run observed yet)"


def write_plan(missing):
    out = REPO / "results" / "reports"
    specs = load_specs()
    jobs = []
    for name, s, ds, st, run, note in missing:
        need, basis = memory_need(name)
        resume = st == "FAILED_RECOVERABLE" and "resumable" in note
        run_dir = str(REPO / "experiments" / s.family / name / ds / run) if (resume and run) else ""
        fam = s.family
        # the experiments/<family> folder name is the registry family for existing runs; locate the real run directory instead of guessing
        if resume:
            hits = list((REPO / "experiments").glob(f"*/{name}/{ds}/{run}"))
            run_dir = str(hits[0]) if hits else ""
        prio = 3 if resume else (4 if fam != "foundation" else 5)
        out_dir = f"experiments/<family>/{name}/{ds}/run_<timestamp>/" if not resume else run_dir
        cmd = (f"python scripts/launch_training.py --model {name} --dataset {ds} --need-gb {need}" + (f" --resume {run_dir}" if resume else ""))
        jobs.append(dict(priority=prio, model=name, family=fam, dataset=ds, environment=s.environment, state=st,
                         action="RESUME" if resume else "TRAIN", gpu_requirement=f">= {need} GB free + 4 GB margin on one shared GPU (one of my training jobs per GPU)",
                         memory_class_basis=basis, checkpoint_initialization=("latest.pth of the interrupted run" if resume else "pretrained encoder per model config (pretrained/registry.yaml)" if fam in ("foundation", "mamba") else "per model config"),
                         command=cmd, expected_output_dir=out_dir))
    jobs.sort(key=lambda j: (j["priority"], FAMILY_ORDER.get(j["family"], 9), DS_ORDER.get(j["dataset"], 9), j["model"]))
    with open(out / "missing_training_runs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(jobs[0])); w.writeheader(); w.writerows(jobs)
    lines = ["#!/usr/bin/env bash",
             "# Generated by scripts/experiment_matrix.py -- one launch per line, in priority order (3 = recover interrupted, 4 = CNN/Transformer/Mamba/edge, 5 = foundation).",
             "# Each line starts a job ONLY if a GPU passes the safety checks (free memory, free memory with margin; no per-GPU job limit, no duplicate) and verifies the start.",
             "# launch_training.py exits 4 when no GPU is safe: this script then STOPS (no retry loop).  Run it in tmux; MAX_LAUNCH caps jobs per invocation.",
             "# Memory figures: 'OBSERVED' ones come from earlier runs here; 'UNVERIFIED' ones are coarse parameter-count estimates -- see missing_training_runs.csv.",
             "set -u", 'cd "$(dirname "$0")/../.."', "MAX_LAUNCH=${MAX_LAUNCH:-2}; launched=0",
             'PY=${CDBENCH_PY:-python}   # a Python that can import cdbench (e.g. the cdbench conda env)',
             'launch() { [ "$launched" -ge "$MAX_LAUNCH" ] && { echo "MAX_LAUNCH=$MAX_LAUNCH reached"; exit 0; }; "$PY" "$@"; rc=$?; '
             '[ $rc -eq 0 ] && launched=$((launched+1)); [ $rc -eq 4 ] && { echo "no safe GPU: stopping"; exit 4; }; return 0; }', ""]
    for j in jobs:
        lines.append(f"# [{j['priority']}] {j['model']} / {j['dataset']} ({j['action']}, {j['environment']}): {j['memory_class_basis']}")
        lines.append("launch " + j["command"].replace("python ", "", 1))
    (out / "training_command_plan.sh").write_text("\n".join(lines) + "\n")
    (out / "training_command_plan.sh").chmod(0o755)
    return jobs


if __name__ == "__main__":
    rows, missing = main()
    from collections import Counter
    print(Counter(r["cell_state"] for r in rows)); print(len(missing), "missing/recoverable cells")
    jobs = write_plan(missing)
    print(Counter((j["priority"], j["action"]) for j in jobs))
