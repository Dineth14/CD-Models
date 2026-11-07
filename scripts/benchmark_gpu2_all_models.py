#!/usr/bin/env python3
"""Benchmark every trained cd-models checkpoint on ONE shared GPU (default: physical GPU 2 of ada), reusing the verified `cdbench benchmark` machinery.

  python scripts/benchmark_gpu2_all_models.py --stage A        # PRELIMINARY: one representative checkpoint per architecture, 20 warm-up / 100 timed / 2 trials
  python scripts/benchmark_gpu2_all_models.py --stage B1       # FINAL_VALID protocol (50 / 200 / 3) for the representatives
  python scripts/benchmark_gpu2_all_models.py --stage B2       # same protocol for every remaining trained checkpoint
  python scripts/benchmark_gpu2_all_models.py --stage all [--wait-for-idle --max-wait-minutes 90]
  python scripts/benchmark_gpu2_all_models.py --postprocess SESSION_ID [--stage-label PRELIMINARY|FINAL_VALID]
  python scripts/benchmark_gpu2_all_models.py --plan-only       # write the candidate/skip plan and exit (no CUDA)

Only TRAINED checkpoints are measured: the candidate list is built from results/reports/all_checkpoint_inventory.json (role best, run finished, not
a duplicate, not actively written) and the load-verification journal; known-bad checkpoints are listed in skipped_models.csv with the reason.  The worker
loads each checkpoint with a restricted, STRICT state-dict load, so an incompatible checkpoint is skipped (never loaded loosely, never replaced by random weights).
The GPU is only used if it passes the strict idle policy of `cdbench benchmark` (no foreign process, stable idle, per-GPU flock); a busy GPU gives GPU_BUSY.
Nothing here terminates or signals another user's process.
"""
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results" / "inference_benchmarks" / "ada_gpu2"
DS_PREF = ["dsifn", "sysu", "levir_plus"]
BAD = {"ARCHITECTURE_MISMATCH", "METADATA_INCOMPLETE", "MISSING_DEPENDENCY", "CONVERSION_REQUIRED"}


def label_of(r):
    ds = r.get("dataset") or r.get("dataset_tag") or "unknown"
    return f"{r['model_id']}__{ds}__{'cur' if r['origin'] == 'current' else 'hist'}__{r['sha256'][:8]}"


def build_plan():
    inv = json.loads((ROOT / "results/reports/all_checkpoint_inventory.json").read_text())["records"]
    ver = {}
    jp = ROOT / "results/reports/checkpoint_load_verification.journal.jsonl"
    if jp.exists():
        for line in jp.read_text().splitlines():
            try:
                j = json.loads(line); ver[j["path"]] = j
            except Exception:
                pass
    run, skip = [], []
    for r in inv:
        if r["role"] != "best" or r["origin"] not in ("current", "historical"):
            continue
        base = {"path": r["path"], "model_id": r.get("model_id"), "origin": r["origin"]}
        why = None
        if r.get("actively_written"): why = "run still training (file may be changing)"
        elif r.get("duplicate_of"): why = f"byte-duplicate of {r['duplicate_of']}"
        elif not r.get("model_id"): why = "model identity not established (no registry match)"
        elif not r.get("sha256"): why = "sha256 missing"
        elif r["origin"] == "current" and not r.get("run_completed"): why = f"run status {r.get('run_status')} (not finished)"
        else:
            v = ver.get(r["path"])
            if v and v["checkpoint_status"] in BAD:
                why = f"{v['checkpoint_status']}: {v.get('error')}"
        if why:
            skip.append({**base, "reason": why}); continue
        v = ver.get(r["path"])
        run.append({"label": label_of(r), "model_name": r["model_id"], "dataset": r.get("dataset") if r["origin"] == "current" else None, "checkpoint": r["path"],
                    "checkpoint_sha256": r["sha256"], "artifact": {"origin": r["origin"], "training_dataset": r.get("dataset") or r.get("dataset_tag"),
                    "dataset_protocol": r.get("dataset_protocol") if r["origin"] == "current" else f"legacy:{r.get('dataset_tag')}", "run_id": r.get("run_id"),
                    "best_epoch": r.get("best_epoch"), "best_val_f1": r.get("best_val_f1"), "load_verification_cpu": (v or {}).get("checkpoint_status", "not yet verified"),
                    "size_mb": round(r["size_bytes"] / 1e6, 1)}})
    # representatives: one per unique architecture (registry model); prefer a current checkpoint, then dataset order
    by_model = defaultdict(list)
    for e in run:
        by_model[e["model_name"]].append(e)
    reps = []
    for m, es in sorted(by_model.items()):
        es.sort(key=lambda e: (e["artifact"]["origin"] != "current", DS_PREF.index(e["artifact"]["training_dataset"]) if e["artifact"]["training_dataset"] in DS_PREF else 9, e["label"]))
        reps.append(es[0])
    rep_labels = {e["label"] for e in reps}
    rest = [e for e in run if e["label"] not in rep_labels]
    return reps, rest, skip


def write_plan(reps, rest, skip):
    d = OUT / "plans"; d.mkdir(parents=True, exist_ok=True)
    for name, lst in (("stageA_B1_representatives", reps), ("stageB2_remaining", rest)):
        (d / f"{name}.json").write_text(json.dumps(lst, indent=1))
    with open(OUT / "skipped_models.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["path", "model_id", "origin", "reason"]); [w.writerow([s["path"], s["model_id"], s["origin"], s["reason"]]) for s in skip]
    return d


def run_stage(stage_name, plan_file, *, smoke, gpu, wait, max_wait, resume):
    from cdbench.inference_benchmark.runner import BenchConfig, run_inference_benchmark
    cfg = BenchConfig(artifacts_file=str(plan_file), gpu=str(gpu), batch_sizes=[1], precisions=["fp32"], warmup=20 if smoke else 50, iterations=100 if smoke else 200,
                      trials=2 if smoke else 3, seed=0, wait_for_idle=wait, max_wait_minutes=max_wait, monitor_interval_s=0.3, output_dir=str(OUT), smoke=smoke, resume=resume)
    res = run_inference_benchmark(cfg)
    print(f"[{stage_name}] session {res.get('session_dir')} status {res.get('status')} exit {res.get('exit_code')}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", choices=["A", "B1", "B2", "all"]); ap.add_argument("--gpu", default="2", help="physical/CUDA index of the GPU to use (output folder: ada_gpu<N>)"); ap.add_argument("--wait-for-idle", action="store_true")
    ap.add_argument("--max-wait-minutes", type=float, default=60.0); ap.add_argument("--resume"); ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--postprocess"); ap.add_argument("--stage-label", default="FINAL_VALID")
    a = ap.parse_args()
    global OUT
    OUT = ROOT / "results" / "inference_benchmarks" / f"ada_gpu{a.gpu}"          # the folder names the GPU that was actually used
    if a.postprocess:
        from cdbench.inference_benchmark.gpu2_postprocess import postprocess
        return postprocess(OUT / a.postprocess, a.stage_label, ROOT)
    reps, rest, skip = build_plan()
    d = write_plan(reps, rest, skip)
    print(f"candidates: {len(reps)} representative architectures, {len(rest)} further checkpoints, {len(skip)} skipped (see {OUT/'skipped_models.csv'})")
    if a.plan_only or not a.stage:
        return
    stages = {"A": [("A", d / "stageA_B1_representatives.json", True)], "B1": [("B1", d / "stageA_B1_representatives.json", False)],
              "B2": [("B2", d / "stageB2_remaining.json", False)],
              "all": [("A", d / "stageA_B1_representatives.json", True), ("B1", d / "stageA_B1_representatives.json", False), ("B2", d / "stageB2_remaining.json", False)]}[a.stage]
    for nm, pf, smoke in stages:
        res = run_stage(nm, pf, smoke=smoke, gpu=a.gpu, wait=a.wait_for_idle, max_wait=a.max_wait_minutes, resume=a.resume if len(stages) == 1 else None)
        if res.get("exit_code") not in (0, None):
            print(f"stopping: stage {nm} did not complete cleanly (exit {res.get('exit_code')}); completed trials are preserved; rerun with --resume {Path(res.get('session_dir') or '').name}")
            sys.exit(res["exit_code"])
        if res.get("session_dir"):
            from cdbench.inference_benchmark.gpu2_postprocess import postprocess
            postprocess(Path(res["session_dir"]), "PRELIMINARY" if smoke else "FINAL_VALID", ROOT)


if __name__ == "__main__":
    main()
