#!/usr/bin/env python
"""Run the benchmark WORKER directly (same measurement code and protocol as `cdbench benchmark`: batch 1, 256x256, FP32, eager, 20 warm-up / 100 timed, 2 trials,
synthetic inputs) on a GPU that does NOT pass the idle policy, because the owner explicitly chose to measure there.  Every result is labelled
'foreign_process_present' and records GPU utilisation / foreign processes sampled before and after each trial.  Not part of the ranked, guarded protocol."""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PLAN = json.load(open(sys.argv[1])); OUT = Path(sys.argv[2]); GPU = sys.argv[3]; OUT.mkdir(parents=True, exist_ok=True)
ENV = {"cgnet": "cdbench", "bit_cd": "cdbench", "cd_lamba": "cdbench-mamba", "peftcd_sam2_lora": "cdbench-peftcd"}
PYB = {"cdbench": "/marc-home/dinethp/miniforge3/envs/cdbench/bin/python", "cdbench-mamba": "/marc-home/dinethp/miniforge3/envs/cdbench-mamba/bin/python", "cdbench-peftcd": "/var/tmp/hsi/envs/cdbench-peftcd/bin/python"}
def snap():
    q = subprocess.check_output(["nvidia-smi", "-i", GPU, "--query-gpu=utilization.gpu,memory.used,uuid", "--format=csv,noheader,nounits"], text=True).strip().split(", ")
    p = subprocess.run(["nvidia-smi", "-i", GPU, "--query-compute-apps=pid,used_memory", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return {"util_pct": float(q[0]), "mem_used_mib": float(q[1]), "uuid": q[2], "compute_apps": p}
for a in [x for x in PLAN if len(sys.argv) < 5 or x["model_name"] == sys.argv[4]]:
    for t in (0, 1):
        name = f"{a['label']}__fp32__bs1__latency__t{t}"
        job = {"mode": "latency", "model": a["model_name"], "precision": "fp32", "batch_size": 1, "trial": t, "dataset": a["dataset"], "device": "cuda:0", "warmup": 20, "iterations": 100, "seed": 0,
               "inputs": "synthetic", "checkpoint": a["checkpoint"], "checkpoint_sha256": a["checkpoint_sha256"], "profile_memory": True, "expected_uuid": snap()["uuid"],
               "allow_test_model": False, "allow_cpu_test": False, "input_size": [256, 256]}
        jp, rp = OUT / f"{name}.job.json", OUT / f"{name}.result.json"
        json.dump(job, open(jp, "w"), indent=1)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU, PYTHONPATH=str(ROOT / "src"), CDBENCH_NO_DISPATCH="1")
        before = snap(); t0 = time.time()
        p = subprocess.run(([PYB[ENV[a["model_name"]]], "/var/tmp/hsi/diag/worker_shim.py", str(jp), str(rp)] if ENV[a["model_name"]] == "cdbench-peftcd" else [PYB[ENV[a["model_name"]]], "-m", "cdbench.inference_benchmark.worker", str(jp), str(rp)]), env=env, cwd=ROOT, capture_output=True, text=True)
        after = snap()
        r = json.load(open(rp)) if rp.exists() else {"status": "NO_RESULT", "stderr": p.stderr[-1500:]}
        r["measurement_context"] = {"label": "foreign_process_present (owner-approved, outside the guarded protocol)", "before": before, "after": after, "wall_s": time.time() - t0}
        json.dump(r, open(rp, "w"), indent=1, default=str)
        print(name, r.get("status"), r.get("reason"), flush=True)
print("BENCH_DONE", flush=True)
