#!/usr/bin/env python
"""Drive predict_baseline.py over results/qualitative/baseline_candidates.csv in rank order until 5 usable baselines per dataset exist.

A model whose weights fail the strict load is recorded as FAILED and skipped (next-ranked model takes its place; nothing is substituted
silently).  Masks go to --out/<dataset>/<model>.npz.  Run inside tmux; resumable (existing .npz are kept)."""
import argparse, csv, json, os, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ENVBIN = {"cdbench": "/marc-home/dinethp/miniforge3/envs/cdbench/bin/python",
          "cdbench-mamba": "/marc-home/dinethp/miniforge3/envs/cdbench-mamba/bin/python",
          "cdbench-peftcd": "/var/tmp/hsi/envs/cdbench-peftcd/bin/python"}
DATA_ENV = {"whu": "CDBENCH_DATA_WHU", "dsifn": "CDBENCH_DATA_DSIFN", "sysu": "CDBENCH_DATA_SYSU", "levir_plus": "CDBENCH_DATA_LEVIR_PLUS"}
STAGED = Path("/var/tmp/hsi/datasets")

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/var/tmp/hsi/qual"); ap.add_argument("--datasets", nargs="+", default=["whu", "dsifn", "levir_plus", "sysu"])
ap.add_argument("--n", type=int, default=5); ap.add_argument("--max-rank", type=int, default=9)
a = ap.parse_args()

menv = {}
for r in csv.DictReader(open(REPO / "results/reports/experiment_completion_matrix.csv")):
    menv[r["model"]] = r["environment"]


def gpu():
    q = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
    return sorted((int(m), int(i)) for i, m in (l.split(",") for l in q.strip().splitlines()))[0][1]


status = {}
rows = list(csv.DictReader(open(REPO / "results/qualitative/baseline_candidates.csv")))
for ds in a.datasets:
    env = dict(os.environ, **{DATA_ENV[d]: str(STAGED / ("levir_plus" if d == "levir_plus" else d)) for d in DATA_ENV if (STAGED / d).exists()})
    got = 0
    for r in sorted((r for r in rows if r["dataset"] == ds), key=lambda r: int(r["rank"])):
        if got >= a.n or int(r["rank"]) > a.max_rank:
            break
        m, out = r["model"], Path(a.out) / ds
        if (out / f"{m}.npz").exists():
            got += 1; status[f"{ds}/{m}"] = "OK(existing)"; continue
        py = ENVBIN.get(menv.get(m, "cdbench"))
        if not py or not Path(py).exists():
            status[f"{ds}/{m}"] = f"SKIPPED env {menv.get(m)} unavailable"; continue
        cmd = [py, str(REPO / "scripts/qualitative/predict_baseline.py"), "--dataset", ds, "--model", m, "--source", r["source"],
               "--checkpoint", r["checkpoint"], "--threshold", r["threshold"], "--out", str(out), "--device", f"cuda:{gpu()}"]
        t0 = time.time()
        p = subprocess.run(cmd, env=env, cwd=REPO, capture_output=True, text=True)
        tail = (p.stdout + p.stderr).strip().splitlines()[-1:] or [""]
        ok = p.returncode == 0
        status[f"{ds}/{m}"] = ("OK " if ok else f"FAILED rc={p.returncode} ") + tail[0][:200]
        print(time.strftime("%H:%M:%S"), ds, m, r["source"], status[f"{ds}/{m}"], f"{time.time()-t0:.0f}s", flush=True)
        got += ok
    json.dump(status, open(Path(a.out) / "baseline_prediction_status.json", "w"), indent=1)
print("BASELINES_DONE", flush=True)
