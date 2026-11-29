#!/usr/bin/env python
"""Generate / import the cached binary predictions needed by the paper figures.

Layout:  <masks>/<dataset>/<source>/<model>.npz  (+ .verify.json)  for baselines, <masks>/<dataset>/orbit/orbit_mamba__seed_<s>.npz, gt.npz.
* --import-from DIR   symlink masks from an earlier cache (scripts/qualitative layout <DIR>/<dataset>/<model>.npz) when their source matches the
                      registry choice (same checkpoint family current/legacy).  Needed when the cache lives on another host's /var/tmp.
* default             run predict_baseline.py for every top-N (provisional, by logged TEST F1) checkpoint that has no cached mask.
Failed strict loads are logged to paper_predict_log.json and the model is dropped from the candidate list (never substituted)."""
import argparse, csv, json, os, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ENVBIN = {"cdbench": "/marc-home/dinethp/miniforge3/envs/cdbench/bin/python", "cdbench-mamba": "/marc-home/dinethp/miniforge3/envs/cdbench-mamba/bin/python",
          "cdbench-peftcd": "/var/tmp/hsi/envs/cdbench-peftcd/bin/python"}
DATA_ENV = {"whu": "CDBENCH_DATA_WHU", "dsifn": "CDBENCH_DATA_DSIFN", "sysu": "CDBENCH_DATA_SYSU", "levir_plus": "CDBENCH_DATA_LEVIR_PLUS"}
ap = argparse.ArgumentParser()
ap.add_argument("--masks", default="/var/tmp/hsi/qual_paper"); ap.add_argument("--out", default=str(REPO / "results/qualitative_paper"))
ap.add_argument("--import-from", default=None); ap.add_argument("--top", type=int, default=8); ap.add_argument("--datasets", nargs="+", default=["dsifn", "sysu", "whu", "levir_plus"])
ap.add_argument("--models", nargs="*", default=None, help="restrict to these architectures (debug)"); ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
MASKS, OUT = Path(a.masks), Path(a.out)
rank = json.load(open(OUT / "provisional_ranking.json"))
env_of = {r["model"]: r["environment"] for r in csv.DictReader(open(REPO / "results/reports/experiment_completion_matrix.csv"))}
log = {}
if a.import_from:
    src_of = {(r["dataset"], r["model"]): r["source"] for r in csv.DictReader(open(REPO / "results/qualitative/baseline_candidates.csv"))}
    n = 0
    for ds in a.datasets:
        for f in (Path(a.import_from) / ds).glob("*.npz"):
            m = f.stem
            if m.startswith(("gt", "orbit_mamba__seed")):
                dst = MASKS / ds / "orbit" / f.name if m.startswith("orbit") else MASKS / ds / f.name
            else:
                s = src_of.get((ds, m))
                if s is None:
                    continue
                dst = MASKS / ds / s / f.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            for ext in (f.name, f.stem + ".verify.json"):
                sp = f.parent / ext
                if sp.exists() and not (dst.parent / ext).exists():
                    (dst.parent / ext).symlink_to(sp); n += 1
    print("imported", n, "files")
    sys.exit(0)


def gpu():
    q = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
    return sorted((int(m), int(i)) for i, m in (l.split(",") for l in q.strip().splitlines()))[0][1]


for ds in a.datasets:
    env = dict(os.environ, **{DATA_ENV[d]: f"/var/tmp/hsi/datasets/{d}" for d in DATA_ENV})
    for c in rank[ds][: a.top]:
        m = c["architecture"]
        if a.models and m not in a.models:
            continue
        out = MASKS / ds / c["source"]
        if (out / f"{m}.npz").exists():
            continue
        py = ENVBIN.get(env_of.get(m, "cdbench"))
        if not py or not Path(py).exists():
            log[f"{ds}/{m}"] = f"SKIPPED: environment {env_of.get(m)} unavailable"; continue
        cmd = [py, str(REPO / "scripts/qualitative/predict_baseline.py"), "--dataset", ds, "--model", m, "--source", c["source"], "--checkpoint", c["checkpoint"],
               "--threshold", str(c["threshold"]), "--out", str(out), "--device", f"cuda:{gpu()}"]
        if a.dry_run:
            print(" ".join(cmd)); continue
        t0 = time.time(); p = subprocess.run(cmd, env=env, cwd=REPO, capture_output=True, text=True)
        tail = [l for l in (p.stdout + p.stderr).splitlines() if l.startswith(("OK", "STRICT", "Traceback")) or "Error" in l][-1:] or [""]
        log[f"{ds}/{m}/{c['source']}"] = ("OK " if p.returncode == 0 else f"FAILED rc={p.returncode} ") + tail[0][:300]
        print(time.strftime("%H:%M:%S"), ds, m, c["source"], log[f"{ds}/{m}/{c['source']}"][:120], f"{time.time()-t0:.0f}s", flush=True)
        json.dump(log, open(OUT / "paper_predict_log.json", "w"), indent=1)
json.dump(log, open(OUT / "paper_predict_log.json", "w"), indent=1)
print("PAPER_PREDICT_DONE", flush=True)
