#!/usr/bin/env python
"""Launch ONE cdbench training (or resume) job on a shared GPU only if the safety checks pass, then verify that it really started.

Checks, in order: model READY and dataset not blocked; no duplicate (a live process or a freshly-written run for the same model+dataset);
a GPU with at least ``--need-gb`` + margin free memory.  There is NO per-GPU job limit by default (the owner removed the one-job-per-GPU rule);
``--max-own-per-gpu N`` restores a limit of N.  Free memory is re-read live, so each additional job must still fit with the margin.  Existing jobs are recognised by command line AND by GPU compute-process ownership, so jobs started
outside this script (another tmux window, a wrapper, ``python -m``) count too; jobs running on another host sharing the NFS cannot be seen.
GPUs with fewer external compute processes are preferred, and ``--require-exclusive`` refuses any GPU that carries another user's process.
A short per-GPU ``flock`` serialises concurrent launches from this script (cooperative only: other users and other launchers are not covered).
Never touches another user's process, never retries, never forces a GPU.  Exit: 0 started+verified, 3 refused (duplicate/blocked),
4 no safe GPU, 1 failed to start.

    python scripts/launch_training.py --model egrcnn --dataset dsifn --need-gb 8
    python scripts/launch_training.py --resume experiments/mamba/cd_lamba/dsifn/run_... --model cd_lamba --dataset dsifn --need-gb 14
"""
from __future__ import annotations

import argparse
import fcntl
import getpass
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from cdbench.inference_benchmark.models import env_python  # noqa: E402
from cdbench.registry import load_specs  # noqa: E402

STAGED = Path(os.environ.get("CDBENCH_STAGED_DATA", "/var/tmp/hsi/datasets"))     # local copies of the datasets (see scripts/stage_dataset.py)
LAUNCH_LOGS = Path(os.environ.get("CDBENCH_LAUNCH_LOGS", "/var/tmp/hsi/launch_logs"))
DATA_VAR = {"dsifn": "CDBENCH_DATA_DSIFN", "sysu": "CDBENCH_DATA_SYSU", "levir_plus": "CDBENCH_DATA_LEVIR_PLUS", "whu": "CDBENCH_DATA_WHU"}
LOCK_DIR = Path(os.environ.get("CDBENCH_GPU_LOCK_DIR", "/tmp/cdbench_gpu_locks"))
SESSION = "CDQ"
LIVE_WINDOW_S = 15 * 60


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def gpus():
    """{index: free MiB}"""
    out = sh(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"])
    return {int(i): (int(t) - int(u)) for i, u, t in (l.split(",") for l in out.strip().splitlines())}


JOB_RE = re.compile(r"^\S*python\S*\s+(?:-m\s+cdbench\S*|\S*cdbench)\s+(train|resume)\b")


def parse_jobs(ps_lines):
    """[(pid, args)] of cdbench train/resume jobs from ``ps -o pid=,ppid=,args=`` lines: the python process itself, once per job (its
    DataLoader workers share the command line and are dropped because their parent matches too)."""
    rows = [l.strip().split(None, 2) for l in ps_lines]
    match = {int(r[0]): (int(r[1]), r[2]) for r in rows if len(r) == 3 and JOB_RE.match(r[2])}
    return [(pid, args) for pid, (ppid, args) in match.items() if ppid not in match]


def my_jobs():
    return parse_jobs(sh(["ps", "-u", getpass.getuser(), "-o", "pid=,ppid=,args="]).splitlines())


def gpu_processes():
    """({gpu index: [(pid, owned_by_me)]}) for every compute process the driver lists, whoever launched it."""
    idx = {u.strip(): int(i) for i, u in (l.split(",") for l in sh(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"]).strip().splitlines())}
    mine = {int(l.split()[0]) for l in sh(["ps", "-u", getpass.getuser(), "-o", "pid="]).splitlines() if l.strip()}
    out = {g: [] for g in idx.values()}
    for l in sh(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"]).strip().splitlines():
        if "," in l:
            u, pid = (x.strip() for x in l.split(","))
            if u in idx and pid.isdigit():
                out[idx[u]].append((int(pid), int(pid) in mine))
    return out


def own_occupancy(jobs, procs):
    """{gpu: number of this user's training jobs on it}: the larger of (jobs by ``--device cuda:N``) and (distinct own compute processes
    that are not DataLoader children of a known job), so a job that is still loading and one started by any other route are both counted."""
    n = {g: 0 for g in procs}
    for _, args in jobs:
        m = re.search(r"--device cuda:(\d+)", args)
        if m and int(m.group(1)) in n:
            n[int(m.group(1))] += 1
    for g, plist in procs.items():
        n[g] = max(n[g], sum(1 for _, mine in plist if mine))
    return n


def choose_gpu(free_mib, own_jobs, external, need_gb, margin_gb=4.0, max_own=0, require_exclusive=False, only=None):
    """Pure selection rule.  Returns (gpu or None, {gpu: reason it was rejected}).  max_own=0 means no limit.  Prefers fewer of my jobs (spreads load),
    then fewer external processes, then more free memory."""
    cand, why = [], {}
    for g, f in sorted(free_mib.items()):
        if only is not None and g != only:
            why[g] = "not the requested GPU"
        elif max_own > 0 and own_jobs.get(g, 0) >= max_own:
            why[g] = f"already carries {own_jobs[g]} of my training job(s) (limit {max_own})"
        elif f / 1024 < need_gb + margin_gb:
            why[g] = f"free {f / 1024:.1f} GB < need {need_gb} + margin {margin_gb}"
        elif require_exclusive and external.get(g, 0):
            why[g] = f"{external[g]} external compute process(es) present and --require-exclusive set"
        else:
            cand.append((own_jobs.get(g, 0), external.get(g, 0), -f, g))
    return (min(cand)[3] if cand else None), why


def duplicate(model, ds, resume_run):
    for pid, a in my_jobs():
        if f"--model {model} " in a + " " and f"--dataset {ds} " in a + " ":
            return f"live process {pid}: {a[-110:]}"
        if resume_run and str(Path(resume_run).resolve()) in a:
            return f"live resume process {pid}"
    for run in (REPO / "experiments").glob(f"*/{model}/{ds}/run_*"):
        log = run / "logs" / "train.log"
        if json.load(open(run / "run_manifest.json")).get("status") == "training" and log.exists() and time.time() - log.stat().st_mtime < LIVE_WINDOW_S and \
                not (resume_run and run.resolve() == Path(resume_run).resolve()):
            return f"run {run.name} is writing logs (possibly on another host)"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True); ap.add_argument("--dataset", required=True)
    ap.add_argument("--need-gb", type=float, required=True, help="memory this job needs (observed or estimated; the plan file says which)")
    ap.add_argument("--margin-gb", type=float, default=4.0); ap.add_argument("--max-own-per-gpu", type=int, default=0, help="0 (default) = no limit on my jobs per GPU; N > 0 refuses a GPU that already carries N of them")
    ap.add_argument("--require-exclusive", action="store_true", help="refuse GPUs that carry any other user's compute process")
    ap.add_argument("--resume", metavar="RUN_DIR"); ap.add_argument("--gpu", type=int); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    spec = load_specs().get(a.model)
    if spec is None or spec.status != "READY":
        print(json.dumps({"status": "REFUSED", "reason": f"model {a.model} is not READY ({getattr(spec, 'status', 'unknown')})"})); return 3
    if a.dataset == "whu":
        wroot = Path(os.environ.get("CDBENCH_DATA_WHU") or STAGED / "whu")
        if not os.access(wroot / "train" / "A", os.R_OK | os.X_OK):
            print(json.dumps({"status": "REFUSED", "reason": f"dataset whu is BLOCKED (not readable: {wroot}; stage it or set CDBENCH_DATA_WHU)"})); return 3
    dup = duplicate(a.model, a.dataset, a.resume)
    if dup:
        print(json.dumps({"status": "REFUSED_DUPLICATE", "reason": dup})); return 3

    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    free, jobs, procs = gpus(), my_jobs(), gpu_processes()
    own = own_occupancy(jobs, procs)
    external = {g: sum(1 for _, mine in pl if not mine) for g, pl in procs.items()}
    g, why = choose_gpu(free, own, external, a.need_gb, a.margin_gb, a.max_own_per_gpu, a.require_exclusive, a.gpu)
    if g is None:
        print(json.dumps({"status": "NO_SAFE_GPU", "free_mib": free, "own_jobs": own, "external_compute_processes": external,
                          "rejected": why, "need_gb": a.need_gb, "margin_gb": a.margin_gb})); return 4
    f = free[g]
    lock = open(LOCK_DIR / f"launch_gpu{g}.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)                         # serialise launches from this script on this GPU; released when we exit
    if gpus()[g] / 1024 < a.need_gb + a.margin_gb or (a.max_own_per_gpu > 0 and own_occupancy(my_jobs(), gpu_processes()).get(g, 0) >= a.max_own_per_gpu):   # re-check under the lock
        print(json.dumps({"status": "NO_SAFE_GPU", "reason": "GPU memory or my own job count changed while taking the lock"})); return 4

    py = env_python(spec.environment)
    if py is None:
        print(json.dumps({"status": "REFUSED", "reason": f"conda environment {spec.environment!r} not found"})); return 3
    base = f"{shlex.quote(str(Path(py).parent / 'cdbench'))} " + (f"resume --run {shlex.quote(str(Path(a.resume).resolve()))} " if a.resume else
            f"train --model {a.model} --dataset {a.dataset} --protocol orbit_v1 ") + f"--device cuda:{g}"
    env = {}
    for ds, var in DATA_VAR.items():
        if (STAGED / ds).exists():
            env[var] = str(STAGED / ds)
    tag = f"{a.model}_{a.dataset}_{'resume' if a.resume else 'train'}"
    logdir = LAUNCH_LOGS; logdir.mkdir(parents=True, exist_ok=True)
    logf = logdir / f"{tag}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    cmd = f"cd {REPO} && " + " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items()) + f" {base} 2>&1 | tee {shlex.quote(str(logf))}"
    plan = {"model": a.model, "dataset": a.dataset, "gpu": g, "free_mib_before": f, "external_compute_processes": external.get(g, 0), "command": cmd, "stdout_log": str(logf), "staged_data": env}
    if a.dry_run:
        print(json.dumps({"status": "DRY_RUN", **plan})); return 0

    before = {p for p in (REPO / "experiments").glob(f"*/{a.model}/{a.dataset}/run_*")}
    if subprocess.run(["tmux", "has-session", "-t", SESSION], capture_output=True).returncode != 0:
        subprocess.run(["tmux", "new-session", "-d", "-s", SESSION, "-n", "idle"], check=True)
    subprocess.run(["tmux", "new-window", "-t", SESSION, "-n", tag[:30], cmd], check=True)
    deadline, pid, run = time.time() + 240, None, None
    while time.time() < deadline and not (pid and (run or a.resume)):
        time.sleep(3)
        pid = next((p for p, args in my_jobs() if f"--device cuda:{g}" in args and (a.resume and str(Path(a.resume).resolve()) in args or
                                                                                    not a.resume and f"--model {a.model} --dataset {a.dataset} " in args + " ")), None)
        new = set((REPO / "experiments").glob(f"*/{a.model}/{a.dataset}/run_*")) - before
        run = sorted(new)[-1] if new else None
    if not pid:
        tail = logf.read_text()[-600:] if logf.exists() else ""
        print(json.dumps({"status": "FAILED_TO_START", **plan, "stdout_tail": tail})); return 1
    print(json.dumps({"status": "LAUNCHED_VERIFIED", **plan, "pid": pid, "tmux": f"{SESSION}:{tag[:30]}", "run_dir": str(run or a.resume)})); return 0


if __name__ == "__main__":
    sys.exit(main())
