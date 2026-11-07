"""Session orchestration for ``cdbench benchmark`` (inference speed / memory).

The orchestrator never initialises CUDA.  It selects and locks an idle GPU, then for every (trial, precision, batch size, model)
launches one isolated worker process (in the model's own conda env, pinned to the chosen GPU by UUID) while a monitor thread
samples the GPU.  A trial in which another workload appeared during measurement is stored as CONTAMINATED (diagnostics kept) and
never reaches the summary.  If the GPU is busy the session exits cleanly with GPU_BUSY and nothing is started.
"""
from __future__ import annotations

import json
import os
import platform
import random
import signal
import socket
import subprocess
import sys
import time
import uuid as uuidlib
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path

from cdbench.utils.io import read_json, write_json
from cdbench.utils.paths import repo_root

from . import models as M
from .gpu import GpuGone, VisibleGpu, get_provider, resolve_visible_devices
from .guard import (GPU_BUSY, GpuBusyError, GpuMonitor, IdlePolicy, RealClock, evaluate_snapshot, select_idle_gpu)
from .worker import ERROR, OOM, SKIPPED, UNSUPPORTED, VALID

CONTAMINATED = "CONTAMINATED"
INTERRUPTED = "INTERRUPTED"
EXIT_OK, EXIT_ERROR, EXIT_BUSY, EXIT_INCOMPLETE, EXIT_INTERRUPTED = 0, 1, 4, 5, 130
#: outcomes that are properties of the (model, precision, batch size), not of the moment: never retried
TERMINAL = {SKIPPED, OOM, ERROR, *UNSUPPORTED.values()}
PRECISIONS = ("fp32", "fp16", "bf16")


@dataclass
class BenchConfig:
    models: list | None = None
    all_ready: bool = False
    gpu: str = "auto"
    batch_sizes: list = field(default_factory=lambda: [1])
    precisions: list = field(default_factory=lambda: ["fp32"])
    warmup: int = 50
    iterations: int = 200
    trials: int = 3
    seed: int = 0
    wait_for_idle: bool = False
    idle_stability: float = 60.0
    poll_interval: float = 30.0
    max_wait_minutes: float = 120.0
    profile_memory: bool = True
    profile_flops: bool = False
    end_to_end: bool = False
    output_dir: str | None = None
    dry_run: bool = False
    resume: str | None = None
    dataset: str = M.DEFAULT_DATASET
    inputs: str = "synthetic"
    checkpoint: str = "auto"                 # auto | none | PATH (single model)
    cooldown_s: float = 5.0
    worker_poll_s: float = 0.5
    monitor_interval_s: float = 1.0
    max_retries: int = 2
    worker_timeout_min: float = 120.0
    smoke: bool = False                      # relaxes the protocol minimums; the session is labelled and never ranked
    allow_test_model: bool = False           # tests only
    allow_cpu_test: bool = False             # tests only
    lock_dir: str | None = None
    artifacts_file: str | None = None        # JSON list of per-artifact candidates (label, model_name, dataset, checkpoint, sha256, python); replaces model discovery

    def validate(self) -> list[str]:
        problems = []
        for p in self.precisions:
            if p not in PRECISIONS:
                problems.append(f"unknown precision {p!r} (choose from {PRECISIONS})")
        if any(b < 1 for b in self.batch_sizes):
            problems.append("batch sizes must be >= 1")
        if self.inputs not in ("synthetic", "real"):
            problems.append("--inputs must be synthetic or real")
        if not self.smoke:
            if self.warmup < 50:
                problems.append("protocol requires >= 50 warm-up forwards (use --smoke for a labelled short run)")
            if self.iterations < 200:
                problems.append("protocol requires >= 200 timed forwards (use --smoke for a labelled short run)")
            if self.trials < 3:
                problems.append("protocol requires >= 3 independent trials (use --smoke for a labelled short run)")
        return problems

    @property
    def meets_protocol(self) -> bool:
        return not self.smoke and not self.validate()


def policy_from(cfg: BenchConfig) -> IdlePolicy:
    return IdlePolicy(stability_s=cfg.idle_stability, poll_interval_s=cfg.poll_interval, max_wait_min=cfg.max_wait_minutes,
                      sample_interval_s=cfg.monitor_interval_s)


# ------------------------------------------------------------------ worker process handle
class _StopSession(Exception):
    """Internal: leave the plan loop but still write the partial reports."""


class PopenWorker:
    """A running worker.  ``cancel`` asks it to stop at the next loop boundary (SIGUSR1); terminate/kill are the escalation."""

    def __init__(self, python: str, job_path: Path, result_path: Path, log_path: Path, env: dict, cwd: Path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(log_path, "ab")
        self.p = subprocess.Popen([python, "-m", "cdbench.inference_benchmark.worker", str(job_path), str(result_path)],
                                  stdout=self._log, stderr=subprocess.STDOUT, env=env, cwd=str(cwd), start_new_session=True)
        self.pid = self.p.pid

    def poll(self): return self.p.poll()

    def cancel(self): self._signal(signal.SIGUSR1)

    def terminate(self): self._signal(signal.SIGTERM)

    def kill(self): self._signal(signal.SIGKILL)

    def _signal(self, sig):
        try:
            os.kill(self.pid, sig)
        except ProcessLookupError:
            pass

    def close(self):
        try:
            self._log.close()
        except OSError:
            pass


def spawn_worker(python, job_path, result_path, log_path, env, cwd):
    return PopenWorker(python, job_path, result_path, log_path, env, cwd)


# ------------------------------------------------------------------ session context
@dataclass
class Session:
    cfg: BenchConfig
    dir: Path
    id: str
    provider: object
    gpu: VisibleGpu
    policy: IdlePolicy
    spawn: object
    clock: object
    log: object
    ck_cache: dict = field(default_factory=dict)          # checkpoint sha256 cache
    ck_paths: dict = field(default_factory=dict)          # (model, dataset) -> newest completed best.pth (None if untrained)
    terminal: dict = field(default_factory=dict)         # (model, precision, batch) -> status ; (model,) -> SKIPPED
    phase_dir: Path | None = None

    @property
    def trials_dir(self) -> Path: return self.dir / "trials"


def new_session_id() -> str:
    return f"ib_{datetime.now():%Y%m%d_%H%M%S}_{uuidlib.uuid4().hex[:4]}"


def _write_session(dir_: Path, **fields) -> None:
    p = dir_ / "session.json"
    cur = read_json(p) if p.exists() else {}
    cur.update(fields)
    write_json(p, cur)


def _trial_files(dir_: Path) -> list[dict]:
    out = []
    for f in sorted((dir_ / "trials").glob("*.json")) if (dir_ / "trials").exists() else []:
        try:
            out.append(read_json(f))
        except Exception:
            continue
    return out


# ------------------------------------------------------------------ plan
def build_plan(cfg: BenchConfig, models: list[str]) -> list[dict]:
    """Ordered work items.  Model order is shuffled per (trial, precision, batch) with a recorded seed, so no model is always
    measured first (thermal / clock-state bias is spread, not concentrated)."""
    plan: list[dict] = []
    if cfg.profile_flops:
        plan += [{"mode": "flops", "model": m, "precision": "fp32", "batch_size": 1, "trial": 0} for m in models]
    for trial in range(cfg.trials):
        for prec in cfg.precisions:
            for B in cfg.batch_sizes:
                order = list(models)
                random.Random(f"{cfg.seed}/{trial}/{prec}/{B}").shuffle(order)
                plan += [{"mode": "latency", "model": m, "precision": prec, "batch_size": B, "trial": trial} for m in order]
        if cfg.end_to_end:
            for prec in cfg.precisions:
                order = list(models)
                random.Random(f"{cfg.seed}/{trial}/{prec}/e2e").shuffle(order)
                plan += [{"mode": "e2e", "model": m, "precision": prec, "batch_size": 1, "trial": trial} for m in order]
    return plan


def item_key(it: dict) -> str:
    return f"{it['model']}__{it['precision']}__bs{it['batch_size']}__{it['mode']}__t{it['trial']}"


def gpu_candidates(provider, gpu_arg: str, cvd: str | None) -> list[VisibleGpu]:
    visible = resolve_visible_devices(provider.gpus(), cvd)
    if not visible:
        raise RuntimeError("no GPUs visible (CUDA_VISIBLE_DEVICES empty or no NVIDIA device)")
    if gpu_arg == "auto":
        return visible
    if not gpu_arg.isdigit():
        raise ValueError("--gpu must be 'auto' or a CUDA device index")
    pick = [g for g in visible if g.cuda_index == int(gpu_arg)]
    if not pick:
        raise ValueError(f"--gpu {gpu_arg}: not among the visible devices {[g.cuda_index for g in visible]}")
    return pick


# ------------------------------------------------------------------ one trial
def _recheck_idle(S: Session) -> None:
    """Re-verify the GPU right before a trial (the lock is already ours).  Raises GpuBusyError if it is not idle."""
    pol = replace(S.policy, stability_s=S.policy.recheck_s)
    select_idle_gpu(S.provider, [S.gpu], pol, wait=S.cfg.wait_for_idle, lock_dir=S.cfg.lock_dir, session=S.id,
                    held={S.gpu.uuid}, clock=S.clock, log=S.log)


def _env_for(S: Session) -> dict:
    return dict(os.environ, CUDA_VISIBLE_DEVICES=S.gpu.uuid, CDBENCH_NO_DISPATCH="1", PYTHONUNBUFFERED="1")


def run_item(S: Session, cand: M.Candidate, it: dict, attempt: int) -> dict:
    cfg, name = S.cfg, f"{item_key(it)}__a{attempt}"
    real_model = cand.model_name or cand.name
    dataset = cand.dataset or M.config_dataset(_spec_datasets(real_model), cfg.dataset)
    ck, ck_hash = None, None
    if cand.checkpoint:                                        # explicit trained artifact: never substituted, never searched for
        ck, ck_hash = Path(cand.checkpoint), cand.checkpoint_sha256
    elif cfg.checkpoint == "auto":
        if (cand.name, dataset) not in S.ck_paths:             # one directory scan per model, not per trial (NFS is slow)
            S.ck_paths[(cand.name, dataset)] = M.find_checkpoint(cand.name, dataset)
        ck = S.ck_paths[(cand.name, dataset)]
    elif cfg.checkpoint not in ("none", ""):
        ck = Path(cfg.checkpoint)
    if ck is not None and Path(ck).exists() and not ck_hash:
        ck_hash = M.checkpoint_sha256(Path(ck), S.ck_cache, S.dir / "checkpoint_hashes.json")
    phase_file = (S.phase_dir or S.dir) / f"{name}.phase"
    phase_file.parent.mkdir(parents=True, exist_ok=True)
    phase_file.write_text("loading")
    job = {**it, "model": real_model, "dataset": dataset, "device": "cpu" if cfg.allow_cpu_test else "cuda:0", "warmup": cfg.warmup,
           "iterations": cfg.iterations, "seed": cfg.seed, "inputs": cfg.inputs,
           "checkpoint": None if ck is None else str(ck), "checkpoint_sha256": ck_hash, "profile_memory": cfg.profile_memory,
           "expected_uuid": S.gpu.uuid, "phase_file": str(phase_file), "allow_test_model": cfg.allow_test_model,
           "allow_cpu_test": cfg.allow_cpu_test, "input_size": [256, 256]}
    jobs, logs = S.dir / "jobs", S.dir / "logs"
    jobs.mkdir(exist_ok=True)
    raw = S.dir / "raw"          # the worker's own result; the validated record in trials/ is what summaries read
    raw.mkdir(exist_ok=True)
    job_path, result_path, log_path = jobs / f"{name}.job.json", raw / f"{name}.worker.json", logs / f"{name}.log"
    write_json(job_path, job)
    S.trials_dir.mkdir(exist_ok=True)
    timing_sensitive = it["mode"] != "flops"

    _recheck_idle(S)
    mon = GpuMonitor(S.provider, S.gpu.uuid, S.policy, label=name, trace_path=S.dir / "gpu_monitoring.csv", clock=S.clock,
                     phase_fn=lambda: (phase_file.read_text().strip() if phase_file.exists() else "loading"))
    mon.start()
    handle = S.spawn(cand.python or sys.executable, job_path, result_path, log_path, _env_for(S), repo_root())
    t0, cancel_sent, timed_out = time.time(), None, False
    try:
        while handle.poll() is None:
            now = time.time()
            if timing_sensitive and mon.contaminated.is_set() and cancel_sent is None:
                handle.cancel()
                cancel_sent = now
            if cancel_sent and now - cancel_sent > 60:          # did not stop at a loop boundary: escalate
                handle.terminate()
                cancel_sent = now + 3600
            if now - t0 > cfg.worker_timeout_min * 60:
                timed_out = True
                handle.kill()
                break
            time.sleep(cfg.worker_poll_s)
    except BaseException:
        handle.terminate()
        raise
    finally:
        mon.stop()
        handle.close()
    if result_path.exists():
        try:
            rec = read_json(result_path)
        except Exception as e:
            rec = {"status": ERROR, "reason": f"unreadable worker result: {e}"}
    else:
        tail = ""
        try:
            tail = log_path.read_text(errors="replace")[-1500:]
        except OSError:
            pass
        rec = {"status": ERROR, "reason": f"worker exited (code {handle.poll()}) without writing a result", "log_tail": tail}
    rec["model"] = it["model"]                                 # the unique label; the registry model is kept separately
    rec["model_name"] = real_model
    if cand.artifact:
        rec["artifact"] = cand.artifact
    for k in ("model", "precision", "batch_size", "mode", "trial"):
        rec.setdefault(k, it[k])
    rec.update(trial_label=name, attempt=attempt, gpu_uuid=S.gpu.uuid, session=S.id, monitor=mon.summary(),
               family=cand.family, categories=cand.categories)
    if timed_out:
        rec.update(status=ERROR, reason=f"worker exceeded the {cfg.worker_timeout_min:.0f} min timeout")
    flagged = timing_sensitive and (mon.contaminated.is_set() or (rec["status"] == OOM and mon.external_seen))
    if flagged:
        rec["status_reported_by_worker"] = rec.get("status")
        rec["status"] = CONTAMINATED
        rec["reason"] = "; ".join(mon.reasons) or "another GPU workload was present"
        rec["valid_for_summary"] = False
    else:
        rec["valid_for_summary"] = rec["status"] == VALID
    write_json(S.trials_dir / f"{name}.json", rec)
    return rec


def _spec_datasets(name: str) -> list:
    from cdbench.registry import get_spec
    return get_spec(name).datasets


# ------------------------------------------------------------------ session driver
def _gpu_json(snap) -> dict:
    """Snapshot without the process list (it names other users' processes); only the counts are kept."""
    d = snap.to_dict()
    d["n_compute_processes_at_start"] = len(d.pop("procs", []))
    return d


def _hardware_json(S: Session, sel_baseline) -> dict:
    from cdbench.utils.env import git_info
    return {"session": S.id, "host": socket.gethostname(), "platform": platform.platform(), "python_orchestrator": sys.version.split()[0],
            "telemetry_provider": S.provider.name, "gpu": _gpu_json(sel_baseline), "cuda_visible_devices_env": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "selected_cuda_index": S.gpu.cuda_index, "selected_physical_index": S.gpu.physical_index,
            "driver_version": sel_baseline.driver, "idle_policy": asdict(S.policy), "git": git_info(repo_root()),
            "environments": {}, "note": "per-environment torch/CUDA/cuDNN/custom-kernel versions are filled in from the worker results"}


#: settings that define WHAT is measured; on --resume they always come from the stored session so a plan is never mixed
PLAN_FIELDS = ("models", "all_ready", "batch_sizes", "precisions", "warmup", "iterations", "trials", "seed", "dataset", "inputs",
               "checkpoint", "profile_flops", "end_to_end", "smoke", "profile_memory")


def _adopt_stored_plan(cfg: BenchConfig, sdir: Path, log) -> BenchConfig:
    p = sdir / "session.json"
    if not p.exists():
        return cfg
    stored = (read_json(p).get("config") or {})
    changed = {k: stored[k] for k in PLAN_FIELDS if k in stored and getattr(cfg, k) != stored[k]}
    if changed and (cfg.models or cfg.all_ready):
        log(f"resuming {sdir.name}: keeping the stored plan; ignoring different command-line values for {sorted(changed)}")
    return replace(cfg, **{k: stored[k] for k in PLAN_FIELDS if k in stored})


def run_inference_benchmark(cfg: BenchConfig, *, provider=None, spawn=None, clock=RealClock, log=print) -> dict:
    from .report import write_reports
    if cfg.resume:
        rdir = (Path(cfg.output_dir) if cfg.output_dir else repo_root() / "results" / "inference_benchmarks") / cfg.resume
        if not rdir.exists():
            raise FileNotFoundError(f"cannot resume: {rdir} does not exist")
        cfg = _adopt_stored_plan(cfg, rdir, log)
    problems = cfg.validate()
    if problems:
        raise ValueError("; ".join(problems))
    if cfg.artifacts_file:
        runnable, skipped = M.load_artifact_candidates(cfg.artifacts_file)
    else:
        runnable, skipped = M.discover(cfg.models, cfg.all_ready, allow_test=cfg.allow_test_model)
    provider = provider or get_provider()
    cands = gpu_candidates(provider, cfg.gpu, os.environ.get("CUDA_VISIBLE_DEVICES"))
    policy = policy_from(cfg)
    plan = build_plan(cfg, [c.name for c in runnable])

    if cfg.dry_run:
        log(f"DRY RUN: {len(runnable)} runnable model(s), {len(skipped)} skipped, {len(plan)} worker launches; no CUDA initialised")
        for c in skipped:
            log(f"  SKIPPED {c.name}: {c.skip_reason}")
        for g in cands:
            try:
                why = evaluate_snapshot(provider.snapshot(g.uuid), policy)
            except GpuGone as e:
                why = [f"unavailable: {e}"]
            log(f"  GPU cuda:{g.cuda_index} {g.name} {g.uuid}: " + ("ELIGIBLE now (would still need a 60 s stability window)" if not why else "BUSY - " + "; ".join(why)))
        return {"status": "DRY_RUN", "exit_code": EXIT_OK, "plan": plan, "skipped": [asdict(c) for c in skipped]}

    root = Path(cfg.output_dir) if cfg.output_dir else repo_root() / "results" / "inference_benchmarks"
    if cfg.resume:
        sdir = root / cfg.resume
        if not sdir.exists():
            raise FileNotFoundError(f"cannot resume: {sdir} does not exist")
        sid = cfg.resume
    else:
        sid = new_session_id()
        sdir = root / sid
        sdir.mkdir(parents=True, exist_ok=False)          # never overwrite an existing session
    (sdir / "trials").mkdir(exist_ok=True)
    _write_session(sdir, session=sid, status="STARTING", started=time.time(), config=asdict(cfg), meets_protocol=cfg.meets_protocol,
                   skipped_models=[{"model": c.name, "reason": c.skip_reason} for c in skipped], planned=len(plan))

    try:
        sel = select_idle_gpu(provider, cands, policy, wait=cfg.wait_for_idle, lock_dir=cfg.lock_dir, session=sid, clock=clock, log=log)
    except GpuBusyError as e:
        write_json(sdir / "gpu_busy.json", e.report)
        _write_session(sdir, status=GPU_BUSY, finished=time.time())
        log(f"{GPU_BUSY}: no benchmark was started and CUDA was not initialised.\n  " + "\n  ".join(
            f"{k}: {'; '.join(v)}" for k, v in e.report["reasons"].items()))
        log(f"  re-run later:  cdbench benchmark --resume {sid} --wait-for-idle ...   (session folder: {sdir})")
        return {"status": GPU_BUSY, "exit_code": EXIT_BUSY, "session_dir": str(sdir), "report": e.report}

    S = Session(cfg, sdir, sid, provider, sel.gpu, policy, spawn or spawn_worker, clock, log,
                phase_dir=Path(os.environ.get("CDBENCH_PHASE_DIR", "/tmp")) / f"cdbench_phase_{sid}")
    S.ck_cache = read_json(sdir / "checkpoint_hashes.json") if (sdir / "checkpoint_hashes.json").exists() else {}
    write_json(sdir / "hardware_environment.json", _hardware_json(S, sel.baseline))
    by_name = {c.name: c for c in runnable}
    prior = _trial_files(sdir)
    done = {(r["model"], r["precision"], r["batch_size"], r["mode"], r["trial"]) for r in prior if r.get("status") == VALID}
    attempts: dict = {}
    for r in prior:
        k = (r["model"], r["precision"], r["batch_size"], r["mode"], r["trial"])
        attempts[k] = max(attempts.get(k, -1), r.get("attempt", 0))
        if r.get("status") in TERMINAL:
            S.terminal[(r["model"], r["precision"], r["batch_size"]) if r["status"] != SKIPPED else (r["model"],)] = r["status"]
    status, exit_code = "COMPLETE", EXIT_OK
    _write_session(sdir, status="RUNNING", gpu_uuid=sel.gpu.uuid, gpu_name=sel.gpu.name, waited_s=sel.waited_s)
    old_term = None
    try:
        try:
            old_term = signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        except ValueError:                       # not the main thread (tests)
            pass
        first = True
        for it in plan:
            key = (it["model"], it["precision"], it["batch_size"], it["mode"], it["trial"])
            if key in done:
                continue
            if (it["model"],) in S.terminal or (it["model"], it["precision"], it["batch_size"]) in S.terminal:
                continue                          # SKIPPED / OOM / UNSUPPORTED / ERROR is final for that configuration
            if not first and cfg.cooldown_s:
                clock.sleep(cfg.cooldown_s)
            first = False
            attempt = attempts.get(key, -1) + 1
            while True:
                try:
                    rec = run_item(S, by_name[it["model"]], it, attempt)
                except GpuBusyError as e:
                    write_json(sdir / "gpu_busy.json", e.report)
                    status, exit_code = "INCOMPLETE_GPU_BUSY", EXIT_INCOMPLETE
                    log(f"{GPU_BUSY} before {item_key(it)}: stopping; resume with --resume {sid}")
                    raise _StopSession
                st = rec["status"]
                log(f"{item_key(it)} a{attempt}: {st}" + (f" ({rec.get('reason')})" if st != VALID and rec.get("reason") else ""))
                if st == CONTAMINATED:
                    if not cfg.wait_for_idle or attempt >= cfg.max_retries:
                        status, exit_code = "INCOMPLETE_CONTAMINATED", EXIT_INCOMPLETE
                        log(f"trial contaminated by another GPU workload; session stopped (resume with --resume {sid} --wait-for-idle)")
                        raise _StopSession
                    attempt += 1
                    continue
                if st in TERMINAL:
                    S.terminal[(it["model"],) if st == SKIPPED else (it["model"], it["precision"], it["batch_size"])] = st
                break
    except _StopSession:
        pass
    except KeyboardInterrupt:
        status, exit_code = INTERRUPTED, EXIT_INTERRUPTED
        log("interrupted: completed trials are kept; resume with --resume " + sid)
    except Exception as e:                                   # keep what was measured and say what failed
        import traceback
        status, exit_code = "FAILED", EXIT_ERROR
        log(f"benchmark session failed: {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
        _write_session(sdir, error=f"{type(e).__name__}: {e}")
    finally:
        sel.lock.release()
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)
        if S.phase_dir and S.phase_dir.exists():
            for f in S.phase_dir.glob("*.phase"):
                f.unlink(missing_ok=True)
    final = write_reports(sdir, skipped=skipped, runnable=runnable)
    _write_session(sdir, status=status, finished=time.time(), summary_rows=final["n_rows"])
    return {"status": status, "exit_code": exit_code, "session_dir": str(sdir), **final}
