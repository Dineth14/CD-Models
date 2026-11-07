"""GPU eligibility, cooperative locking and contamination monitoring for the inference benchmark.

The checks are a *policy*, not a proof of exclusive access: other users can start work between two samples, and in
environments where the driver hides other processes (containers, missing permissions) idleness cannot be established at all.
The code therefore fails closed: when processes cannot be listed, or device memory is held by something unlisted, the GPU
does not qualify unless an administrator asserts isolation (``CDBENCH_GPU_EXCLUSIVE=1`` or ``IdlePolicy.admin_exclusive``).
"""
from __future__ import annotations

import csv
import errno
import fcntl
import getpass
import json
import os
import socket
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from .gpu import HARD_THROTTLE, GpuGone, GpuProvider, GpuSnapshot, VisibleGpu, process_tree

GPU_BUSY = "GPU_BUSY"


@dataclass
class IdlePolicy:
    max_util_pct: float = 5.0
    max_mem_util_pct: float = 5.0
    #: driver / display reservation tolerated on an otherwise idle GPU (documented default, configurable)
    memory_allowance_mib: float = 512.0
    #: memory held by nobody we can see, beyond the allowance, that makes a GPU "unexplained busy"
    unexplained_mib: float = 256.0
    stability_s: float = 60.0
    sample_interval_s: float = 1.0
    poll_interval_s: float = 30.0
    max_wait_min: float = 120.0
    #: short re-verification window before every individual trial (the 60 s stability window is for session start)
    recheck_s: float = 5.0
    admin_exclusive: bool = field(default_factory=lambda: os.environ.get("CDBENCH_GPU_EXCLUSIVE") == "1")


# ------------------------------------------------------------------ eligibility
def external_procs(s: GpuSnapshot, own_pids: frozenset[int] | set[int] = frozenset()) -> list:
    return [p for p in s.compute_procs if p.pid not in own_pids]


def unexplained_mib(s: GpuSnapshot, policy: IdlePolicy) -> float:
    """Device memory in use that no listed process (own or external) accounts for, minus the driver allowance."""
    compute_pids = {p.pid for p in s.compute_procs}
    listed = sum(p.mem_mib or 0.0 for p in s.compute_procs)
    listed += sum(p.mem_mib or 0.0 for p in s.graphics_procs if p.pid not in compute_pids)   # a C+G process is listed once
    return s.mem_used_mib - listed - policy.memory_allowance_mib


def evaluate_snapshot(s: GpuSnapshot, policy: IdlePolicy, own_pids: frozenset[int] | set[int] = frozenset(),
                      *, check_utilisation: bool = True) -> list[str]:
    """Reasons the GPU does NOT qualify as idle (empty list == qualifies).

    A GPU at 0 % utilisation that still holds another user's CUDA context is busy: the process / memory checks do not depend on
    utilisation.  ``check_utilisation=False`` is for monitoring the benchmark's own run, where utilisation is expected.
    """
    why: list[str] = []
    ext = external_procs(s, own_pids)
    if ext:
        why.append(f"{len(ext)} external compute process(es): " + ", ".join(
            f"pid {p.pid} ({'?' if p.mem_mib is None else f'{p.mem_mib:.0f} MiB'})" for p in ext[:6]))
    ext_g = [p for p in s.graphics_procs if p.pid not in own_pids and p.pid not in {c.pid for c in s.compute_procs}]
    g_mem = sum(p.mem_mib or 0.0 for p in ext_g)
    if g_mem > policy.memory_allowance_mib:
        why.append(f"graphics processes hold {g_mem:.0f} MiB (> {policy.memory_allowance_mib:.0f} MiB display allowance)")
    if not s.proc_visibility and not policy.admin_exclusive:
        why.append("process list unavailable (containers/permissions): idleness cannot be proven, failing closed")
    elif s.proc_visibility:
        hidden = unexplained_mib(s, policy)
        if hidden > policy.unexplained_mib and not ext:
            why.append(f"{hidden:.0f} MiB of device memory is in use but not attributable to any listed process "
                       f"(allowance {policy.memory_allowance_mib:.0f} MiB)")
    if s.mig_enabled:
        why.append("MIG mode is enabled: benchmarking on the whole device is not supported")
    if check_utilisation:
        if s.util_gpu is None:
            why.append("GPU utilisation unavailable: failing closed")
        elif s.util_gpu >= policy.max_util_pct:
            why.append(f"GPU utilisation {s.util_gpu:.0f} % >= {policy.max_util_pct:.0f} %")
        if s.util_mem is not None and s.util_mem >= policy.max_mem_util_pct:
            why.append(f"memory-controller utilisation {s.util_mem:.0f} % >= {policy.max_mem_util_pct:.0f} %")
    return why


# ------------------------------------------------------------------ cooperative lock
def default_lock_dir() -> Path:
    return Path(os.environ.get("CDBENCH_GPU_LOCK_DIR", "/tmp/cdbench_gpu_locks"))


class GpuLock:
    """Atomic per-GPU advisory lock (``flock``).  Cooperative: it only stops other ``cdbench`` benchmark processes, and it is
    released by the kernel if the holder dies, so a stale file never blocks anyone.  Lock files are never deleted."""

    def __init__(self, uuid: str, lock_dir: Path | None = None, session: str = ""):
        self.uuid, self.dir, self.session = uuid, Path(lock_dir) if lock_dir else default_lock_dir(), session
        self.path = self.dir / f"{uuid}.lock"
        self._fd: int | None = None

    def holder(self) -> dict | None:
        try:
            return json.loads(self.path.read_text() or "null")
        except (OSError, ValueError):
            return None

    def try_acquire(self) -> bool:
        old = os.umask(0)
        try:
            self.dir.mkdir(parents=True, exist_ok=True, mode=0o1777)
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
        finally:
            os.umask(old)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            os.close(fd)
            if e.errno in (errno.EAGAIN, errno.EACCES):
                return False
            raise
        os.ftruncate(fd, 0)
        os.write(fd, json.dumps({"pid": os.getpid(), "user": _user(), "host": socket.gethostname(),
                                 "session": self.session, "since": time.time()}).encode())
        self._fd = fd
        return True

    @property
    def held(self) -> bool:
        return self._fd is not None

    def release(self) -> None:
        if self._fd is not None:
            try:
                os.ftruncate(self._fd, 0)
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None

    def __enter__(self):
        if not self.try_acquire():
            raise RuntimeError(f"GPU {self.uuid} is locked by another benchmark: {self.holder()}")
        return self

    def __exit__(self, *exc):
        self.release()


def _user() -> str:
    try:
        return getpass.getuser()
    except Exception:
        return str(os.getuid())


# ------------------------------------------------------------------ selection / waiting
class RealClock:
    now = staticmethod(time.monotonic)
    sleep = staticmethod(time.sleep)


@dataclass
class Selection:
    gpu: VisibleGpu
    lock: GpuLock
    baseline: GpuSnapshot
    waited_s: float
    stable_s: float


class GpuBusyError(RuntimeError):
    """No eligible idle GPU.  ``report`` maps each considered GPU to its reasons (also written to the session folder)."""

    def __init__(self, report: dict):
        self.report = report
        super().__init__(f"{GPU_BUSY}: " + "; ".join(f"{k}: {', '.join(v) or 'unknown'}" for k, v in report.get("reasons", {}).items()))


def select_idle_gpu(provider: GpuProvider, candidates: list[VisibleGpu], policy: IdlePolicy, *, wait: bool = False,
                    lock_dir: Path | None = None, session: str = "", own_pids=frozenset(), held=frozenset(),
                    clock=RealClock, log: Callable[[str], None] = lambda m: None) -> Selection:
    """Return the first candidate that stays idle (and lockable) for ``policy.stability_s`` consecutive seconds.

    Without ``wait`` the function gives up as soon as no candidate is currently clean (one pass, plus the stability window of a
    clean candidate).  With ``wait`` it polls every ``poll_interval_s`` until ``max_wait_min``.  Every GPU in ``candidates`` is
    sampled each tick, so ``--gpu auto`` picks whichever GPU becomes stable first.  CUDA is never initialised here.
    ``held`` lists GPU uuids whose cooperative lock this process already owns (re-verification before each trial): they are
    checked but not re-locked, since a second ``flock`` from the same process would fail against its own lock.
    """
    t0 = clock.now()
    deadline = t0 + (policy.max_wait_min * 60 if wait else policy.stability_s + 10 * policy.sample_interval_s + 5)
    locks = {g.uuid: GpuLock(g.uuid, lock_dir, session) for g in candidates}
    clean_since: dict[str, float | None] = {g.uuid: None for g in candidates}
    reasons: dict[str, list[str]] = {g.uuid: [] for g in candidates}
    last: dict[str, GpuSnapshot] = {}
    try:
        while True:
            now = clock.now()
            for g in candidates:
                u = g.uuid
                try:
                    s = last[u] = provider.snapshot(u)
                except GpuGone as e:
                    why = [f"GPU unavailable: {e}"]
                else:
                    why = evaluate_snapshot(s, policy, own_pids)
                if not why and clean_since[u] is None and u not in held and not locks[u].try_acquire():
                    why = [f"cooperative lock held by another cdbench benchmark: {locks[u].holder()}"]
                if why:
                    if clean_since[u] is not None:
                        log(f"GPU {g.cuda_index} ({u[:12]}) stopped being idle: {why[0]}")
                    clean_since[u] = None
                    locks[u].release()
                    reasons[u] = why
                    continue
                reasons[u] = []
                if clean_since[u] is None:
                    clean_since[u] = now
                    log(f"GPU {g.cuda_index} ({u[:12]}) idle; observing for {policy.stability_s:.0f} s")
                if now - clean_since[u] >= policy.stability_s:
                    for other, lk in locks.items():
                        if other != u:
                            lk.release()
                    return Selection(g, locks[u], last[u], waited_s=now - t0, stable_s=now - clean_since[u])
            windows = [u for u, c in clean_since.items() if c is not None]
            if now >= deadline or (not windows and not wait):
                raise GpuBusyError({"status": GPU_BUSY, "waited_s": now - t0, "wait_mode": wait,
                                    "reasons": {f"cuda{g.cuda_index}:{g.uuid}": reasons[g.uuid] or ["did not stay idle for the full stability window"]
                                                for g in candidates},
                                    "policy": asdict(policy)})
            clock.sleep(policy.sample_interval_s if windows else policy.poll_interval_s)
    except BaseException:
        for lk in locks.values():
            lk.release()
        raise


# ------------------------------------------------------------------ in-trial monitor
TRACE_COLUMNS = ["ts", "elapsed_s", "gpu_uuid", "label", "phase", "util_gpu", "util_mem", "mem_used_mib", "power_w", "sm_clock_mhz",
                 "mem_clock_mhz", "temp_c", "throttle", "n_external", "external_pids", "unexplained_mib", "own_mem_mib",
                 "contaminated", "note"]


class GpuMonitor:
    """Samples one GPU (default every second) while a benchmark worker runs and flags interference.

    Contamination = an external compute process appears (a pid outside ``own_root_pid``'s process tree), unexplained device
    memory appears for two consecutive samples, or the GPU disappears.  Utilisation is recorded but is NOT a contamination
    signal because the benchmark itself drives it.  Hard throttling is recorded as a warning, not as contamination.
    """

    def __init__(self, provider: GpuProvider, uuid: str, policy: IdlePolicy, *, own_root_pid: int | None = None,
                 label: str = "", trace_path: Path | None = None, clock=RealClock, phase_fn: Callable[[], str] | None = None):
        self.provider, self.uuid, self.policy, self.label, self.clock = provider, uuid, policy, label, clock
        #: returns the worker's phase ("loading" | "measuring" | "done"); interference only invalidates the "measuring" phase
        #: (a stranger appearing while the model is still being imported cannot change a timing that has not started).
        #: Without a phase function every sample counts.
        self.phase_fn = phase_fn
        self.external_seen = False
        self.pre_events: list[str] = []
        self.own_root_pid = own_root_pid if own_root_pid is not None else os.getpid()
        self.extra_roots: set[int] = set()
        self.trace_path = Path(trace_path) if trace_path else None
        self.rows: list[dict] = []
        self.reasons: list[str] = []
        self.contaminated = threading.Event()
        self.throttle_seen: set[str] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0
        self._unexpl_streak = 0

    def add_root(self, pid: int) -> None:
        self.extra_roots.add(pid)

    def sample(self) -> dict:
        now = self.clock.now()
        own = set(process_tree(self.own_root_pid))
        for r in self.extra_roots:
            own |= process_tree(r)
        note, bad = "", False
        try:
            s = self.provider.snapshot(self.uuid)
        except GpuGone as e:
            row = {"ts": time.time(), "elapsed_s": now - self._t0, "gpu_uuid": self.uuid, "label": self.label, "contaminated": True,
                   "note": f"GPU unavailable: {e}"}
            self._flag(f"GPU unavailable: {e}")
            return row
        ext = external_procs(s, own)
        if ext:
            bad = True
            note = "external compute process(es): " + ", ".join(f"pid {p.pid}" for p in ext[:6])
        un = unexplained_mib(s, self.policy) if s.proc_visibility else 0.0
        self._unexpl_streak = self._unexpl_streak + 1 if (un > self.policy.unexplained_mib and not ext) else 0
        if self._unexpl_streak >= 2:
            bad, note = True, f"{un:.0f} MiB unexplained device memory"
        if not s.proc_visibility and not self.policy.admin_exclusive:
            bad, note = True, "process list became unavailable"
        hard = sorted(set(s.throttle) & HARD_THROTTLE)
        self.throttle_seen.update(hard)
        phase = self.phase_fn() if self.phase_fn else "measuring"
        if bad:
            self.external_seen = True
            if phase == "measuring":
                self._flag(note)
            else:
                self.pre_events.append(f"[{phase}] {note}")
        own_mem = sum(p.mem_mib or 0.0 for p in s.compute_procs if p.pid in own)
        return {"ts": s.ts, "elapsed_s": round(now - self._t0, 3), "gpu_uuid": self.uuid, "label": self.label,
                "util_gpu": s.util_gpu, "util_mem": s.util_mem, "mem_used_mib": s.mem_used_mib, "power_w": s.power_w,
                "sm_clock_mhz": s.sm_clock_mhz, "mem_clock_mhz": s.mem_clock_mhz, "temp_c": s.temp_c,
                "throttle": "|".join(s.throttle), "n_external": len(ext), "external_pids": "|".join(str(p.pid) for p in ext),
                "unexplained_mib": round(un, 1), "own_mem_mib": own_mem, "contaminated": bad and phase == "measuring",
                "phase": phase, "note": note}

    def _flag(self, why: str) -> None:
        if why not in self.reasons:
            self.reasons.append(why)
        self.contaminated.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.rows.append(self.sample())
            self._stop.wait(self.policy.sample_interval_s)

    def start(self) -> "GpuMonitor":
        self._t0 = self.clock.now()
        self._thread = threading.Thread(target=self._run, name="gpu-monitor", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)
        if self.trace_path and self.rows:
            new = not self.trace_path.exists()
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.trace_path, "a", newline="") as fh:
                w = csv.DictWriter(fh, TRACE_COLUMNS, extrasaction="ignore")
                if new:
                    w.writeheader()
                w.writerows(self.rows)

    def summary(self) -> dict:
        def col(k):
            return [r[k] for r in self.rows if r.get(k) is not None]
        sm, temp, power = col("sm_clock_mhz"), col("temp_c"), col("power_w")
        meas = [r for r in self.rows if r.get("phase") == "measuring"]
        mcol = lambda k: [r[k] for r in meas if r.get(k) is not None]
        ug, um, mu, pw = mcol("util_gpu"), mcol("util_mem"), mcol("mem_used_mib"), mcol("power_w")
        mean = lambda x: sum(x) / len(x) if x else None
        return {"samples": len(self.rows), "contaminated": self.contaminated.is_set(), "contamination_reasons": list(self.reasons),
                "external_seen_any_phase": self.external_seen, "interference_before_measurement": list(self.pre_events[:10]),
                "sm_clock_mhz_min": min(sm) if sm else None, "sm_clock_mhz_max": max(sm) if sm else None,
                "temp_c_max": max(temp) if temp else None, "power_w_mean": sum(power) / len(power) if power else None,
                "hard_throttle_seen": sorted(self.throttle_seen),
                "measuring_samples": len(meas), "util_gpu_mean": mean(ug), "util_gpu_max": max(ug) if ug else None,
                "util_mem_mean": mean(um), "mem_used_mib_max": max(mu) if mu else None, "power_w_mean_measuring": mean(pw),
                "power_w_max_measuring": max(pw) if pw else None, "sm_clock_mhz_mean_measuring": mean(mcol("sm_clock_mhz"))}
