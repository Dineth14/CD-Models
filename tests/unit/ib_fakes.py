"""Test doubles for the inference benchmark: scripted GPU telemetry, a fake clock and a fake worker process.

Nothing here touches a real GPU or NVML; contention is simulated by changing what the fake provider reports.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from cdbench.inference_benchmark.gpu import GpuGone, GpuProc, GpuProvider, GpuSnapshot

U1 = "GPU-11111111-aaaa-bbbb-cccc-000000000001"
U2 = "GPU-22222222-aaaa-bbbb-cccc-000000000002"
EXTERNAL = GpuProc(999_999, 2000.0, "compute", "someone_elses_job")


def snap(uuid=U1, index=0, util=0.0, util_mem=0.0, used=300.0, procs=(), visible=True, mig=None, name="Fake RTX", throttle=(),
         sm=2400.0, temp=50.0) -> GpuSnapshot:
    return GpuSnapshot(ts=time.time(), index=index, uuid=uuid, name=name, util_gpu=util, util_mem=util_mem, mem_used_mib=used,
                       mem_total_mib=49140.0, temp_c=temp, power_w=100.0, sm_clock_mhz=sm, mem_clock_mhz=9000.0, throttle=list(throttle),
                       mig_enabled=mig, procs=list(procs), proc_visibility=visible, driver="999.1")


class FakeProvider(GpuProvider):
    """``states[uuid]`` is a GpuSnapshot, a zero-argument callable returning one, or None (GPU gone)."""
    name = "fake"

    def __init__(self, states: dict):
        self.states, self.order, self.calls = dict(states), list(states), 0

    def snapshot(self, uuid):
        self.calls += 1
        v = self.states[uuid]
        if v is None:
            raise GpuGone(uuid)
        return v() if callable(v) else v

    def snapshots(self):
        return [self.snapshot(u) for u in self.order]

    def gpus(self):
        return [(i, u, "Fake RTX") for i, u in enumerate(self.order)]


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


def fake_result(job: dict, status="VALID", pps=100.0, lat_ms=10.0, peak=500.0, reason=None) -> dict:
    r = {"job": job, "status": status, "reason": reason, "model": job["model"], "precision": job["precision"],
         "batch_size": job["batch_size"], "mode": job["mode"], "trial": job.get("trial"), "gpu_uuid": job["expected_uuid"],
         "parameters": {"params_total": 2_000_000, "params_trainable": 2_000_000}, "checkpoint": {"status": "untrained", "path": None, "sha256": None},
         "inputs": {"source": "synthetic"}, "environment": {"conda_env": "cdbench", "torch": "fake"}}
    if status == "VALID" and job["mode"] == "flops":
        r["flops"] = {"status": "VERIFIED", "flops": 2_000_000_000, "macs": 1_000_000_000, "unsupported": []}
    elif status == "VALID":
        r.update(latency={"n": 200, "mean_ms": lat_ms, "median_ms": lat_ms, "std_ms": 0.1, "p5_ms": lat_ms * 0.95, "p95_ms": lat_ms * 1.05,
                          "min_ms": lat_ms * 0.9, "max_ms": lat_ms * 1.2},
                 pairs_per_second=pps, reciprocal_mean_fps=1000.0 * job["batch_size"] / lat_ms, n_timed=200, cancelled=False,
                 timing_method="cuda_events",
                 memory={"baseline_allocated_mib": 100.0, "first_forward_peak_allocated_mib": peak, "steady_peak_allocated_mib": peak - 1,
                         "peak_allocated_mib": peak, "peak_reserved_mib": peak + 50, "peak_minus_baseline_mib": peak - 100})
    return r


class FakeHandle:
    def __init__(self, result: dict | None, result_path: Path, phase_file: Path | None, run_seconds: float, poll_raises=None, on_done=None):
        self.pid = 4_000_000          # not a real process
        self.t0, self.run_seconds, self.poll_raises = time.time(), run_seconds, poll_raises
        self.cancelled = self.terminated = self.killed = False
        self.phase_file, self._done, self.on_done = phase_file, False, on_done
        if phase_file:
            phase_file.write_text("measuring")
        if result is not None:
            result_path.parent.mkdir(parents=True, exist_ok=True)
            result_path.write_text(json.dumps(result))

    def poll(self):
        if self.poll_raises:
            raise self.poll_raises
        if time.time() - self.t0 < self.run_seconds:
            return None
        if self.phase_file and not self._done:
            self.phase_file.write_text("done")
            self._done = True
            if self.on_done:
                self.on_done()
        return 0

    def cancel(self): self.cancelled = True

    def terminate(self): self.terminated = True

    def kill(self): self.killed = True

    def close(self): pass


class FakeSpawn:
    """``recipe(job) -> result dict or None``; ``on_spawn(job)`` runs when a worker "starts" (e.g. to make a stranger appear)."""

    def __init__(self, recipe=None, run_seconds=0.15, on_spawn=None, poll_raises=None, on_done=None):
        self.recipe = recipe or (lambda job: fake_result(job))
        self.run_seconds, self.on_spawn, self.poll_raises, self.on_done = run_seconds, on_spawn, poll_raises, on_done
        self.jobs: list[dict] = []
        self.handles: list[FakeHandle] = []

    def __call__(self, python, job_path, result_path, log_path, env, cwd):
        job = json.loads(Path(job_path).read_text())
        self.jobs.append(job)
        if self.on_spawn:
            self.on_spawn(job)
        h = FakeHandle(self.recipe(job), Path(result_path), Path(job["phase_file"]) if job.get("phase_file") else None,
                       self.run_seconds, self.poll_raises, (lambda j=job: self.on_done(j)) if self.on_done else None)
        self.handles.append(h)
        return h
