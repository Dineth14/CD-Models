"""Inference benchmark with the REAL worker subprocess (CPU, test-only) and an opt-in GPU smoke test.

The CPU tests run the genuine ``python -m cdbench.inference_benchmark.worker`` process, the real signal handling and the real
process-tree logic; only the GPU telemetry is scripted.  The GPU smoke test never runs unless explicitly enabled *and* a GPU passes
the full idle preflight, so it can never start a workload on a shared GPU by accident.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

from cdbench.inference_benchmark.runner import BenchConfig, PopenWorker, run_inference_benchmark
from tests.unit.ib_fakes import U1, FakeClock, FakeProvider, snap


@pytest.fixture(autouse=True)
def _no_cvd(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


def _job(tmp_path, **kw):
    j = {"model": "tiny_siamese", "dataset": "levir_plus", "precision": "fp32", "batch_size": 1, "warmup": 2, "iterations": 4, "device": "cpu",
         "allow_cpu_test": True, "allow_test_model": True, "mode": "latency", "trial": 0, "seed": 0, "expected_uuid": U1,
         "phase_file": str(tmp_path / "w.phase")}
    j.update(kw)
    return j


def _launch(tmp_path, job):
    (tmp_path / "w.phase").write_text("loading")
    jp, rp = tmp_path / "job.json", tmp_path / "result.json"
    jp.write_text(json.dumps(job))
    env = dict(os.environ, CDBENCH_NO_DISPATCH="1", CUDA_VISIBLE_DEVICES="")
    return PopenWorker(sys.executable, jp, rp, tmp_path / "w.log", env, Path(__file__).resolve().parents[2]), rp


def test_real_worker_process_writes_a_valid_result_and_phases(tmp_path):
    h, rp = _launch(tmp_path, _job(tmp_path))
    deadline = time.time() + 240
    while h.poll() is None and time.time() < deadline:
        time.sleep(0.2)
    h.close()
    assert h.poll() == 0, (tmp_path / "w.log").read_text()[-2000:]
    res = json.loads(rp.read_text())
    assert res["status"] == "VALID" and res["n_timed"] == 4 and res["timing_method"].endswith("TEST_ONLY")
    assert (tmp_path / "w.phase").read_text() == "done"


def test_real_worker_stops_at_a_loop_boundary_when_cancelled(tmp_path):
    h, rp = _launch(tmp_path, _job(tmp_path, iterations=2_000_000, warmup=1))
    deadline = time.time() + 240
    while (tmp_path / "w.phase").read_text() != "measuring" and time.time() < deadline:
        time.sleep(0.1)
    assert (tmp_path / "w.phase").read_text() == "measuring"
    time.sleep(0.3)
    h.cancel()                                                                   # SIGUSR1, as the orchestrator does on contamination
    while h.poll() is None and time.time() < deadline:
        time.sleep(0.1)
    h.close()
    res = json.loads(rp.read_text())
    assert res["status"] == "CANCELLED" and 0 < res["n_timed"] < 2_000_000 and res["cancelled"] is True


def test_full_session_with_real_worker_processes_on_cpu(tmp_path):
    cfg = BenchConfig(models=["tiny_siamese"], output_dir=str(tmp_path / "out"), lock_dir=str(tmp_path / "locks"), allow_test_model=True,
                      allow_cpu_test=True, idle_stability=0.0, cooldown_s=0.0, worker_poll_s=0.05, monitor_interval_s=0.1, smoke=True,
                      trials=2, iterations=5, warmup=2, profile_flops=True)
    res = run_inference_benchmark(cfg, provider=FakeProvider({U1: snap()}), clock=FakeClock(), log=lambda m: None)
    assert res["status"] == "COMPLETE", res
    sdir = Path(res["session_dir"])
    rows = json.loads((sdir / "benchmark_results.json").read_text())["rows"]
    assert len(rows) == 1 and rows[0]["n_valid_trials"] == 2 and rows[0]["validity"] == "SMOKE_NOT_RANKED"
    assert rows[0]["gflops"] and rows[0]["flops_status"] == "VERIFIED" and rows[0]["params_m"] > 0
    assert rows[0]["timing_method"].endswith("TEST_ONLY")                         # a CPU result can never pass for a GPU measurement
    hw = json.loads((sdir / "hardware_environment.json").read_text())
    assert hw["environments"] and "torch" in next(iter(hw["environments"].values()))
    assert (sdir / "benchmark_report.md").read_text().startswith("# Inference benchmark")


@pytest.mark.skipif(os.environ.get("CDBENCH_RUN_GPU_SMOKE") != "1", reason="opt-in: set CDBENCH_RUN_GPU_SMOKE=1 on a GPU that is genuinely idle")
def test_gpu_smoke_on_a_genuinely_idle_gpu(tmp_path):
    """Real CUDA timing/memory smoke test.  Uses the full idle preflight; if no GPU qualifies it SKIPS (never forces)."""
    cfg = BenchConfig(models=["tiny_siamese"], output_dir=str(tmp_path / "out"), allow_test_model=True, smoke=True, trials=1, iterations=30,
                      warmup=5, idle_stability=60.0, profile_memory=True)
    res = run_inference_benchmark(cfg, log=print)
    if res["status"] == "GPU_BUSY":
        pytest.skip("no idle GPU available: " + json.dumps(res["report"]["reasons"])[:300])
    assert res["status"] == "COMPLETE"
    row = json.loads((Path(res["session_dir"]) / "benchmark_results.json").read_text())["rows"][0]
    assert row["timing_method"] == "cuda_events" and row["pairs_per_second"] > 0
    assert row["peak_allocated_mib"] >= row["baseline_allocated_mib"] > 0
    assert row["peak_reserved_mib"] >= row["peak_allocated_mib"]
    assert row["n_contaminated_trials"] == 0
