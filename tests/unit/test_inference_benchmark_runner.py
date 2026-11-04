"""Inference benchmark orchestration: safeguards that decide whether a number may exist at all.

Scripted telemetry and a fake worker process stand in for NVML and for real GPU work.  The central invariants:
  * nothing is launched when the GPU is not eligible;
  * a trial during which another workload appeared is never part of any summary;
  * failed / skipped / unsupported / OOM configurations carry a status and no numbers;
  * completed valid trials survive interruption, and resuming never overwrites them.
"""
from __future__ import annotations

import json

import pytest

from cdbench.inference_benchmark import report as R
from cdbench.inference_benchmark.guard import GPU_BUSY, GpuLock
from cdbench.inference_benchmark.runner import (EXIT_BUSY, EXIT_INCOMPLETE, EXIT_INTERRUPTED, EXIT_OK, BenchConfig, build_plan,
                                                run_inference_benchmark)
from tests.unit.ib_fakes import EXTERNAL, U1, U2, FakeClock, FakeProvider, FakeSpawn, fake_result, snap

MODELS = ["tiny_siamese", "tiny_edge_siamese"]


@pytest.fixture(autouse=True)
def _no_cvd(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("CDBENCH_PHASE_DIR", "/tmp")


def cfg_for(tmp_path, **kw) -> BenchConfig:
    base = dict(models=list(MODELS), output_dir=str(tmp_path / "out"), lock_dir=str(tmp_path / "locks"), allow_test_model=True,
                allow_cpu_test=True, idle_stability=0.0, cooldown_s=0.0, worker_poll_s=0.01, monitor_interval_s=0.02,
                smoke=True, trials=2, iterations=5, warmup=1)
    base.update(kw)
    return BenchConfig(**base)


def run(cfg, provider=None, spawn=None):
    return run_inference_benchmark(cfg, provider=provider or FakeProvider({U1: snap()}), spawn=spawn or FakeSpawn(),
                                   clock=FakeClock(), log=lambda m: None)


def trials(res):
    return {p.name: json.loads(p.read_text()) for p in (__import__("pathlib").Path(res["session_dir"]) / "trials").glob("*.json")}


# ------------------------------------------------------------------ GPU busy: nothing starts
def test_busy_gpu_starts_nothing_and_reports_gpu_busy(tmp_path):
    spawn = FakeSpawn()
    res = run(cfg_for(tmp_path), FakeProvider({U1: snap(procs=[EXTERNAL], used=2300.0)}), spawn)
    assert res["status"] == GPU_BUSY and res["exit_code"] == EXIT_BUSY
    assert spawn.jobs == []                                                      # no worker, hence no CUDA context, was created
    sdir = __import__("pathlib").Path(res["session_dir"])
    assert json.loads((sdir / "gpu_busy.json").read_text())["status"] == GPU_BUSY
    assert json.loads((sdir / "session.json").read_text())["status"] == GPU_BUSY
    probe = GpuLock(U1, tmp_path / "locks")
    assert probe.try_acquire()                                                    # the lock was released
    probe.release()


def test_zero_utilisation_with_foreign_vram_is_busy(tmp_path):
    spawn = FakeSpawn()
    res = run(cfg_for(tmp_path), FakeProvider({U1: snap(util=0.0, used=9000.0)}), spawn)
    assert res["exit_code"] == EXIT_BUSY and not spawn.jobs


def test_dry_run_writes_nothing_and_starts_nothing(tmp_path):
    spawn = FakeSpawn()
    res = run_inference_benchmark(cfg_for(tmp_path, dry_run=True), provider=FakeProvider({U1: snap(procs=[EXTERNAL], used=2300.0)}),
                                  spawn=spawn, log=lambda m: None)
    assert res["status"] == "DRY_RUN" and not spawn.jobs and not (tmp_path / "out").exists()


# ------------------------------------------------------------------ plan / protocol
def test_plan_order_is_randomised_per_trial_and_reproducible():
    cfg = BenchConfig(models=None, trials=3, precisions=["fp32", "fp16"], batch_sizes=[1, 8], seed=5)
    names = [f"m{i}" for i in range(12)]
    p1, p2 = build_plan(cfg, names), build_plan(cfg, names)
    assert p1 == p2 and len(p1) == 12 * 3 * 2 * 2
    orders = {tuple(i["model"] for i in p1 if i["trial"] == t and i["precision"] == "fp32" and i["batch_size"] == 1) for t in range(3)}
    assert len(orders) > 1                                                       # not always the same model first
    assert build_plan(BenchConfig(trials=3, seed=6), names) != build_plan(BenchConfig(trials=3, seed=5), names)
    flops = build_plan(BenchConfig(trials=1, profile_flops=True), names[:2])
    assert [i["mode"] for i in flops[:2]] == ["flops", "flops"] and flops[0]["batch_size"] == 1 and flops[0]["precision"] == "fp32"


def test_protocol_minimums_are_enforced_unless_labelled_smoke(tmp_path):
    with pytest.raises(ValueError, match="200 timed"):
        run_inference_benchmark(BenchConfig(models=MODELS, iterations=100, output_dir=str(tmp_path)), provider=FakeProvider({U1: snap()}))
    with pytest.raises(ValueError, match="3 independent"):
        run_inference_benchmark(BenchConfig(models=MODELS, trials=2, output_dir=str(tmp_path)), provider=FakeProvider({U1: snap()}))
    with pytest.raises(ValueError, match="precision"):
        run_inference_benchmark(BenchConfig(models=MODELS, precisions=["int8"], output_dir=str(tmp_path)), provider=FakeProvider({U1: snap()}))
    assert BenchConfig(smoke=True, trials=1, iterations=3, warmup=1).validate() == []
    assert not BenchConfig(smoke=True, trials=1, iterations=3, warmup=1).meets_protocol


# ------------------------------------------------------------------ happy path and summaries
def test_complete_session_writes_every_artifact_and_ranks_only_compliant_results(tmp_path):
    speeds = {"tiny_siamese": 300.0, "tiny_edge_siamese": 150.0}
    spawn = FakeSpawn(lambda job: fake_result(job, pps=speeds[job["model"]], lat_ms=1000 / speeds[job["model"]]))
    cfg = cfg_for(tmp_path, smoke=False, trials=3, iterations=200, warmup=50, batch_sizes=[1], precisions=["fp32"])
    res = run(cfg, spawn=spawn)
    assert res["status"] == "COMPLETE" and res["exit_code"] == EXIT_OK
    sdir = __import__("pathlib").Path(res["session_dir"])
    for f in ("benchmark_results.csv", "benchmark_results.json", "gpu_monitoring.csv", "hardware_environment.json", "benchmark_report.md", "session.json"):
        assert (sdir / f).exists(), f
    rows = json.loads((sdir / "benchmark_results.json").read_text())["rows"]
    assert {r["validity"] for r in rows} == {"VALID"} and all(r["n_valid_trials"] == 3 for r in rows)
    rk = json.loads((sdir / "benchmark_results.json").read_text())["rankings"]["Fake RTX"]
    assert rk["Highest FP32 batch-1 throughput (pairs/s)"] == ["tiny_siamese", "tiny_edge_siamese"]
    assert rk["Lowest FP32 batch-1 latency (ms, median)"][0] == "tiny_siamese"
    assert "GPU_BUSY" not in (sdir / "benchmark_report.md").read_text()
    assert not GpuLock(U1, tmp_path / "locks").held and GpuLock(U1, tmp_path / "locks").try_acquire()


def test_smoke_sessions_are_labelled_and_never_ranked(tmp_path):
    res = run(cfg_for(tmp_path))
    rows = json.loads((__import__("pathlib").Path(res["session_dir"]) / "benchmark_results.json").read_text())
    assert {r["validity"] for r in rows["rows"]} == {"SMOKE_NOT_RANKED"}
    assert not any(rows["rankings"]["Fake RTX"].values())


def test_each_worker_is_pinned_to_the_selected_gpu_and_isolated(tmp_path):
    spawn = FakeSpawn()
    run(cfg_for(tmp_path, trials=1), spawn=spawn)
    assert len(spawn.jobs) == 2 and {j["expected_uuid"] for j in spawn.jobs} == {U1}
    assert all(j["input_size"] == [256, 256] and j["batch_size"] == 1 for j in spawn.jobs)


# ------------------------------------------------------------------ contamination
def _flip_on_trial(flag, trial):
    return lambda job: flag.update(on=(job["trial"] == trial))


def _contested_provider(flag):
    return FakeProvider({U1: lambda: snap(procs=[EXTERNAL], used=2300.0) if flag["on"] else snap()})


def test_gpu_that_becomes_busy_mid_benchmark_invalidates_the_trial_and_stops_the_session(tmp_path):
    flag = {"on": False}
    spawn = FakeSpawn(on_spawn=_flip_on_trial(flag, 1), run_seconds=0.3)
    res = run(cfg_for(tmp_path, trials=2, models=["tiny_siamese"]), _contested_provider(flag), spawn)
    assert res["status"] == "INCOMPLETE_CONTAMINATED" and res["exit_code"] == EXIT_INCOMPLETE
    recs = trials(res)
    bad = [r for r in recs.values() if r["status"] == "CONTAMINATED"]
    assert len(bad) == 1 and bad[0]["trial"] == 1 and bad[0]["valid_for_summary"] is False
    assert bad[0]["status_reported_by_worker"] == "VALID"                        # diagnostics kept, verdict overridden
    assert any(h.cancelled for h in spawn.handles)                               # the worker was asked to stop
    sdir = __import__("pathlib").Path(res["session_dir"])
    rows = json.loads((sdir / "benchmark_results.json").read_text())["rows"]
    assert rows[0]["n_valid_trials"] == 1 and rows[0]["n_contaminated_trials"] == 1   # numbers come from the clean trial only
    assert "999999" in (sdir / "gpu_monitoring.csv").read_text()
    assert "CONTAMINATED" in (sdir / "benchmark_report.md").read_text()


def test_contaminated_numbers_never_enter_the_leaderboard(tmp_path):
    flag = {"on": False}
    # the worker reports a spectacular 7777.5 pairs/s while a stranger is on the GPU: that number must not appear anywhere
    spawn = FakeSpawn(lambda job: fake_result(job, pps=7777.5 if job["trial"] == 1 else 100.0), on_spawn=_flip_on_trial(flag, 1), run_seconds=0.3)
    res = run(cfg_for(tmp_path, trials=2, models=["tiny_siamese"]), _contested_provider(flag), spawn)
    sdir = __import__("pathlib").Path(res["session_dir"])
    assert "7777" not in (sdir / "benchmark_results.csv").read_text() and "7777" not in (sdir / "benchmark_report.md").read_text()
    rows = R.summarize(sdir)
    assert rows[0]["pairs_per_second"] == 100.0 and rows[0]["pairs_per_second_max"] == 100.0


def test_wait_mode_retries_a_contaminated_trial_after_the_gpu_clears(tmp_path):
    state = {"on": False, "calls": 0, "armed": True}

    def on_spawn(job):
        if state["armed"]:
            state.update(on=True, calls=0, armed=False)

    def st():
        if state["on"]:
            state["calls"] += 1
            if state["calls"] > 60:
                state["on"] = False
            return snap(procs=[EXTERNAL], used=2300.0)
        return snap()
    spawn = FakeSpawn(on_spawn=on_spawn, run_seconds=0.3)
    res = run(cfg_for(tmp_path, trials=1, models=["tiny_siamese"], wait_for_idle=True), FakeProvider({U1: st}), spawn)
    assert res["status"] == "COMPLETE" and len(spawn.jobs) == 2
    names = sorted(trials(res))
    assert any("__a0" in n for n in names) and any("__a1" in n for n in names)   # the contaminated attempt is kept, the retry is a1
    assert [r["status"] for _, r in sorted(trials(res).items())] == ["CONTAMINATED", "VALID"]


# ------------------------------------------------------------------ failures are statuses, not numbers
def test_oom_unsupported_and_skipped_are_reported_without_numbers_and_without_silent_changes(tmp_path):
    def recipe(job):
        if job["model"] == "tiny_edge_siamese":
            return fake_result(job, status="SKIPPED", reason="model build failed: ImportError: needs mamba_ssm")
        if job["batch_size"] == 8:
            return fake_result(job, status="OOM", reason="CUDA out of memory")
        if job["precision"] == "fp16":
            return fake_result(job, status="FP16_UNSUPPORTED", reason="selective scan has no half kernel")
        return fake_result(job)
    spawn = FakeSpawn(recipe)
    res = run(cfg_for(tmp_path, trials=2, batch_sizes=[1, 8], precisions=["fp32", "fp16"]), spawn=spawn)
    sdir = __import__("pathlib").Path(res["session_dir"])
    rows = {(r["model"], r["precision"], r["batch_size"]): r for r in R.summarize(sdir)}
    assert rows[("tiny_siamese", "fp32", 8)]["validity"] == "OOM" and rows[("tiny_siamese", "fp32", 8)].get("pairs_per_second") is None
    assert rows[("tiny_siamese", "fp16", 1)]["validity"] == "FP16_UNSUPPORTED"
    assert rows[("tiny_siamese", "fp32", 1)]["validity"] == "SMOKE_NOT_RANKED" and rows[("tiny_siamese", "fp32", 1)]["pairs_per_second"]
    assert rows[("tiny_edge_siamese", "fp32", 1)]["validity"] == "SKIPPED"
    # terminal outcomes are not retried: a skipped model is launched once, an OOM configuration once
    assert sum(j["model"] == "tiny_edge_siamese" for j in spawn.jobs) == 1
    assert sum(j["model"] == "tiny_siamese" and j["batch_size"] == 8 and j["precision"] == "fp32" for j in spawn.jobs) == 1
    assert "no half kernel" in (sdir / "benchmark_report.md").read_text()


def test_non_ready_models_are_skipped_with_the_registry_reason(tmp_path):
    spawn = FakeSpawn()
    res = run(cfg_for(tmp_path, models=["tiny_siamese", "mamba_cd"], trials=1), spawn=spawn)
    assert {j["model"] for j in spawn.jobs} == {"tiny_siamese"}
    sk = json.loads((__import__("pathlib").Path(res["session_dir"]) / "session.json").read_text())["skipped_models"]
    assert sk[0]["model"] == "mamba_cd" and "registry status" in sk[0]["reason"]
    with pytest.raises(KeyError):
        run(cfg_for(tmp_path, models=["no_such_model"]))


# ------------------------------------------------------------------ interruption and resume
def test_resume_reruns_only_the_contaminated_trial_and_never_overwrites_recorded_ones(tmp_path):
    flag = {"on": False}
    first = FakeSpawn(on_spawn=_flip_on_trial(flag, 1), run_seconds=0.3)
    r1 = run(cfg_for(tmp_path, trials=2, models=["tiny_siamese"]), _contested_provider(flag), first)
    assert r1["exit_code"] == EXIT_INCOMPLETE
    sdir = __import__("pathlib").Path(r1["session_dir"])
    before = {n: (sdir / "trials" / n).read_text() for n in trials(r1)}
    assert not GpuLock(U1, tmp_path / "locks").held
    second = FakeSpawn()
    r2 = run(cfg_for(tmp_path, trials=2, models=["tiny_siamese"], resume=sdir.name), FakeProvider({U1: snap()}), second)
    assert r2["status"] == "COMPLETE" and r2["session_dir"] == str(sdir)
    assert [j["trial"] for j in second.jobs] == [1]                              # trial 0 was valid and is not re-run
    after = trials(r2)
    for n, text in before.items():
        assert (sdir / "trials" / n).read_text() == text                         # nothing already recorded was rewritten
    assert any(n.endswith("t1__a1.json") for n in after) and any(n.endswith("t1__a0.json") for n in after)
    assert R.summarize(sdir)[0]["n_valid_trials"] == 2


def test_resume_keeps_the_stored_plan_even_if_the_command_line_differs(tmp_path):
    flag = {"on": False}
    r1 = run(cfg_for(tmp_path, trials=2, models=["tiny_siamese"]), _contested_provider(flag), FakeSpawn(on_spawn=_flip_on_trial(flag, 1), run_seconds=0.3))
    sdir = __import__("pathlib").Path(r1["session_dir"])
    second = FakeSpawn()
    # bare resume (no models) and a conflicting plan both fall back to the stored plan
    bare = BenchConfig(output_dir=str(tmp_path / "out"), lock_dir=str(tmp_path / "locks"), resume=sdir.name, allow_test_model=True,
                       allow_cpu_test=True, idle_stability=0.0, cooldown_s=0.0, worker_poll_s=0.01, monitor_interval_s=0.02)
    r2 = run(bare, spawn=second)
    assert r2["status"] == "COMPLETE" and [j["model"] for j in second.jobs] == ["tiny_siamese"] and [j["trial"] for j in second.jobs] == [1]
    assert all(j["precision"] == "fp32" and j["batch_size"] == 1 for j in second.jobs)


def test_keyboard_interrupt_is_handled_cleanly(tmp_path):
    spawn = FakeSpawn(poll_raises=KeyboardInterrupt())
    res = run(cfg_for(tmp_path, trials=1), spawn=spawn)
    assert res["status"] == "INTERRUPTED" and res["exit_code"] == EXIT_INTERRUPTED
    assert spawn.handles[0].terminated                                           # the worker was stopped, not orphaned
    assert not GpuLock(U1, tmp_path / "locks").held and GpuLock(U1, tmp_path / "locks").try_acquire()
    assert json.loads((__import__("pathlib").Path(res["session_dir"]) / "session.json").read_text())["status"] == "INTERRUPTED"


def test_sessions_are_never_overwritten(tmp_path):
    a, b = run(cfg_for(tmp_path, trials=1)), run(cfg_for(tmp_path, trials=1))
    assert a["session_dir"] != b["session_dir"]
    with pytest.raises(FileNotFoundError):
        run(cfg_for(tmp_path, resume="ib_does_not_exist"))


def test_gpu_busy_before_a_later_trial_stops_the_session_and_keeps_the_finished_trial(tmp_path):
    flag = {"on": False}
    # a stranger arrives right after the first worker finishes (phase "done", so that trial stays valid)
    spawn = FakeSpawn(on_done=lambda job: flag.update(on=True), run_seconds=0.1)
    res = run(cfg_for(tmp_path, trials=3, models=["tiny_siamese"]), _contested_provider(flag), spawn)
    assert res["status"] == "INCOMPLETE_GPU_BUSY" and res["exit_code"] == EXIT_INCOMPLETE
    assert len(spawn.jobs) == 1                                                  # the next trial was never launched
    recs = trials(res)
    assert [r["status"] for r in recs.values()] == ["VALID"]
    assert "999999" in (__import__("pathlib").Path(res["session_dir"]) / "gpu_busy.json").read_text()


# ------------------------------------------------------------------ reporting
def test_rankings_never_mix_gpu_models(tmp_path):
    rows = []
    for gpu, pps in (("GPU A", 100.0), ("GPU B", 400.0)):
        rows.append({"mode": "latency", "validity": "VALID", "precision": "fp32", "batch_size": 1, "pairs_per_second": pps, "gpu_name": gpu,
                     "model": f"m_{gpu[-1]}", "latency_median_ms": 1000 / pps, "peak_allocated_mib": 100.0, "family": "cnn"})
    rk = R.rankings(rows)
    assert set(rk) == {"GPU A", "GPU B"}
    assert [r["model"] for r in rk["GPU A"]["Highest FP32 batch-1 throughput (pairs/s)"]] == ["m_A"]


def test_figures_are_generated_from_valid_rows_only(tmp_path):
    rows = [{"mode": "latency", "validity": v, "precision": "fp32", "batch_size": b, "pairs_per_second": p, "gpu_name": "GPU A", "model": m,
             "family": fam, "latency_median_ms": 1000 / p, "peak_allocated_mib": mem, "peak_reserved_mib": mem + 50, "params_m": prm}
            for m, fam, p, mem, prm, v, b in (("a", "cnn", 200.0, 300.0, 1.5, "VALID", 1), ("b", "mamba", 80.0, 900.0, 12.0, "VALID", 1),
                                              ("a", "cnn", 520.0, 320.0, 1.5, "VALID", 8), ("c", "foundation", 999.0, 1.0, 1.0, "OOM", 1))]
    made = R.make_figures(rows, tmp_path / "fig")
    assert {"fps_by_model", "latency_by_model", "vram_by_model", "fps_vs_params", "fps_vs_memory"} <= set(made)
    assert (tmp_path / "fig" / "fps_by_model.png").stat().st_size > 1000 and (tmp_path / "fig" / "fps_by_model.pdf").exists()
    assert "throughput_vs_batch" in made                                         # model 'a' has two batch sizes


# ------------------------------------------------------------------ CLI
def test_cli_builds_the_inference_config_and_keeps_the_training_matrix_mode(monkeypatch):
    from cdbench import cli
    seen = {}
    monkeypatch.setattr("cdbench.inference_benchmark.runner.run_inference_benchmark", lambda cfg, **k: seen.update(cfg=cfg) or {"exit_code": 0})
    with pytest.raises(SystemExit) as e:
        cli.main(["benchmark", "--all-ready", "--gpu", "auto", "--batch-size", "1", "--precision", "fp32", "--wait-for-idle",
                  "--idle-stability", "60", "--max-wait-minutes", "120", "--dry-run"])
    assert e.value.code == 0
    c = seen["cfg"]
    assert c.all_ready and c.gpu == "auto" and c.batch_sizes == [1] and c.precisions == ["fp32"] and c.wait_for_idle and c.dry_run
    assert c.idle_stability == 60 and c.max_wait_minutes == 120 and c.warmup == 50 and c.iterations == 200 and c.trials == 3
    with pytest.raises(SystemExit):
        cli.main(["benchmark", "--model", "a", "b", "--batch-sizes", "1,2,4,8", "--precision", "fp32,fp16"])
    assert seen["cfg"].models == ["a", "b"] and seen["cfg"].batch_sizes == [1, 2, 4, 8] and seen["cfg"].precisions == ["fp32", "fp16"]
    called = {}
    monkeypatch.setattr("cdbench.engine.benchmark.run_benchmark", lambda path, **k: called.update(path=str(path), **k))
    cli.main(["benchmark", "--config", "configs/experiments/orbit_v1.yaml", "--dry-run"])
    assert called["path"].endswith("orbit_v1.yaml") and called["dry_run"] is True      # legacy training matrix still routes there
