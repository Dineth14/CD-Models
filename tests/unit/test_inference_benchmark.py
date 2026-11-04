"""Inference benchmark: GPU telemetry, idle policy, locking, contamination monitor, statistics, FLOPs, worker measurement.

All tests are CPU-only and use scripted telemetry; no test starts a workload on a shared GPU.
"""
from __future__ import annotations

import subprocess
import sys
import threading
import time
import types
import xml.etree.ElementTree as ET

import pytest
import torch
import torch.nn as nn

from cdbench.inference_benchmark import flops as F
from cdbench.inference_benchmark import stats as S
from cdbench.inference_benchmark import worker as W
from cdbench.inference_benchmark.gpu import (GpuProc, NvmlProvider, _parse_smi_gpu, process_tree, resolve_visible_devices)
from cdbench.inference_benchmark.guard import (GPU_BUSY, GpuBusyError, GpuLock, GpuMonitor, IdlePolicy, evaluate_snapshot,
                                               select_idle_gpu, unexplained_mib)
from cdbench.inference_benchmark.gpu import VisibleGpu
from tests.unit.ib_fakes import EXTERNAL, U1, U2, FakeClock, FakeProvider, snap

POL = IdlePolicy(stability_s=60.0, sample_interval_s=1.0, poll_interval_s=30.0, max_wait_min=10.0)
G1 = VisibleGpu(0, 0, U1, "Fake RTX")
G2 = VisibleGpu(1, 1, U2, "Fake RTX")


# ------------------------------------------------------------------ telemetry parsing
SMI_XML = """<nvidia_smi_log><driver_version>999.1</driver_version>
<gpu id="0"><product_name>Fake RTX 6000</product_name><uuid>GPU-aaaa</uuid>
<fb_memory_usage><total>49140 MiB</total><used>5000 MiB</used></fb_memory_usage>
<utilization><gpu_util>85 %</gpu_util><memory_util>9 %</memory_util></utilization>
<temperature><gpu_temp>78 C</gpu_temp></temperature>
<gpu_power_readings><instant_power_draw>302.07 W</instant_power_draw></gpu_power_readings>
<clocks><sm_clock>2430 MHz</sm_clock><mem_clock>9501 MHz</mem_clock></clocks>
<clocks_event_reasons><clocks_event_reason_gpu_idle>Not Active</clocks_event_reason_gpu_idle>
<clocks_event_reason_sw_thermal_slowdown>Active</clocks_event_reason_sw_thermal_slowdown></clocks_event_reasons>
<mig_mode><current_mig>N/A</current_mig></mig_mode>
<processes><process_info><pid>123</pid><type>C</type><process_name>python</process_name><used_memory>3644 MiB</used_memory></process_info>
<process_info><pid>456</pid><type>C+G</type><process_name>x</process_name><used_memory>800 MiB</used_memory></process_info></processes></gpu>
<gpu id="1"><product_name>Fake RTX 6000</product_name><uuid>GPU-bbbb</uuid>
<fb_memory_usage><total>49140 MiB</total><used>10 MiB</used></fb_memory_usage>
<utilization><gpu_util>0 %</gpu_util><memory_util>0 %</memory_util></utilization>
<mig_mode><current_mig>Enabled</current_mig></mig_mode>
<processes><process_info><pid>N/A</pid><type>C</type><used_memory>N/A</used_memory></process_info></processes></gpu></nvidia_smi_log>"""


def test_smi_xml_parser_reads_processes_throttle_and_fail_closed_visibility():
    root = ET.fromstring(SMI_XML)
    g0 = _parse_smi_gpu(root.findall("gpu")[0], 0, "999.1", 0.0)
    assert g0.uuid == "GPU-aaaa" and g0.util_gpu == 85 and g0.mem_used_mib == 5000 and g0.sm_clock_mhz == 2430
    assert [(p.pid, p.kind, p.mem_mib) for p in g0.procs] == [(123, "compute", 3644), (456, "compute", 800), (456, "graphics", 800)]
    assert g0.throttle == ["sw_thermal_slowdown"] and g0.proc_visibility and g0.power_w == pytest.approx(302.07)
    g1 = _parse_smi_gpu(root.findall("gpu")[1], 1, None, 0.0)
    assert g1.mig_enabled is True
    assert g1.proc_visibility is False        # a pid the driver would not reveal: idleness cannot be proven


def _nvml(**over):
    ns = dict(
        nvmlInit=lambda: None, nvmlDeviceGetCount=lambda: 1, nvmlDeviceGetHandleByIndex=lambda i: "h",
        nvmlDeviceGetUUID=lambda h: b"GPU-x", nvmlDeviceGetName=lambda h: b"Fake",
        nvmlDeviceGetMemoryInfo=lambda h: types.SimpleNamespace(used=2 ** 30, total=2 ** 33),
        nvmlDeviceGetUtilizationRates=lambda h: types.SimpleNamespace(gpu=7, memory=3),
        nvmlDeviceGetCurrentClocksThrottleReasons=lambda h: 0x8 | 0x2, nvmlDeviceGetMigMode=lambda h: (0, 0),
        nvmlDeviceGetComputeRunningProcesses=lambda h: [types.SimpleNamespace(pid=11, usedGpuMemory=512 * 2 ** 20)],
        nvmlDeviceGetGraphicsRunningProcesses=lambda h: [], nvmlDeviceGetPowerUsage=lambda h: 150000,
        nvmlDeviceGetCudaComputeCapability=lambda h: (8, 9), nvmlSystemGetDriverVersion=lambda: b"555.1",
        nvmlDeviceGetTemperature=lambda h, k: 61, nvmlDeviceGetClockInfo=lambda h, k: 2000)
    ns.update(over)
    return types.SimpleNamespace(**ns)


def test_nvml_provider_with_a_fake_module():
    s = NvmlProvider(_nvml()).snapshots()[0]
    assert (s.uuid, s.name, s.mem_used_mib, s.util_gpu) == ("GPU-x", "Fake", 1024.0, 7.0)
    assert s.throttle == ["applications_clocks_setting", "hw_slowdown"] and s.power_w == 150.0
    assert s.compute_procs[0].pid == 11 and s.compute_procs[0].mem_mib == 512 and s.compute_capability == "8.9"


def test_nvml_process_listing_failure_fails_closed():
    def boom(h):
        raise RuntimeError("NoPermission")
    s = NvmlProvider(_nvml(nvmlDeviceGetComputeRunningProcesses=boom)).snapshots()[0]
    assert s.proc_visibility is False
    assert any("fail" in r for r in evaluate_snapshot(s, POL))                 # not provably idle


def test_visible_devices_mapping():
    gpus = [(0, "GPU-aaaa-1", "A"), (1, "GPU-bbbb-2", "B"), (2, "GPU-cccc-3", "C")]
    assert [(v.cuda_index, v.physical_index) for v in resolve_visible_devices(gpus, None)] == [(0, 0), (1, 1), (2, 2)]
    m = resolve_visible_devices(gpus, "2,0")
    assert [(v.cuda_index, v.physical_index, v.uuid) for v in m] == [(0, 2, "GPU-cccc-3"), (1, 0, "GPU-aaaa-1")]
    assert resolve_visible_devices(gpus, "GPU-bbbb")[0].physical_index == 1
    assert resolve_visible_devices(gpus, "") == [] and resolve_visible_devices(gpus, "-1") == []
    for bad in ("MIG-xyz", "7", "GPU-zzzz"):
        with pytest.raises(ValueError):
            resolve_visible_devices(gpus, bad)


def test_process_tree_contains_children():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        time.sleep(0.2)
        import os
        assert p.pid in process_tree(os.getpid())
        assert os.getpid() not in process_tree(p.pid)
    finally:
        p.kill()
        p.wait()


# ------------------------------------------------------------------ idle policy
def test_idle_gpu_qualifies_with_driver_allowance():
    assert evaluate_snapshot(snap(used=300.0), POL) == []              # within the 512 MiB allowance


def test_external_compute_process_makes_gpu_busy_even_at_zero_util():
    why = evaluate_snapshot(snap(util=0.0, used=2300.0, procs=[EXTERNAL]), POL)
    assert why and "external compute process" in why[0] and "999999" in why[0]


def test_zero_util_with_unlisted_resident_memory_is_busy():
    s = snap(util=0.0, util_mem=0.0, used=6000.0, procs=[])
    assert unexplained_mib(s, POL) > POL.unexplained_mib
    assert any("not attributable" in r for r in evaluate_snapshot(s, POL))


def test_own_process_is_not_external():
    own = GpuProc(4242, 800.0, "compute")
    assert evaluate_snapshot(snap(used=1100.0, procs=[own]), POL, own_pids={4242}, check_utilisation=False) == []


def test_utilisation_missing_process_list_and_mig_fail_closed():
    assert any("utilisation" in r for r in evaluate_snapshot(snap(util=40.0), POL))
    assert any("memory-controller" in r for r in evaluate_snapshot(snap(util_mem=30.0), POL))
    s = snap(visible=False)
    assert any("fail" in r for r in evaluate_snapshot(s, POL))
    assert evaluate_snapshot(s, IdlePolicy(admin_exclusive=True)) == []      # only an explicit administrator assertion relaxes it
    assert any("MIG" in r for r in evaluate_snapshot(snap(mig=True), POL))
    s_none = snap(); s_none.util_gpu = None
    assert any("unavailable" in r for r in evaluate_snapshot(s_none, POL))


# ------------------------------------------------------------------ selection, waiting and locking
def test_select_idle_gpu_waits_the_full_stability_window_and_holds_the_lock(tmp_path):
    clock = FakeClock()
    sel = select_idle_gpu(FakeProvider({U1: snap()}), [G1], POL, lock_dir=tmp_path, clock=clock)
    assert sel.stable_s >= 60 and clock.t >= 60
    assert sel.lock.held and not GpuLock(U1, tmp_path).try_acquire()        # a second benchmark process cannot take this GPU
    sel.lock.release()
    other = GpuLock(U1, tmp_path)
    assert other.try_acquire()
    other.release()


def test_busy_gpu_exits_without_waiting_and_leaves_no_lock(tmp_path):
    clock = FakeClock()
    with pytest.raises(GpuBusyError) as e:
        select_idle_gpu(FakeProvider({U1: snap(procs=[EXTERNAL], used=2300.0)}), [G1], POL, lock_dir=tmp_path, clock=clock)
    assert e.value.report["status"] == GPU_BUSY and "external compute process" in str(e.value)
    assert clock.t < 5                                                           # no waiting in the default mode
    probe = GpuLock(U1, tmp_path)
    assert probe.try_acquire()
    probe.release()


def test_gpu_that_becomes_busy_during_the_window_is_rejected(tmp_path):
    clock = FakeClock()
    st = lambda: snap(procs=[EXTERNAL], used=2300.0) if clock.t >= 30 else snap()   # noqa: E731
    with pytest.raises(GpuBusyError):
        select_idle_gpu(FakeProvider({U1: st}), [G1], POL, lock_dir=tmp_path, clock=clock)
    assert GpuLock(U1, tmp_path).try_acquire()


def test_wait_mode_proceeds_once_idle_and_gives_up_after_max_wait(tmp_path):
    clock = FakeClock()
    st = lambda: snap(procs=[EXTERNAL], used=2300.0) if clock.t < 100 else snap()   # noqa: E731
    sel = select_idle_gpu(FakeProvider({U1: st}), [G1], POL, wait=True, lock_dir=tmp_path, clock=clock)
    assert clock.t >= 100 + 60 and sel.waited_s >= 160                          # idle only after t=100, then a full stability window
    sel.lock.release()
    clock2 = FakeClock()
    with pytest.raises(GpuBusyError) as e:
        select_idle_gpu(FakeProvider({U1: snap(procs=[EXTERNAL], used=2300.0)}), [G1], POL, wait=True, lock_dir=tmp_path, clock=clock2)
    assert e.value.report["waited_s"] >= POL.max_wait_min * 60                  # never an endless wait


def test_auto_selection_picks_the_idle_gpu_and_skips_the_busy_one(tmp_path):
    prov = FakeProvider({U1: snap(procs=[EXTERNAL], used=2300.0), U2: snap(uuid=U2, index=1)})
    sel = select_idle_gpu(prov, [G1, G2], POL, lock_dir=tmp_path, clock=FakeClock())
    assert sel.gpu.uuid == U2
    assert GpuLock(U1, tmp_path).try_acquire()                                  # the busy candidate's lock was never kept
    sel.lock.release()


def test_two_benchmarks_cannot_select_the_same_gpu(tmp_path):
    first = select_idle_gpu(FakeProvider({U1: snap()}), [G1], POL, lock_dir=tmp_path, clock=FakeClock())
    with pytest.raises(GpuBusyError) as e:
        select_idle_gpu(FakeProvider({U1: snap()}), [G1], POL, lock_dir=tmp_path, clock=FakeClock())
    assert "cooperative lock" in str(e.value)
    first.lock.release()


def test_stale_lock_file_never_blocks_and_active_locks_are_not_deleted(tmp_path):
    (tmp_path / f"{U1}.lock").write_text('{"pid": 1, "user": "ghost"}')          # leftover from a dead process: no flock held
    lk = GpuLock(U1, tmp_path)
    assert lk.try_acquire()
    path = lk.path
    lk.release()
    assert path.exists()                                                         # files are never deleted


def test_recheck_with_held_lock_does_not_fight_its_own_lock(tmp_path):
    first = select_idle_gpu(FakeProvider({U1: snap()}), [G1], POL, lock_dir=tmp_path, clock=FakeClock())
    again = select_idle_gpu(FakeProvider({U1: snap()}), [G1], IdlePolicy(stability_s=5.0), lock_dir=tmp_path, held={U1}, clock=FakeClock())
    assert again.gpu.uuid == U1
    first.lock.release()


# ------------------------------------------------------------------ contamination monitor
def _mon(state, **kw):
    return GpuMonitor(FakeProvider({U1: state}), U1, IdlePolicy(sample_interval_s=0.01), **kw)


def _wait(cond, timeout=3.0):
    t = time.time()
    while time.time() - t < timeout:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_monitor_flags_an_external_process_that_appears_and_writes_a_trace(tmp_path):
    flag = {"on": False}
    m = _mon(lambda: snap(procs=[EXTERNAL], used=2300.0) if flag["on"] else snap(), label="t0", trace_path=tmp_path / "trace.csv")
    m.start()
    time.sleep(0.1)
    assert not m.contaminated.is_set()
    flag["on"] = True
    assert _wait(m.contaminated.is_set)
    m.stop()
    assert any("external" in r for r in m.reasons) and m.summary()["contaminated"]
    text = (tmp_path / "trace.csv").read_text()
    assert text.splitlines()[0].startswith("ts,elapsed_s,gpu_uuid,label,phase") and "999999" in text


def test_monitor_ignores_the_benchmarks_own_process_tree():
    import os
    own = GpuProc(os.getpid(), 900.0, "compute")
    m = _mon(lambda: snap(used=1200.0, procs=[own]))
    m.start(); time.sleep(0.15); m.stop()
    assert not m.contaminated.is_set() and m.rows


def test_unexplained_memory_needs_two_consecutive_samples():
    m = _mon(lambda: snap(used=5000.0))
    m.start()
    assert _wait(m.contaminated.is_set)
    m.stop()
    assert "unexplained" in m.reasons[0]
    seq = iter([snap(used=5000.0)] + [snap()] * 500)                              # a single blip is not enough
    m2 = _mon(lambda: next(seq))
    m2.start(); time.sleep(0.2); m2.stop()
    assert not m2.contaminated.is_set()


def test_monitor_only_invalidates_the_measuring_phase():
    phase = {"v": "loading"}
    m = _mon(lambda: snap(procs=[EXTERNAL], used=2300.0), phase_fn=lambda: phase["v"])
    m.start(); time.sleep(0.15)
    assert not m.contaminated.is_set() and m.external_seen          # seen while loading: diagnostics only
    phase["v"] = "measuring"
    assert _wait(m.contaminated.is_set)
    m.stop()
    assert m.summary()["interference_before_measurement"]


def test_throttling_is_recorded_but_does_not_contaminate_and_a_vanished_gpu_does():
    m = _mon(lambda: snap(throttle=["hw_thermal_slowdown", "gpu_idle"], sm=1500.0))
    m.start(); time.sleep(0.15); m.stop()
    s = m.summary()
    assert not s["contaminated"] and s["hard_throttle_seen"] == ["hw_thermal_slowdown"] and s["sm_clock_mhz_min"] == 1500.0
    gone = _mon(None)
    gone.start()
    assert _wait(gone.contaminated.is_set)
    gone.stop()
    assert "unavailable" in gone.reasons[0]


# ------------------------------------------------------------------ statistics
def test_latency_stats_and_throughput_definitions():
    st = S.latency_stats([1.0, 2.0, 3.0, 4.0, 5.0])
    assert st["mean_ms"] == 3.0 and st["median_ms"] == 3.0 and st["min_ms"] == 1.0 and st["max_ms"] == 5.0
    assert st["p5_ms"] == pytest.approx(1.2) and st["p95_ms"] == pytest.approx(4.8) and st["std_ms"] == pytest.approx(1.5811, abs=1e-4)
    assert S.pairs_per_second(8 * 100, 4.0) == 200.0                           # B * N / elapsed
    assert S.reciprocal_mean_fps(5.0, 8) == 1600.0                              # 1000 * B / mean_ms
    with pytest.raises(ValueError):
        S.pairs_per_second(10, 0.0)
    with pytest.raises(ValueError):
        S.latency_stats([])


def test_trial_summary_uses_trial_level_values():
    def t(pps, med):
        return {"pairs_per_second": pps, "reciprocal_mean_fps": pps, "latency": {"median_ms": med, "mean_ms": med, "p95_ms": med * 1.1, "std_ms": 0.1},
                "memory": {"peak_allocated_mib": 400 + pps, "peak_reserved_mib": 600}}
    s = S.summarize_trials([t(100, 10), t(110, 9), t(90, 11)])
    assert s["pairs_per_second_median"] == 100 and s["latency_median_ms"] == 10 and s["peak_allocated_mib"] == 510
    assert s["pairs_per_second_cv_pct"] == pytest.approx(10.0) and s["n_trials"] == 3


# ------------------------------------------------------------------ parameters / FLOPs
def test_parameter_stats_do_not_double_count_shared_storage():
    a = nn.Linear(4, 4)
    m = nn.Sequential(a, nn.BatchNorm1d(4), nn.Linear(4, 4))
    m[2].weight = a.weight                                                       # tied weight
    m[0].bias.requires_grad = False
    st = F.parameter_stats(m)
    assert st["params_total"] == 16 + 4 + 8 + 4                                 # tied 4x4 weight once; two biases, BN affine
    assert st["params_trainable"] == st["params_total"] - 4
    assert st["buffer_elements"] == 4 + 4 + 1 and st["dtype_elements"]["float32"] == st["params_total"]


def test_flops_verified_for_conv_and_flagged_unverified_with_custom_kernels(monkeypatch):
    conv = nn.Conv2d(3, 8, 3, padding=1)
    x = torch.randn(1, 3, 16, 16)
    r = F.count_flops(lambda: conv(x))
    assert r["status"] == F.FLOPS_VERIFIED and r["flops"] == 2 * 8 * 3 * 9 * 16 * 16 and r["macs"] == r["flops"] // 2
    monkeypatch.setitem(sys.modules, "selective_scan_cuda_fake", types.ModuleType("selective_scan_cuda_fake"))
    r2 = F.count_flops(lambda: conv(x))
    assert r2["status"] == F.FLOPS_UNVERIFIED and r2["flops"] is None and r2["macs"] is None
    assert any("selective_scan_cuda_fake" in u for u in r2["unsupported"]) and r2["partial_counted_flops_not_comparable"] > 0


def test_flops_unverified_not_zero_when_nothing_is_countable():
    r = F.count_flops(lambda: torch.relu(torch.randn(4)))
    assert r["status"] == F.FLOPS_UNVERIFIED and r["flops"] is None and r["flops"] != 0


# ------------------------------------------------------------------ measurement (CPU, TEST ONLY)
def _toy():
    m = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.Conv2d(4, 1, 1)).eval()
    x = torch.randn(2, 3, 16, 16)
    return lambda: m(x)


def test_measure_reports_every_required_statistic_on_cpu():
    r = W.measure(_toy(), device="cpu", precision="fp32", batch_size=2, warmup=3, iterations=20, expected_shape=(2, 1, 16, 16))
    assert r["n_timed"] == 20 and not r["cancelled"] and r["timing_method"].endswith("TEST_ONLY") and r["memory"] is None
    assert set(r["latency"]) >= {"mean_ms", "median_ms", "std_ms", "p5_ms", "p95_ms", "min_ms", "max_ms"}
    assert r["pairs_per_second"] == pytest.approx(2 * 20 / r["elapsed_s"])       # aggregate, not a mean of per-iteration FPS
    assert r["reciprocal_mean_fps"] == pytest.approx(1000 * 2 / r["latency"]["mean_ms"])
    assert r["pairs_per_second_method"] != r["reciprocal_mean_fps_method"]


def test_measure_honours_cancellation_and_validates_the_output():
    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] > 2
    r = W.measure(_toy(), device="cpu", precision="fp32", batch_size=2, warmup=1, iterations=200, cancel_check=cancel)
    assert r["cancelled"] and 0 < r["n_timed"] < 200
    with pytest.raises(RuntimeError, match="shape"):
        W.measure(_toy(), device="cpu", precision="fp32", batch_size=2, warmup=1, iterations=2, expected_shape=(2, 1, 8, 8))
    with pytest.raises(FloatingPointError):
        W.measure(lambda: torch.full((1, 1, 2, 2), float("nan")), device="cpu", precision="fp32", batch_size=1, warmup=1, iterations=2)


def test_failures_are_classified_without_silent_fallback():
    oom = torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20 GiB")
    assert W.classify_failure(oom, "fp32")[0] == W.OOM and W.classify_failure(oom, "fp16")[0] == W.OOM
    assert W.classify_failure(RuntimeError("selective_scan has no half kernel"), "fp16")[0] == "FP16_UNSUPPORTED"
    assert W.classify_failure(FloatingPointError("non-finite"), "bf16")[0] == "BF16_UNSUPPORTED"
    assert W.classify_failure(ValueError("x"), "fp32")[0] == W.ERROR


class _AuxAdapter:
    """Model with auxiliary outputs: the final prediction is picked, auxiliary heads are not part of the timed result."""
    def forward(self, model, a, b):
        return {"aux": [model(a)], "final": model(b)}

    def get_prediction_logits(self, out):
        return out["final"]


def test_auxiliary_outputs_do_not_change_the_measured_prediction():
    m = nn.Conv2d(3, 1, 1).eval()
    a, b, ad = torch.randn(1, 3, 8, 8), torch.randn(1, 3, 8, 8), _AuxAdapter()
    r = W.measure(lambda: ad.get_prediction_logits(ad.forward(m, a, b)), device="cpu", precision="fp32", batch_size=1, warmup=1,
                  iterations=3, expected_shape=(1, 1, 8, 8))
    assert r["n_timed"] == 3


def _job(**kw):
    j = {"model": "tiny_siamese", "dataset": "levir_plus", "precision": "fp32", "batch_size": 1, "warmup": 2, "iterations": 5,
         "device": "cpu", "allow_cpu_test": True, "allow_test_model": True, "mode": "latency", "trial": 0, "seed": 0}
    j.update(kw)
    return j


def test_run_job_end_to_end_on_cpu_with_the_reference_model(tmp_path):
    phase = tmp_path / "p.phase"
    res = W.run_job(_job(phase_file=str(phase)))
    assert res["status"] == W.VALID and res["modules_in_training_mode"] == 0
    assert res["inputs"]["shape_t1"] == [1, 3, 256, 256] and res["inputs"]["labels_used"] is False and res["inputs"]["augmentation"] is False
    assert res["parameters"]["params_total"] > 0 and res["backend"]["tf32_matmul"] is False and res["backend"]["torch_compile"] is False
    assert res["checkpoint"]["status"] == "untrained" and phase.read_text() == "done"


def test_run_job_never_runs_on_cpu_without_the_test_flag_and_reports_missing_checkpoints(tmp_path):
    r = W.run_job(_job(allow_cpu_test=False))
    assert r["status"] == W.SKIPPED and "tests" in r["reason"]
    r = W.run_job(_job(checkpoint=str(tmp_path / "nope.pth")))
    assert r["status"] == W.SKIPPED and "checkpoint not found" in r["reason"] and "latency" not in r


def test_run_job_reports_fp16_failure_as_unsupported_not_as_fp32(monkeypatch):
    from cdbench.adapters.reference import TinySiameseAdapter

    def boom(self, model, a, b):
        raise RuntimeError("half precision kernel missing")
    monkeypatch.setattr(TinySiameseAdapter, "forward", boom)
    r = W.run_job(_job(precision="fp16"))
    assert r["status"] == "FP16_UNSUPPORTED" and r["precision"] == "fp16" and "half precision kernel missing" in r["reason"]
    assert "latency" not in r and "pairs_per_second" not in r


def test_run_job_reports_cuda_oom_independently_and_flops_mode(monkeypatch):
    from cdbench.adapters.reference import TinySiameseAdapter
    real = TinySiameseAdapter.forward

    def oom(self, model, a, b):
        if a.shape[0] > 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return real(self, model, a, b)
    monkeypatch.setattr(TinySiameseAdapter, "forward", oom)
    assert W.run_job(_job(batch_size=8))["status"] == W.OOM
    assert W.run_job(_job(batch_size=1))["status"] == W.VALID               # the batch size is never silently reduced
    f = W.run_job(_job(mode="flops"))
    assert f["status"] == W.VALID and f["flops"]["status"] == F.FLOPS_VERIFIED and f["flops"]["flops"] > 0


def test_synthetic_inputs_are_deterministic_and_normalised():
    a1, b1 = W.synthetic_inputs(2, (32, 32), 7, "cpu")
    a2, b2 = W.synthetic_inputs(2, (32, 32), 7, "cpu")
    assert torch.equal(a1, a2) and torch.equal(b1, b2) and not torch.equal(a1, b1)
    assert a1.shape == (2, 3, 32, 32) and a1.dtype == torch.float32
    assert a1.min() >= (0 - 0.485) / 0.229 - 1e-4 and a1.max() <= (1 - 0.406) / 0.225 + 1e-4     # [0,1] pixels after ImageNet norm


def test_e2e_measurement_includes_transfer_and_postprocessing_components():
    import numpy as np
    m = nn.Conv2d(3, 1, 1).eval()
    raw = [(np.random.randint(0, 255, (3, 16, 16), dtype=np.uint8), np.random.randint(0, 255, (3, 16, 16), dtype=np.uint8)) for _ in range(4)]
    norm = (np.zeros((1, 3, 1, 1), np.float32), np.ones((1, 3, 1, 1), np.float32))
    r = W.measure_e2e(lambda a, b: m(a) - m(b), device="cpu", raw_pairs=raw, norm=norm, batch_size=2, warmup=1, iterations=6)
    assert r["n_timed"] == 6 and r["includes_filesystem_io"] is False
    assert set(r["component_mean_ms"]) == {"prep_ms", "h2d_ms", "forward_ms", "d2h_post_ms"}
    assert sum(r["component_mean_ms"].values()) == pytest.approx(r["latency"]["mean_ms"], rel=0.2)
