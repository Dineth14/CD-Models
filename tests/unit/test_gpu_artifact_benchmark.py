"""Per-artifact benchmarking additions: candidate loading, trial aggregation (pooled FPS, status labels, architecture grouping) and report files (CPU, synthetic)."""
import csv
import json
from pathlib import Path

import pytest

from cdbench.inference_benchmark import models as M
from cdbench.inference_benchmark.gpu2_postprocess import postprocess


def _trial(label, model, trial, lat, fps_elapsed=None, status="VALID", util=(50.0, 80.0), params=1_000_000, sha="a" * 64, origin="current"):
    n = len(lat)
    el = fps_elapsed if fps_elapsed is not None else sum(lat) / 1000.0
    return {"status": status, "valid_for_summary": status == "VALID", "mode": "latency", "model": label, "model_name": model, "trial": trial, "precision": "fp32", "batch_size": 1,
            "family": "cnn", "categories": ["cnn"], "latencies_ms": lat, "n_timed": n, "elapsed_s": el, "pairs_per_second": n / el, "warmup_forwards": 50, "timing_method": "cuda_events",
            "parameters": {"params_total": params, "params_trainable": params // 2, "param_storage_bytes": params * 4, "buffer_storage_bytes": 0},
            "memory": {"baseline_allocated_mib": 10.0, "peak_allocated_mib": 50.0 + trial, "peak_reserved_mib": 64.0, "peak_minus_baseline_mib": 40.0}, "nvml_memory": {"process_used_mib": 300.0},
            "checkpoint": {"sha256": sha, "status": "trained"}, "artifact": {"origin": origin, "training_dataset": "dsifn", "dataset_protocol": "orbit_v1_x"},
            "monitor": {"util_gpu_mean": util[0], "util_gpu_max": util[1], "util_mem_mean": 10.0, "power_w_mean_measuring": 120.0, "power_w_max_measuring": 150.0,
                        "mem_used_mib_max": 400.0, "sm_clock_mhz_mean_measuring": 2000.0, "temp_c_max": 50.0}}


def _session(tmp_path, trials, warmup=50, iterations=200, smoke=False):
    d = tmp_path / "ib_x"; (d / "trials").mkdir(parents=True)
    (d / "session.json").write_text(json.dumps({"config": {"warmup": warmup, "iterations": iterations, "smoke": smoke}}))
    for i, t in enumerate(trials):
        (d / "trials" / f"{i}.json").write_text(json.dumps(t))
    return d


def test_fps_is_total_pairs_over_total_time_not_mean_of_reciprocals(tmp_path):
    lat = [1.0] * 9 + [100.0]                                       # one slow iteration: mean-of-reciprocals would overstate FPS
    d = _session(tmp_path, [_trial("m__dsifn__cur__aaaa", "m", t, lat) for t in range(3)])
    postprocess(d, "FINAL_VALID", tmp_path)
    r = list(csv.DictReader(open(d / "architecture_level_results.csv")))[0]
    assert float(r["fps_pairs_per_s"]) == pytest.approx(10 / (109 / 1000.0), rel=1e-3)
    assert float(r["latency_mean_ms"]) == pytest.approx(10.9, rel=1e-3) and r["status"] == "PRELIMINARY"      # 200 timed forwards are required for FINAL


def test_final_valid_requires_full_protocol_and_three_clean_trials(tmp_path):
    lat = [2.0] * 200
    d = _session(tmp_path, [_trial("m__dsifn__cur__aaaa", "m", t, lat) for t in range(3)])
    postprocess(d, "FINAL_VALID", tmp_path)
    assert list(csv.DictReader(open(d / "benchmark_summary.csv")))[0]["status"] == "FINAL_VALID"
    d2 = _session(tmp_path / "b", [_trial("m__dsifn__cur__aaaa", "m", t, lat, status="CONTAMINATED" if t == 2 else "VALID") for t in range(3)])
    postprocess(d2, "FINAL_VALID", tmp_path)
    assert list(csv.DictReader(open(d2 / "benchmark_summary.csv")))[0]["status"] == "PRELIMINARY"           # a contaminated trial is excluded, so only 2 clean trials remain
    d3 = _session(tmp_path / "c", [_trial("m__dsifn__cur__aaaa", "m", t, [2.0] * 100) for t in range(2)], warmup=20, iterations=100, smoke=True)
    postprocess(d3, "PRELIMINARY", tmp_path)
    assert list(csv.DictReader(open(d3 / "benchmark_summary.csv")))[0]["status"] == "PRELIMINARY"


def test_checkpoints_of_one_architecture_are_grouped_not_counted_as_architectures(tmp_path):
    ts = []
    for lab, ds, sha in (("m__dsifn__cur__a", "dsifn", "a" * 64), ("m__sysu__cur__b", "sysu", "b" * 64)):
        ts += [_trial(lab, "m", t, [2.0] * 200, sha=sha) for t in range(3)]
    ts += [_trial("n__dsifn__hist__c", "n", t, [4.0] * 200, origin="historical", params=2_000_000) for t in range(3)]
    d = _session(tmp_path, ts)
    postprocess(d, "FINAL_VALID", tmp_path)
    ck = list(csv.DictReader(open(d / "checkpoint_level_results.csv"))); ar = list(csv.DictReader(open(d / "architecture_level_results.csv")))
    assert len(ck) == 3 and len(ar) == 2
    m = next(r for r in ar if r["model_name"] == "m")
    assert m["n_checkpoints"] == "2" and m["params_identical_across_checkpoints"] == "True"


def test_unmeasured_artifacts_are_listed_with_reason_and_get_no_numbers(tmp_path):
    bad = {"status": "SKIPPED", "valid_for_summary": False, "mode": "latency", "model": "x__sysu__hist__d", "model_name": "x", "trial": 0, "reason": "checkpoint could not be loaded: size mismatch"}
    d = _session(tmp_path, [bad, _trial("m__dsifn__cur__a", "m", 0, [2.0] * 200)])
    postprocess(d, "PRELIMINARY", tmp_path)
    sk = list(csv.DictReader(open(d / "skipped_models.csv")))
    assert sk[0]["label"] == "x__sysu__hist__d" and "size mismatch" in sk[0]["reason"]
    assert all(r["model_name"] != "x" for r in csv.DictReader(open(d / "checkpoint_level_results.csv")))
    assert (d / "raw_latency.csv").exists() and (d / "benchmark_report.md").exists()


def test_artifact_candidates_load_and_missing_checkpoint_is_skipped(tmp_path):
    ck = tmp_path / "best.pth"; ck.write_bytes(b"x")
    f = tmp_path / "c.json"
    f.write_text(json.dumps([{"label": "bit_cd__dsifn__cur__abcd1234", "model_name": "bit_cd", "dataset": "dsifn", "checkpoint": str(ck), "checkpoint_sha256": "ab" * 32},
                             {"label": "bit_cd__sysu__cur__ffff0000", "model_name": "bit_cd", "dataset": "sysu", "checkpoint": str(tmp_path / "missing.pth")},
                             {"label": "nope__a", "model_name": "no_such_model", "checkpoint": str(ck)}]))
    run, skip = M.load_artifact_candidates(f)
    assert [c.name for c in run] == ["bit_cd__dsifn__cur__abcd1234"] and run[0].model_name == "bit_cd" and run[0].checkpoint_sha256 == "ab" * 32
    assert {c.name: c.skip_reason for c in skip}["bit_cd__sysu__cur__ffff0000"].startswith("checkpoint not found")
    assert "unknown registry model" in {c.name: c.skip_reason for c in skip}["nope__a"]
