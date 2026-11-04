"""Latency / throughput statistics.

Definitions (one sample == one bi-temporal image pair)
------------------------------------------------------
* ``pairs_per_second``       = (batch_size * n_timed_forwards) / total_measured_elapsed_seconds.  This is the aggregate
                               throughput; it is NOT the mean of per-iteration FPS values.
* ``reciprocal_mean_fps``    = 1000 * batch_size / mean_latency_ms.  A different estimator, always labelled as such.
* trial level statistics     summarise one independent measurement trial; across-trial statistics use the trial values as the
                               replicates.  Repeated timed forwards inside a trial are not independent experiments.
"""
from __future__ import annotations

import math
import statistics


def percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolation percentile (q in [0, 100]) of an already sorted list."""
    if not sorted_vals:
        raise ValueError("percentile of an empty list")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def latency_stats(latencies_ms: list[float]) -> dict:
    v = sorted(float(x) for x in latencies_ms)
    if not v:
        raise ValueError("no latency samples")
    return {"n": len(v), "mean_ms": statistics.fmean(v), "median_ms": percentile(v, 50),
            "std_ms": statistics.stdev(v) if len(v) > 1 else 0.0, "p5_ms": percentile(v, 5), "p95_ms": percentile(v, 95),
            "min_ms": v[0], "max_ms": v[-1]}


def pairs_per_second(total_pairs: int, elapsed_s: float) -> float:
    if elapsed_s <= 0:
        raise ValueError("elapsed time must be positive")
    return total_pairs / elapsed_s


def reciprocal_mean_fps(mean_latency_ms: float, batch_size: int) -> float:
    return 1000.0 * batch_size / mean_latency_ms


def _med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def summarize_trials(trials: list[dict]) -> dict:
    """Aggregate the VALID trials of one (model, precision, batch size, GPU).  ``trials`` are worker result dicts."""
    pps = [t["pairs_per_second"] for t in trials]
    med = [t["latency"]["median_ms"] for t in trials]
    out = {
        "n_trials": len(trials),
        "pairs_per_second_median": _med(pps), "pairs_per_second_min": min(pps), "pairs_per_second_max": max(pps),
        "latency_median_ms": _med(med), "latency_mean_ms": _med([t["latency"]["mean_ms"] for t in trials]),
        "latency_p95_ms": _med([t["latency"]["p95_ms"] for t in trials]),
        "latency_p95_ms_worst_trial": max(t["latency"]["p95_ms"] for t in trials),
        "latency_std_ms_median": _med([t["latency"]["std_ms"] for t in trials]),
        "reciprocal_mean_fps_median": _med([t.get("reciprocal_mean_fps") for t in trials]),
        "peak_allocated_mib": max((t["memory"]["peak_allocated_mib"] for t in trials if t.get("memory")), default=None),
        "peak_reserved_mib": max((t["memory"]["peak_reserved_mib"] for t in trials if t.get("memory")), default=None),
    }
    out["pairs_per_second_cv_pct"] = (100 * statistics.stdev(pps) / statistics.fmean(pps)) if len(pps) > 1 else None
    out["latency_median_range_pct"] = (100 * (max(med) - min(med)) / statistics.median(med)) if len(med) > 1 else None
    return out
