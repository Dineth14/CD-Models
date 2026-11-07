"""Turn one per-artifact benchmark session into the required result tables and figures (real measurements only).

Reads <session>/trials/*.json written by cdbench.inference_benchmark.runner; writes into the same session directory:
benchmark_summary.csv/.json (architecture level, the headline table), checkpoint_level_results.csv, architecture_level_results.csv, raw_latency.csv,
gpu_telemetry.csv, hardware_info.json, skipped_models.csv, benchmark_report.md and figures/*.{pdf,png}.

Status labels: FINAL_VALID needs the full protocol (>=50 warm-up, >=200 timed, >=3 uncontaminated trials) for that checkpoint; anything else that
produced at least one uncontaminated trial is PRELIMINARY.  Skipped / failed / contaminated artifacts are listed with the reason and never given numbers.
"""
from __future__ import annotations

import csv
import json
import shutil
import statistics
from collections import defaultdict
from pathlib import Path


def _read_trials(sdir: Path) -> list[dict]:
    out = []
    for f in sorted((sdir / "trials").glob("*.json")):
        try:
            out.append(json.loads(f.read_text()))
        except Exception:
            continue
    return out


def _agg(trials: list[dict], stage_label: str, protocol: dict) -> dict:
    """Aggregate the VALID latency trials of one checkpoint."""
    lat = [t for t in trials if t.get("mode") == "latency" and t.get("status") == "VALID" and t.get("valid_for_summary")]
    r0 = lat[0]
    allms = [x for t in lat for x in t["latencies_ms"]]
    s = sorted(allms)
    pct = lambda p: s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]
    tot_pairs = sum(t["n_timed"] * t["batch_size"] for t in lat)
    tot_s = sum(t["elapsed_s"] for t in lat)
    fps_trials = [t["pairs_per_second"] for t in lat]
    mem = [t["memory"] for t in lat if t.get("memory")]
    mon = [t["monitor"] for t in lat]
    num = lambda xs: [x for x in xs if x is not None]
    mean = lambda xs: (sum(xs) / len(xs)) if xs else None
    full = (protocol["warmup"] >= 50 and protocol["iterations"] >= 200 and len(lat) >= 3 and not protocol.get("smoke")
            and all(t["n_timed"] >= 200 and t.get("warmup_forwards", 0) >= 50 for t in lat))      # what was actually completed, not just what was configured
    p = r0["parameters"]
    nv = [t.get("nvml_memory", {}).get("process_used_mib") for t in lat]
    return {
        "model_name": r0["model_name"], "label": r0["model"], "family": r0.get("family"), "categories": "|".join(r0.get("categories") or []),
        "origin": (r0.get("artifact") or {}).get("origin"), "training_dataset": (r0.get("artifact") or {}).get("training_dataset"),
        "dataset_protocol": (r0.get("artifact") or {}).get("dataset_protocol"), "checkpoint_sha256": (r0.get("checkpoint") or {}).get("sha256"),
        "params_M": p["params_total"] / 1e6, "trainable_params_M": p["params_trainable"] / 1e6, "param_buffer_storage_MiB": (p["param_storage_bytes"] + p["buffer_storage_bytes"]) / 2 ** 20,
        "n_valid_trials": len(lat), "n_timed_total": len(allms), "fps_pairs_per_s": tot_pairs / tot_s, "fps_trial_min": min(fps_trials), "fps_trial_max": max(fps_trials),
        "fps_between_trial_cv_pct": (100 * statistics.stdev(fps_trials) / statistics.fmean(fps_trials)) if len(fps_trials) > 1 else None,
        "latency_mean_ms": statistics.fmean(allms), "latency_median_ms": pct(50), "latency_p5_ms": pct(5), "latency_p95_ms": pct(95),
        "latency_std_ms": statistics.stdev(allms) if len(allms) > 1 else 0.0,
        "baseline_allocated_MiB": mean(num([m["baseline_allocated_mib"] for m in mem])), "peak_allocated_MiB": max([m["peak_allocated_mib"] for m in mem], default=None),
        "peak_reserved_MiB": max([m["peak_reserved_mib"] for m in mem], default=None), "incremental_inference_MiB": mean(num([m["peak_minus_baseline_mib"] for m in mem])),
        "nvml_process_MiB_max": max(num(nv), default=None), "gpu_util_mean_pct": mean(num([m["util_gpu_mean"] for m in mon])),
        "gpu_util_peak_pct": max(num([m["util_gpu_max"] for m in mon]), default=None), "mem_ctrl_util_mean_pct": mean(num([m["util_mem_mean"] for m in mon])),
        "power_mean_W": mean(num([m["power_w_mean_measuring"] for m in mon])), "power_max_W": max(num([m["power_w_max_measuring"] for m in mon]), default=None),
        "device_mem_used_max_MiB": max(num([m["mem_used_mib_max"] for m in mon]), default=None), "sm_clock_mean_MHz": mean(num([m["sm_clock_mhz_mean_measuring"] for m in mon])),
        "temp_c_max": max(num([m["temp_c_max"] for m in mon]), default=None), "status": "FINAL_VALID" if full else "PRELIMINARY",
        "timing_method": r0.get("timing_method"), "warmup": r0.get("warmup_forwards"),
    }


def _write_csv(path: Path, rows: list[dict], cols: list[str] | None = None) -> None:
    cols = cols or (list(rows[0]) if rows else [])
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k))) for k in cols})


def postprocess(sdir: Path, stage_label: str, repo_root: Path) -> dict:
    sdir = Path(sdir)
    trials = _read_trials(sdir)
    session = json.loads((sdir / "session.json").read_text()) if (sdir / "session.json").exists() else {}
    protocol = session.get("protocol") or {}
    cfg = session.get("config") or {}
    protocol = {"warmup": cfg.get("warmup", protocol.get("warmup", 0)), "iterations": cfg.get("iterations", protocol.get("iterations", 0)),
                "smoke": cfg.get("smoke", protocol.get("smoke", stage_label == "PRELIMINARY"))}
    if stage_label == "PRELIMINARY":
        protocol["smoke"] = True
    by = defaultdict(list)
    for t in trials:
        by[t["model"]].append(t)
    ckpt_rows, skipped = [], []
    for label, ts in sorted(by.items()):
        valid = [t for t in ts if t.get("mode") == "latency" and t.get("status") == "VALID" and t.get("valid_for_summary")]
        if valid:
            ckpt_rows.append(_agg(ts, stage_label, protocol))
        else:
            st = sorted({t.get("status") for t in ts})
            skipped.append({"label": label, "model_name": ts[0].get("model_name"), "statuses": "|".join(map(str, st)), "reason": "; ".join(sorted({str(t.get("reason"))[:300] for t in ts if t.get("reason")}))})
    # architecture level: pool checkpoint-level rows of the same registry model (checkpoints of one architecture are NOT separate architectures)
    arch = defaultdict(list)
    for r in ckpt_rows:
        arch[r["model_name"]].append(r)
    arch_rows = []
    for m, rs in sorted(arch.items()):
        rep = sorted(rs, key=lambda r: (r["origin"] != "current", r["label"]))[0]
        fps = [r["fps_pairs_per_s"] for r in rs]
        a = dict(rep)
        a.update(n_checkpoints=len(rs), fps_pairs_per_s=statistics.median(fps), fps_checkpoint_min=min(fps), fps_checkpoint_max=max(fps),
                 params_identical_across_checkpoints=len({round(r["params_M"], 6) for r in rs}) == 1, representative_label=rep["label"],
                 status="FINAL_VALID" if all(r["status"] == "FINAL_VALID" for r in rs) else "PRELIMINARY")
        for k in ("latency_mean_ms", "latency_median_ms", "latency_p95_ms", "peak_allocated_MiB", "gpu_util_mean_pct"):
            xs = [r[k] for r in rs if r.get(k) is not None]
            a[k] = statistics.median(xs) if xs else None
        a["gpu_util_peak_pct"] = max([r["gpu_util_peak_pct"] for r in rs if r.get("gpu_util_peak_pct") is not None], default=None)
        arch_rows.append(a)
    plan_skips = repo_root / "results" / "inference_benchmarks" / sdir.parent.name / "skipped_models.csv"
    sk_cols = ["label", "model_name", "statuses", "reason"]
    _write_csv(sdir / "skipped_models.csv", skipped, sk_cols)
    if plan_skips.exists():
        shutil.copyfile(plan_skips, sdir / "skipped_before_launch.csv")
    _write_csv(sdir / "checkpoint_level_results.csv", ckpt_rows)
    _write_csv(sdir / "architecture_level_results.csv", arch_rows)
    head = ["model_name", "family", "params_M", "fps_pairs_per_s", "latency_mean_ms", "latency_p95_ms", "peak_allocated_MiB", "gpu_util_mean_pct", "gpu_util_peak_pct", "status"]
    summary = [{**{k: r.get(k) for k in head}, "type": r["categories"] or r["family"]} for r in arch_rows]
    _write_csv(sdir / "benchmark_summary.csv", summary, ["model_name", "type"] + head[2:])
    (sdir / "benchmark_summary.json").write_text(json.dumps({"stage_label": stage_label, "session": sdir.name, "rows": summary}, indent=1, default=str))
    with open(sdir / "raw_latency.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "model_name", "trial", "iteration", "latency_ms"])
        for t in trials:
            if t.get("mode") == "latency" and t.get("status") == "VALID" and t.get("valid_for_summary"):
                for i, x in enumerate(t["latencies_ms"]):
                    w.writerow([t["model"], t["model_name"], t["trial"], i, round(x, 5)])
    if (sdir / "gpu_monitoring.csv").exists():
        shutil.copyfile(sdir / "gpu_monitoring.csv", sdir / "gpu_telemetry.csv")
    if (sdir / "hardware_environment.json").exists():
        shutil.copyfile(sdir / "hardware_environment.json", sdir / "hardware_info.json")
    figs = _figures(sdir, arch_rows)
    (sdir / "benchmark_report.md").write_text(_report(sdir, stage_label, protocol, arch_rows, ckpt_rows, skipped, trials, figs))
    print(f"postprocess: {len(ckpt_rows)} checkpoints / {len(arch_rows)} architectures with valid measurements, {len(skipped)} without; files in {sdir}")
    return {"checkpoints": len(ckpt_rows), "architectures": len(arch_rows), "skipped": len(skipped)}


def _figures(sdir: Path, rows: list[dict]) -> list[str]:
    if not rows:
        return []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:                                   # noqa: BLE001
        (sdir / "figures_error.txt").write_text(f"{type(e).__name__}: {e}\n")
        return []
    fd = sdir / "figures"
    fd.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
    names = []

    def bar(key, ylabel, fname, color, logy=False):
        rs = sorted([r for r in rows if r.get(key) is not None], key=lambda r: -r[key])
        if not rs:
            return
        fig, ax = plt.subplots(figsize=(max(5, 0.28 * len(rs) + 1.5), 3.2))
        ax.bar(range(len(rs)), [r[key] for r in rs], color=color, edgecolor="none")
        ax.set_xticks(range(len(rs)))
        ax.set_xticklabels([r["model_name"] for r in rs], rotation=60, ha="right")
        ax.set_ylabel(ylabel)
        if logy:
            ax.set_yscale("log")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(fd / f"{fname}.{ext}", dpi=300)
        plt.close(fig)
        names.append(fname)

    bar("fps_pairs_per_s", "Throughput (image pairs / s)", "fig1_fps", "#3b6ea5")
    bar("latency_mean_ms", "Mean latency (ms)", "fig2_latency", "#c0763a")
    bar("peak_allocated_MiB", "Peak allocated VRAM (MiB)", "fig3_peak_vram", "#5a9a6a")
    bar("gpu_util_mean_pct", "Mean GPU utilisation (%)", "fig4_gpu_utilisation", "#8a6aa8")
    pts = [r for r in rows if r.get("peak_allocated_MiB") and r.get("fps_pairs_per_s")]
    if pts:
        fig, ax = plt.subplots(figsize=(4.6, 3.4))
        ax.scatter([r["peak_allocated_MiB"] for r in pts], [r["fps_pairs_per_s"] for r in pts], s=14, color="#3b6ea5")
        for r in pts:
            ax.annotate(r["model_name"], (r["peak_allocated_MiB"], r["fps_pairs_per_s"]), fontsize=5.5, xytext=(2, 2), textcoords="offset points")
        ax.set_xlabel("Peak allocated VRAM (MiB)")
        ax.set_ylabel("Throughput (image pairs / s)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(fd / f"fig5_fps_vs_vram.{ext}", dpi=300)
        plt.close(fig)
        names.append("fig5_fps_vs_vram")
    return names


def _report(sdir, stage_label, protocol, arch_rows, ckpt_rows, skipped, trials, figs) -> str:
    hw = {}
    try:
        hw = json.loads((sdir / "hardware_environment.json").read_text())
    except Exception:
        pass
    gpu = (hw.get("gpu") or {})
    contaminated = [t for t in trials if t.get("status") == "CONTAMINATED"]
    f = lambda x, n=2: "" if x is None else f"{x:.{n}f}"
    L = [f"# GPU benchmark report: {sdir.name}", "", f"**Label: {stage_label}.** Protocol: batch 1, 256x256 bi-temporal RGB pair, FP32 (TF32 off), eager, `torch.inference_mode`, CUDA-event timing, "
         f"{protocol['warmup']} warm-up / {protocol['iterations']} timed forwards per trial; one process per measurement. One sample = one complete T1/T2 pair. "
         "Throughput = total timed pairs / total synchronised wall-clock time of the timed loops (not a mean of reciprocals). Only trained checkpoints are measured.", "",
         f"GPU: {gpu.get('name')} `{gpu.get('uuid')}`; contaminated trials excluded: {len(contaminated)}; artifacts with valid measurements: {len(ckpt_rows)} "
         f"({len(arch_rows)} architectures); artifacts without: {len(skipped)}.", "",
         "GPU utilisation is a sampled hardware diagnostic (NVML, ~0.3 s), not an efficiency metric; rank by throughput, latency and memory.", "",
         "## Architecture level", "", "| Model | Type | Params M | FPS | Mean ms | P95 ms | Peak alloc MiB | GPU util mean % | GPU util peak % | #ckpt | Status |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in sorted(arch_rows, key=lambda r: -r["fps_pairs_per_s"]):
        L.append(f"| {r['model_name']} | {r['categories'] or r['family']} | {f(r['params_M'])} | {f(r['fps_pairs_per_s'], 1)} | {f(r['latency_mean_ms'], 3)} | {f(r['latency_p95_ms'], 3)} | "
                 f"{f(r['peak_allocated_MiB'], 1)} | {f(r['gpu_util_mean_pct'], 1)} | {f(r['gpu_util_peak_pct'], 0)} | {r['n_checkpoints']} | {r['status']} |")
    L += ["", "## Checkpoint level", "", "| Checkpoint | Origin | Training dataset | Protocol | FPS | Mean ms | Peak alloc MiB | sha256 | Status |", "|---|---|---|---|---:|---:|---:|---|---|"]
    for r in sorted(ckpt_rows, key=lambda r: (r["model_name"], r["label"])):
        L.append(f"| {r['label']} | {r['origin']} | {r['training_dataset']} | {r['dataset_protocol']} | {f(r['fps_pairs_per_s'], 1)} | {f(r['latency_mean_ms'], 3)} | {f(r['peak_allocated_MiB'], 1)} | `{(r['checkpoint_sha256'] or '')[:12]}` | {r['status']} |")
    L += ["", "Historical checkpoints were trained under legacy dataset protocols, not `orbit_v1`; speed numbers are comparable, their accuracy is not.", "", "## Not measured", "", "| Artifact | Registry model | Status | Reason |", "|---|---|---|---|"]
    L += [f"| {s['label']} | {s['model_name']} | {s['statuses']} | {s['reason'].replace('|', '/')[:220]} |" for s in skipped]
    L += ["", "## Figures", ""] + [f"* `figures/{n}.pdf` / `.png`" for n in figs]
    return "\n".join(L) + "\n"
