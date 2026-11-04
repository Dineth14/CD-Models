"""Aggregation, rankings, markdown report and figures for an inference-benchmark session.

Only trials whose status is VALID *and* that were not contaminated enter any number here.  Failed, skipped, unsupported and
contaminated trials stay on disk as diagnostics and appear only as a status (never as a numeric result).  Results from
different GPU models are never ranked together.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from cdbench.utils.io import read_json, write_json

from .stats import summarize_trials
from .worker import VALID

CONTAMINATED = "CONTAMINATED"
RESULT_COLUMNS = [
    "session", "mode", "model", "family", "gpu_name", "gpu_uuid", "precision", "batch_size", "validity", "reason",
    "n_valid_trials", "n_contaminated_trials", "params_m", "trainable_params_m", "gflops", "gmacs", "flops_status",
    "latency_median_ms", "latency_mean_ms", "latency_p95_ms", "pairs_per_second", "pairs_per_second_min", "pairs_per_second_max",
    "pairs_per_second_cv_pct", "reciprocal_mean_fps", "peak_allocated_mib", "peak_reserved_mib", "peak_minus_baseline_mib",
    "baseline_allocated_mib", "checkpoint_status", "checkpoint_sha256", "input_source", "timing_method", "sm_clock_mhz_min",
    "sm_clock_mhz_max", "temp_c_max", "hard_throttle_seen"]

# family -> (colour, marker).  Colours are slots 1-5 of the documented categorical order (blue, orange, aqua, magenta, yellow);
# the marker is a second encoding so identity never rests on colour alone (print / colour-vision deficiency).
FAMILY_STYLE = {"cnn": ("#2a78d6", "o"), "transformer": ("#eb6834", "s"), "mamba": ("#1baf7a", "^"),
                "edge_aware": ("#e87ba4", "D"), "foundation": ("#eda100", "P")}
_FALLBACK = ("#6250d6", "X")


def load_records(sdir: Path) -> list[dict]:
    out = []
    for f in sorted((Path(sdir) / "trials").glob("*.json")):
        try:
            out.append(read_json(f))
        except Exception:
            continue
    return out


def _gpu_name(sdir: Path) -> str:
    p = Path(sdir) / "hardware_environment.json"
    return (read_json(p).get("gpu") or {}).get("name", "unknown") if p.exists() else "unknown"


def summarize(sdir: Path, records: list[dict] | None = None) -> list[dict]:
    sdir = Path(sdir)
    records = load_records(sdir) if records is None else records
    sess = read_json(sdir / "session.json") if (sdir / "session.json").exists() else {}
    planned = (sess.get("config") or {}).get("trials", 3)
    protocol_ok = sess.get("meets_protocol", False)
    gpu = _gpu_name(sdir)
    by = defaultdict(list)
    for r in records:
        by[(r["model"], r["precision"], r["batch_size"], r["mode"])].append(r)
    flops = {r["model"]: r for r in records if r.get("mode") == "flops" and r.get("status") == VALID}
    rows = []
    for (model, prec, B, mode), recs in sorted(by.items()):
        if mode == "flops":
            continue
        valid = [r for r in recs if r.get("status") == VALID and r.get("valid_for_summary")]
        bad = [r for r in recs if r.get("status") != VALID]
        contaminated = [r for r in recs if r.get("status") == CONTAMINATED]
        ref = (valid or recs)[0]
        params = next((r["parameters"] for r in recs if r.get("parameters")), {})
        row = {"session": sess.get("session", sdir.name), "mode": mode, "model": model, "family": ref.get("family", ""), "gpu_name": gpu,
               "gpu_uuid": ref.get("gpu_uuid"), "precision": prec, "batch_size": B, "n_valid_trials": len(valid),
               "n_contaminated_trials": len(contaminated),
               "params_m": params.get("params_total", 0) / 1e6 if params else None,
               "trainable_params_m": params.get("params_trainable", 0) / 1e6 if params else None,
               "checkpoint_status": (ref.get("checkpoint") or {}).get("status"), "checkpoint_sha256": (ref.get("checkpoint") or {}).get("sha256"),
               "input_source": (ref.get("inputs") or {}).get("source"), "timing_method": ref.get("timing_method")}
        fl = (flops.get(model) or {}).get("flops")
        if fl:
            row["flops_status"] = fl["status"]
            row["gflops"] = None if fl["flops"] is None else fl["flops"] / 1e9
            row["gmacs"] = None if fl["macs"] is None else fl["macs"] / 1e9
        if valid:
            s = summarize_trials(valid)
            mem = [r["memory"] for r in valid if r.get("memory")]
            mon = [r.get("monitor") or {} for r in valid]
            row.update(latency_median_ms=s["latency_median_ms"], latency_mean_ms=s["latency_mean_ms"], latency_p95_ms=s["latency_p95_ms"],
                       pairs_per_second=s["pairs_per_second_median"], pairs_per_second_min=s["pairs_per_second_min"],
                       pairs_per_second_max=s["pairs_per_second_max"], pairs_per_second_cv_pct=s["pairs_per_second_cv_pct"],
                       reciprocal_mean_fps=s["reciprocal_mean_fps_median"], peak_allocated_mib=s["peak_allocated_mib"],
                       peak_reserved_mib=s["peak_reserved_mib"],
                       peak_minus_baseline_mib=max((m["peak_minus_baseline_mib"] for m in mem), default=None),
                       baseline_allocated_mib=max((m["baseline_allocated_mib"] for m in mem), default=None),
                       sm_clock_mhz_min=min((m["sm_clock_mhz_min"] for m in mon if m.get("sm_clock_mhz_min") is not None), default=None),
                       sm_clock_mhz_max=max((m["sm_clock_mhz_max"] for m in mon if m.get("sm_clock_mhz_max") is not None), default=None),
                       temp_c_max=max((m["temp_c_max"] for m in mon if m.get("temp_c_max") is not None), default=None),
                       hard_throttle_seen="|".join(sorted({t for m in mon for t in m.get("hard_throttle_seen", [])})))
            if not protocol_ok:
                row["validity"] = "SMOKE_NOT_RANKED"
            elif len(valid) >= planned:
                row["validity"] = "VALID"
            else:
                row["validity"] = f"PARTIAL ({len(valid)}/{planned})"
        else:
            st = (bad or recs)[-1]
            row["validity"] = st.get("status", "NO_VALID_TRIAL")
            row["reason"] = (st.get("reason") or "")[:300]
        rows.append(row)
    return rows


def rank(rows: list[dict], *, mode="latency", precision, batch_size, key, reverse) -> list[dict]:
    sel = [r for r in rows if r["mode"] == mode and r["validity"] == "VALID" and r["precision"] == precision
           and r["batch_size"] == batch_size and r.get(key) is not None]
    return sorted(sel, key=lambda r: r[key], reverse=reverse)


def rankings(rows: list[dict]) -> dict:
    """Per GPU model (never mixed): title -> ranked rows."""
    out = {}
    for gpu in sorted({r["gpu_name"] for r in rows}):
        g = [r for r in rows if r["gpu_name"] == gpu]
        out[gpu] = {
            "Highest FP32 batch-1 throughput (pairs/s)": rank(g, precision="fp32", batch_size=1, key="pairs_per_second", reverse=True),
            "Lowest FP32 batch-1 latency (ms, median)": rank(g, precision="fp32", batch_size=1, key="latency_median_ms", reverse=False),
            "Lowest FP32 batch-1 peak inference GPU memory (MiB allocated)": rank(g, precision="fp32", batch_size=1, key="peak_allocated_mib", reverse=False),
            "Highest FP16 batch-1 throughput (pairs/s)": rank(g, precision="fp16", batch_size=1, key="pairs_per_second", reverse=True),
            "Highest FP32 batch-8 throughput (pairs/s)": rank(g, precision="fp32", batch_size=8, key="pairs_per_second", reverse=True)}
    return out


def _f(v, nd=2):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, RESULT_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def render_markdown(sdir: Path, rows: list[dict], records: list[dict], skipped, runnable) -> str:
    sdir = Path(sdir)
    sess = read_json(sdir / "session.json") if (sdir / "session.json").exists() else {}
    hw = read_json(sdir / "hardware_environment.json") if (sdir / "hardware_environment.json").exists() else {}
    gpu = hw.get("gpu") or {}
    cfg = sess.get("config") or {}
    L = [f"# Inference benchmark - {sess.get('session', sdir.name)}", "",
         f"* Status: **{sess.get('status', '?')}**; protocol-compliant: **{sess.get('meets_protocol')}**"
         + ("" if sess.get("meets_protocol") else " (smoke / reduced run: labelled `SMOKE_NOT_RANKED`, excluded from rankings)"),
         f"* GPU: {gpu.get('name', '?')} `{gpu.get('uuid', '?')}` ({_f(gpu.get('mem_total_mib'), 0)} MiB, driver {gpu.get('driver')}); host {hw.get('host')}",
         f"* Plan: precisions {cfg.get('precisions')}, batch sizes {cfg.get('batch_sizes')}, {cfg.get('trials')} trial(s) x {cfg.get('iterations')} timed forwards "
         f"after {cfg.get('warmup')} warm-up, input 1x2x3x256x256 ({cfg.get('inputs')}), seed {cfg.get('seed')}",
         "* Timing: CUDA events per forward; throughput = pairs / synchronised wall-clock of the timed loop (see docs/INFERENCE_BENCHMARK_PROTOCOL.md)",
         "* GPU telemetry sampled ~1/s during every trial; any trial in which another workload appeared during measurement is `CONTAMINATED` and excluded.", ""]
    n_cont = sum(1 for r in records if r.get("status") == CONTAMINATED)
    L += [f"Trials recorded: {len(records)}; contaminated (excluded): {n_cont}.", ""]
    valid_rows = [r for r in rows if r["validity"] in ("VALID", "SMOKE_NOT_RANKED") or r["validity"].startswith("PARTIAL")]
    if valid_rows:
        L += ["## Results (median over valid trials)", "",
              "| Model | Family | Mode | Params (M) | Train. (M) | GFLOPs | Batch | Prec. | Latency (ms) | P95 (ms) | Pairs/s | Peak alloc (MiB) | Peak reserved (MiB) | GPU | Checkpoint | Validity |",
              "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|"]
        for r in valid_rows:
            gf = r.get("gflops")
            fl = _f(gf, 1) if gf is not None else (r.get("flops_status") or "n/a")
            L.append(f"| {r['model']} | {r['family']} | {r['mode']} | {_f(r['params_m'], 2)} | {_f(r['trainable_params_m'], 2)} | {fl} | {r['batch_size']} | {r['precision']} | "
                     f"{_f(r.get('latency_median_ms'), 3)} | {_f(r.get('latency_p95_ms'), 3)} | {_f(r.get('pairs_per_second'), 1)} | "
                     f"{_f(r.get('peak_allocated_mib'), 0)} | {_f(r.get('peak_reserved_mib'), 0)} | {r['gpu_name']} | {r.get('checkpoint_status')} | {r['validity']} |")
        L.append("")
    failed = [r for r in rows if r not in valid_rows]
    if failed:
        L += ["## Configurations without a valid result (no numbers reported)", "", "| Model | Precision | Batch | Mode | Status | Reason |", "|---|---|---:|---|---|---|"]
        L += [f"| {r['model']} | {r['precision']} | {r['batch_size']} | {r['mode']} | {r['validity']} | {(r.get('reason') or '').replace('|', '/')[:200]} |" for r in failed]
        L.append("")
    for gpu_name, groups in rankings(rows).items():
        if any(groups.values()):
            L += [f"## Rankings on {gpu_name}", "(only protocol-compliant, fully valid configurations; GPU models are never mixed)", ""]
            for title, ranked in groups.items():
                if ranked:
                    L += [f"### {title}", "", "| # | Model | Value |", "|---:|---|---:|"]
                    key = {"throughput": "pairs_per_second", "latency": "latency_median_ms", "memory": "peak_allocated_mib"}[
                        "throughput" if "throughput" in title else "latency" if "latency" in title else "memory"]
                    L += [f"| {i} | {r['model']} | {_f(r[key], 2)} |" for i, r in enumerate(ranked, 1)]
                    L.append("")
    L += ["## Models", "", f"Benchmarked: {', '.join(c.name for c in runnable) or '-'}", ""]
    if skipped:
        L += ["Skipped before launch:", ""] + [f"* `{c.name}`: {c.skip_reason}" for c in skipped] + [""]
    conta = [r for r in records if r.get("status") == CONTAMINATED]
    if conta:
        L += ["## Contaminated trials (diagnostics kept, excluded from every table)", ""]
        L += [f"* `{r['trial_label']}`: {(r.get('reason') or '')[:200]}" for r in conta] + [""]
    L += ["## Limits of this benchmark", "",
          "* GPU idleness is a policy check, not a guarantee of exclusive access; see docs/GPU_IDLE_DETECTION.md.",
          "* FLOPs are `FLOPS_UNVERIFIED` for models using custom CUDA kernels (e.g. Mamba selective scan).",
          "* Results are valid for the GPU model, driver and software environment recorded above only.", ""]
    return "\n".join(L)


def make_figures(rows: list[dict], out: Path) -> list[str]:
    """IEEE-column-sized figures (PNG + PDF).  Only fully valid, protocol-compliant rows are drawn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from matplotlib.lines import Line2D
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#dcdcd8", "grid.linewidth": 0.4,
                         "savefig.dpi": 300, "figure.dpi": 150})
    ink, edge = "#0b0b0b", "#333333"
    made: list[str] = []

    def style(f):
        return FAMILY_STYLE.get(f, _FALLBACK)

    def legend(ax, fams, loc="lower right"):
        h = [Line2D([0], [0], marker=style(f)[1], color="none", markerfacecolor=style(f)[0], markeredgecolor=edge, markersize=5, label=f) for f in fams]
        ax.legend(handles=h, loc=loc, frameon=False, fontsize=6.5, title="family", title_fontsize=6.5)

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
        plt.close(fig)
        made.append(name)

    for gpu in sorted({r["gpu_name"] for r in rows}):
        tag = "" if len({r["gpu_name"] for r in rows}) == 1 else "_" + "".join(c for c in gpu if c.isalnum())
        base = [r for r in rows if r["gpu_name"] == gpu and r["validity"] == "VALID" and r["mode"] == "latency"]
        b1 = [r for r in base if r["precision"] == "fp32" and r["batch_size"] == 1]
        for name, key, label, rev in (("fps_by_model", "pairs_per_second", "Throughput, FP32, batch 1 (pairs/s)", True),
                                      ("latency_by_model", "latency_median_ms", "Median latency, FP32, batch 1 (ms)", False),
                                      ("vram_by_model", "peak_allocated_mib", "Peak inference GPU memory, FP32, batch 1 (MiB)", False)):
            data = sorted([r for r in b1 if r.get(key) is not None], key=lambda r: r[key], reverse=not rev)
            if not data:
                continue
            fig, ax = plt.subplots(figsize=(3.5, max(1.6, 0.17 * len(data) + 0.7)))
            ax.barh([r["model"] for r in data], [r[key] for r in data], height=0.72, color=[style(r["family"])[0] for r in data],
                    edgecolor=edge, linewidth=0.4)
            for i, r in enumerate(data):
                ax.text(r[key], i, f" {r[key]:.1f}", va="center", ha="left", fontsize=6, color=ink)
            ax.set_xlabel(label)
            ax.grid(axis="y", visible=False)
            ax.margins(x=0.15)
            legend(ax, sorted({r["family"] for r in data}))
            save(fig, name + tag)
        for name, xkey, xlabel, xlog in (("fps_vs_params", "params_m", "Parameters (M)", True), ("fps_vs_memory", "peak_allocated_mib", "Peak inference GPU memory (MiB)", True)):
            data = [r for r in b1 if r.get(xkey) and r.get("pairs_per_second")]
            if not data:
                continue
            fig, ax = plt.subplots(figsize=(3.5, 2.6))
            for r in data:
                c, m = style(r["family"])
                ax.scatter(r[xkey], r["pairs_per_second"], s=22, c=c, marker=m, edgecolors=edge, linewidths=0.4, zorder=3)
                ax.annotate(r["model"], (r[xkey], r["pairs_per_second"]), xytext=(3, 2), textcoords="offset points", fontsize=5.5, color=ink)
            if xlog:
                ax.set_xscale("log")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Throughput (pairs/s)")
            legend(ax, sorted({r["family"] for r in data}), loc="best")
            save(fig, name + tag)
        bybatch = defaultdict(dict)
        for r in base:
            if r["precision"] == "fp32" and r.get("pairs_per_second"):
                bybatch[r["model"]][r["batch_size"]] = r
        multi = {m: d for m, d in bybatch.items() if len(d) >= 2}
        if multi:
            fig, ax = plt.subplots(figsize=(3.5, 2.8))
            for m, d in sorted(multi.items()):
                bs = sorted(d)
                c, mk = style(next(iter(d.values()))["family"])
                ax.plot(bs, [d[b]["pairs_per_second"] for b in bs], marker=mk, color=c, markeredgecolor=edge, markeredgewidth=0.4,
                        linewidth=1.0, markersize=4)
                ax.annotate(m, (bs[-1], d[bs[-1]]["pairs_per_second"]), xytext=(3, 0), textcoords="offset points", fontsize=5.5, color=ink)
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted({b for d in multi.values() for b in d}))
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.set_xlabel("Batch size")
            ax.set_ylabel("Throughput, FP32 (pairs/s)")
            legend(ax, sorted({next(iter(d.values()))["family"] for d in multi.values()}), loc="best")
            save(fig, "throughput_vs_batch" + tag)
    return made


def write_reports(sdir: Path, *, skipped=(), runnable=()) -> dict:
    """(Re)generate every derived file of a session from its trial records.  Safe to call repeatedly."""
    sdir = Path(sdir)
    records = load_records(sdir)
    rows = summarize(sdir, records)
    write_csv(rows, sdir / "benchmark_results.csv")
    write_json(sdir / "benchmark_results.json", {"rows": rows, "rankings": {g: {t: [r["model"] for r in rr] for t, rr in grp.items()} for g, grp in rankings(rows).items()}})
    envs = {}
    for r in records:
        e = r.get("environment")
        if e and e.get("conda_env"):
            envs[e["conda_env"]] = {k: v for k, v in e.items() if k not in ("pid",)}
    hp = sdir / "hardware_environment.json"
    if hp.exists() and envs:
        hw = read_json(hp)
        hw["environments"] = envs
        write_json(hp, hw)
    figs: list[str] = []
    try:
        figs = make_figures(rows, sdir / "figures")
    except Exception as e:                      # plotting must never lose results
        (sdir / "figures_error.txt").write_text(f"{type(e).__name__}: {e}\n")
    (sdir / "benchmark_report.md").write_text(render_markdown(sdir, rows, records, list(skipped), list(runnable)))
    return {"n_rows": len(rows), "figures": figs}
