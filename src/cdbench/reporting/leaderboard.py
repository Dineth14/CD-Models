"""Aggregate completed runs into leaderboards.

Only runs that are ``completed`` (final evaluation executed) and not ``smoke`` appear.
Rows are grouped by (dataset, dataset protocol, training protocol, BF1 protocol, result split):
runs from different splits / protocols / BF1 definitions are never mixed, and results on an independent ``test`` split are
never ranked together with ``validation`` results (protocols without an independent test partition, e.g. orbit_v1 LEVIR-CD+:
the validation split also selected the checkpoint and threshold, so those numbers are labelled VALIDATION everywhere).
Single-seed rows carry n_seeds=1 and no std; no superiority claim is implied.
"""
from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

from cdbench.utils.io import read_json
from cdbench.utils.paths import experiments_root

NA = "N/A"
SORT_KEYS = {"f1": ("f1", True), "iou": ("iou", True), "bf1": ("bf1", True), "precision": ("precision", True),
             "recall": ("recall", True), "oa": ("oa", True), "params": ("params", False), "fps": ("fps", True),
             "memory": ("peak_mem_mb", False)}
METRICS = ("precision", "recall", "f1", "iou", "oa", "bf1")


def collect_runs(root: Path | None = None) -> list[dict]:
    rows = []
    for summ in sorted(Path(root or experiments_root()).glob("*/*/*/run_*/summary.json")):
        run_dir = summ.parent
        if not (run_dir / ".cdbench_run").exists():
            continue
        try:
            s = read_json(summ)
            man = read_json(run_dir / "run_manifest.json")
        except Exception:
            continue
        res = s.get("test") or s.get("validation")
        result_split = "test" if s.get("test") else "validation"
        if s.get("status") != "completed" or s.get("smoke") or not res:
            continue
        eff = {}
        if (run_dir / "metrics" / "efficiency.json").exists():
            eff = read_json(run_dir / "metrics" / "efficiency.json")
        hist_peak = None
        try:
            with open(run_dir / "metrics" / "history.csv") as fh:
                vals = [float(r["peak_gpu_mem_mb"]) for r in csv.DictReader(fh) if r.get("peak_gpu_mem_mb")]
                hist_peak = max(vals) if vals else None
        except Exception:
            pass
        cats, year, mech, status = [run_dir.parents[2].name], NA, NA, NA
        try:   # registry metadata (categories / edge mechanism / status); runs of unregistered models still list
            from cdbench.registry import get_spec
            sp = get_spec(s["model"])
            cats, status = sp.categories, sp.status
            year = str(sp.raw.get("publication_year", NA))
            m = sp.raw.get("edge_strategy")
            mech = ",".join(m) if isinstance(m, list) else (m or NA)
        except Exception:
            pass
        rows.append({
            "categories": ",".join(cats), "year": year, "edge_mechanism": mech, "model_status": status,
            "run_id": s["run_id"], "model": s["model"], "family": run_dir.parents[2].name, "dataset": s["dataset"],
            "dataset_protocol": s["dataset_protocol"], "training_protocol": s["training_protocol"],
            "bf1_protocol": man.get("training_protocol", {}).get("bf1_protocol", "BF1_EUCLID_TOL2_GLOBAL_V1"),
            "seed": s["seed"], "epochs": s["epochs"], "best_epoch": s.get("best_epoch"),
            "result_split": result_split, **{k: res[k] for k in METRICS}, "params": s.get("params") or NA,
            "gflops": eff.get("gflops", NA), "fps": eff.get("fps", NA),
            "peak_mem_mb": hist_peak if hist_peak is not None else NA,
            "train_seconds": man.get("train_seconds", NA), "known_leakage": s.get("known_leakage", False),
            "checkpoint": str(run_dir / "checkpoints" / "best.pth"), "path": str(run_dir)})
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    """Collapse repeated seeds of the same (model, group) into mean/std rows."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["dataset_protocol"], r["training_protocol"], r["bf1_protocol"], r.get("result_split", "test"), r["model"])].append(r)
    out = []
    for key, rs in groups.items():
        base = dict(rs[0])
        base["n_seeds"] = len(rs)
        base["seeds"] = ",".join(str(r["seed"]) for r in rs)
        for m in METRICS:
            vals = [r[m] for r in rs if isinstance(r[m], (int, float))]
            base[m] = statistics.fmean(vals) if vals else NA
            base[f"{m}_std"] = statistics.stdev(vals) if len(vals) > 1 else NA
        out.append(base)
    return out


def build_leaderboard(rows: list[dict], *, dataset: str | None = None, sort: str = "f1", category: str | None = None) -> dict[tuple, list[dict]]:
    """-> {(dataset, dataset_protocol, training_protocol, bf1_protocol, result_split): ranked rows}"""
    if sort not in SORT_KEYS:
        raise ValueError(f"--sort must be one of {sorted(SORT_KEYS)}")
    key, desc = SORT_KEYS[sort]
    agg = [r for r in aggregate(rows) if dataset in (None, r["dataset"])
           and (category is None or category in str(r.get("categories", r["family"])).split(","))]
    tables = defaultdict(list)
    for r in agg:
        tables[(r["dataset"], r["dataset_protocol"], r["training_protocol"], r["bf1_protocol"], r.get("result_split", "test"))].append(r)
    for t in tables.values():
        t.sort(key=lambda r: (not isinstance(r[key], (int, float)), -(r[key] if isinstance(r[key], (int, float)) else 0) if desc
                              else (r[key] if isinstance(r[key], (int, float)) else 0)))
    return dict(sorted(tables.items()))


def _fmt(v, nd=4):
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def render_text(tables: dict[tuple, list[dict]]) -> str:
    if not tables:
        return "No completed (non-smoke) runs found.\n"
    out = []
    cols = ["#", "model", "family", "seed(s)", "ep", "best", "prec", "rec", "F1", "IoU", "OA", "BF1", "params", "GFLOPs", "FPS", "mem MB"]
    for (ds, dproto, tproto, bproto, rsplit), rows in tables.items():
        leak = any(r["known_leakage"] for r in rows)
        out.append(f"\n== {ds} | dataset protocol: {dproto} | training: {tproto} | BF1: {bproto} | results: {rsplit.upper()}"
                   + ("  [VALIDATION RESULTS: this split also selected checkpoint and threshold; not an independent test]" if rsplit == "validation" else "")
                   + ("  [KNOWN VAL/TEST LEAKAGE - not an unbiased protocol]" if leak else ""))
        body = []
        for i, r in enumerate(rows, 1):
            def pm(k):
                s = r.get(f"{k}_std", NA)
                return _fmt(r[k]) + (f"±{_fmt(s)}" if isinstance(s, float) else "")
            body.append([str(i), r["model"], r["family"], r["seeds"], str(r["epochs"]), str(r["best_epoch"]),
                         pm("precision"), pm("recall"), pm("f1"), pm("iou"), pm("oa"), pm("bf1"),
                         _fmt(r["params"], 0) if isinstance(r["params"], (int, float)) else NA,
                         _fmt(r["gflops"], 2), _fmt(r["fps"], 1), _fmt(r["peak_mem_mb"], 0)])
        w = [max(len(c), *(len(b[j]) for b in body)) for j, c in enumerate(cols)]
        out.append("  ".join(c.ljust(w[j]) for j, c in enumerate(cols)))
        out += ["  ".join(v.ljust(w[j]) for j, v in enumerate(b)) for b in body]
        if any(r["n_seeds"] == 1 for r in rows):
            out.append("(single-seed rows: no variance estimate; differences are not statistically established)")
    return "\n".join(out) + "\n"


def export_csv(rows: list[dict], path: Path) -> None:
    agg = aggregate(rows)
    if not agg:
        raise RuntimeError("nothing to export: no completed runs")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(agg[0]))
        w.writeheader()
        w.writerows(agg)


def export_latex(tables: dict[tuple, list[dict]]) -> str:
    out = []
    for (ds, dproto, tproto, bproto, rsplit), rows in tables.items():
        out.append(f"% {ds} | {dproto} | {tproto} | {bproto} | results: {rsplit}")
        out.append("\\begin{tabular}{llrrrrrr}\n\\hline\nModel & Family & P & R & F1 & IoU & OA & BF1 \\\\\n\\hline")
        for r in rows:
            vals = " & ".join(_fmt(r[m]) if isinstance(r[m], float) else NA for m in METRICS)
            out.append(f"{r['model'].replace('_', chr(92) + '_')} & {r['family']} & {vals} \\\\")
        out.append("\\hline\n\\end{tabular}\n")
    return "\n".join(out)


EDGE_COLUMNS = ["model", "year", "family", "edge_mechanism", "dataset", "dataset_protocol", "training_protocol", "bf1_protocol", "result_split",
                "f1", "iou", "precision", "recall", "oa", "bf1", "params", "gflops", "fps", "n_seeds", "seeds", "checkpoint", "model_status"]


def export_category(rows: list[dict], category: str, out_csv: Path, out_tex: Path, out_md: Path) -> int:
    """Write <category> leaderboard CSV/LaTeX and a markdown comparison.  Only completed, non-smoke runs (collect_runs)
    appear; literature numbers are never imported here (keep them in a separate, labelled reference table)."""
    tables = build_leaderboard(rows, category=category)
    flat = [dict(r) for t in tables.values() for r in t]
    for p in (out_csv, out_tex, out_md):
        p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=EDGE_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(flat)
    out_tex.write_text(export_latex(tables) if tables else f"% no completed {category} runs\n")
    md = [f"# {category} comparison", "",
          "Generated from completed, non-smoke runs only. Groups differ by dataset / dataset protocol / training protocol / BF1 protocol and are never mixed. "
          "Single-seed rows carry no variance estimate: differences between them are not evidence that one model is better.", ""]
    if not tables:
        md.append(f"_No completed {category} runs yet._")
    for (ds, dproto, tproto, bproto, rsplit), rs in tables.items():
        md += [f"## {ds} — `{dproto}` / {tproto} / {bproto} / {rsplit.upper()} results"
               + (" (selection split = reporting split; not an independent test)" if rsplit == "validation" else ""), "",
               "| # | model | year | edge mechanism | seeds | F1 | IoU | P | R | OA | BF1 | params | GFLOPs | FPS |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for i, r in enumerate(rs, 1):
            def pm(k):
                sd = r.get(f"{k}_std", NA)
                return _fmt(r[k]) + (f" ± {_fmt(sd)}" if isinstance(sd, float) else "")
            md.append(f"| {i} | {r['model']} | {r['year']} | {r['edge_mechanism']} | {r['seeds']} | {pm('f1')} | {pm('iou')} | {pm('precision')} | "
                      f"{pm('recall')} | {pm('oa')} | {pm('bf1')} | {_fmt(r['params'], 0) if isinstance(r['params'], (int, float)) else NA} | {_fmt(r['gflops'], 2)} | {_fmt(r['fps'], 1)} |")
        md.append("")
    out_md.write_text("\n".join(md) + "\n")
    return len(flat)
