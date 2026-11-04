#!/usr/bin/env python
"""Tables (CSV, LaTeX) and figures A/B from a boundary-tolerance result JSON.

Input: ``results/reports/orbit_boundary_tolerance.json`` (or any file of the same shape)::

    {"status": "COMPLETE", "model": "...", "results": [{"dataset": "DSIFN-CD", "split": "test", "n_images": 48,
        "rows": [{"tau_px": 2, "bf1": .., "boundary_precision": .., "boundary_recall": .., "delta_bf1_pp_vs_ref": ..}, ...]}, ...]}

With ``status != COMPLETE`` or no results nothing is rendered (no placeholder numbers are ever written).  tau = 2 is the reference column;
tau = 3-5 are supplementary: a larger tolerance makes the metric more permissive, it does not make the detector's boundaries better.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"]            # fixed order: first series = first colour, never cycled
MARKERS = ["o", "s", "^", "D"]


def tables(res: dict):
    taus = sorted({r["tau_px"] for d in res["results"] for r in d["rows"]})
    ref = res.get("reference_tau_px", 2)
    out = {}
    for key in ("bf1", "boundary_precision", "boundary_recall"):
        rows = []
        for d in res["results"]:
            by = {r["tau_px"]: r[key] for r in d["rows"]}
            rows.append({"dataset": d["dataset"] + (" (Val)" if d["split"] == "validation" else ""), **{f"tau={int(t)}": 100 * by[t] for t in taus},
                         f"delta({int(taus[-1])}-{int(ref)})_pp": 100 * (by[taus[-1]] - by[ref])})
        out[key] = rows
    return taus, out


def to_latex(res: dict) -> str:
    taus, tabs = tables(res)
    head = ["Dataset"] + [f"$\\tau={int(t)}$" for t in taus] + [f"$\\Delta$ ({int(taus[-1])}$-${int(res.get('reference_tau_px', 2))})"]
    names = {"bf1": "BF1 (\\%)", "boundary_precision": "Boundary precision (\\%)", "boundary_recall": "Boundary recall (\\%)"}
    parts = []
    for key, rows in tabs.items():
        body = "\n".join(" & ".join([r["dataset"]] + [f"{v:.2f}" for k, v in r.items() if k != "dataset"]) + " \\\\" for r in rows)
        parts.append("\\begin{table}[t]\n\\centering\n\\caption{" + names[key] + " versus matching tolerance $\\tau$ (pixels) on frozen predictions. "
                     "$\\tau=2$ is the reference; larger $\\tau$ is more permissive and does not indicate better boundaries. "
                     "LEVIR-CD+ (Val) is a validation result.}\n\\begin{tabular}{l" + "r" * (len(head) - 1) + "}\n\\hline\n" + " & ".join(head) +
                     " \\\\\n\\hline\n" + body + "\n\\hline\n\\end{tabular}\n\\end{table}")
    return "\n\n".join(parts) + "\n"


def figures(res: dict, outdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir.mkdir(parents=True, exist_ok=True)
    ref = res.get("reference_tau_px", 2)
    for name, ylab, f in (("figure_A_bf1_vs_tolerance", "BF1 (%)", lambda r, d: 100 * r["bf1"]),
                          ("figure_B_bf1_change_vs_tau2", f"BF1 change vs $\\tau$={int(ref)} (percentage points)", lambda r, d: r["delta_bf1_pp_vs_ref"])):
        fig, ax = plt.subplots(figsize=(3.5, 2.6))
        for i, d in enumerate(res["results"]):
            x = [r["tau_px"] for r in d["rows"]]; y = [f(r, d) for r in d["rows"]]
            val = d["split"] == "validation"
            ax.plot(x, y, marker=MARKERS[i % 4], color=COLORS[i % 4], ls="--" if val else "-", lw=1.6, ms=5, mfc="white" if val else COLORS[i % 4],
                    label=d["dataset"] + (" (val)" if val else " (test)"))
        ax.set_xlabel("Boundary tolerance $\\tau$ (px)"); ax.set_ylabel(ylab); ax.set_xticks(sorted({r["tau_px"] for d in res["results"] for r in d["rows"]}))
        ax.grid(alpha=0.25, lw=0.5); ax.spines[["top", "right"]].set_visible(False); ax.legend(fontsize=6, frameon=False)
        fig.tight_layout(); fig.savefig(outdir / f"{name}.pdf"); fig.savefig(outdir / f"{name}.png", dpi=200); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("json"); ap.add_argument("--out", default="results/reports/orbit_boundary_tolerance")
    a = ap.parse_args(argv)
    res = json.load(open(a.json))
    if res.get("status") != "COMPLETE" or not res.get("results"):
        print(f"status {res.get('status')!r}: no measured results, nothing rendered"); return 2
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    taus, tabs = tables(res)
    for key, rows in tabs.items():
        with open(out / f"{key}_vs_tau.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / "orbit_boundary_tolerance_tables.tex").write_text(to_latex(res)); figures(res, out)
    print("wrote", out); return 0


if __name__ == "__main__":
    sys.exit(main())
