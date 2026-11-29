#!/usr/bin/env python
"""Two merged tables for the 24 benchmark models + ORBIT-Mamba.
 Table A: SYSU-CD | LEVIR-CD+ | DSIFN-CD accuracy.  Table B: efficiency | WHU-CD accuracy.
Values: manuscript tables kept verbatim (DSIFN-CD/LEVIR-CD+/efficiency from the main table; SYSU-CD/WHU-CD from the SYSU/WHU tables), gaps filled from the organised experiment runs.
WHU-CD for BiFA, EdgeRefNet and CD-Lamba: measured results of our checkpoints (replace the paper-reported / missing entries)."""
import re, sys, json, csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/qualitative_paper"
import importlib.util
# --- parse the filled main table -------------------------------------------------------------------------------------------------
main = {}
for line in open(OUT / "table_dsifn_levir_filled.tex"):
    if " & " not in line or line.startswith("%") or "Type" in line or "multicolumn" in line: continue
    cells = [c.strip() for c in line.replace(r"\\", "").split(" & ")]
    cells[0] = re.sub(r"\\multirow\{\d+\}\{\*\}\{.\}", "", cells[0]).strip()
    name_cell = cells[1] if len(cells) > 1 else ""
    if len(cells) < 14: continue
    num = lambda s: None if s.strip() in ("--", "") else float(re.sub(r"\\(first|second|third)\{([^}]*)\}", r"\2", s.strip()))
    name = re.sub(r"\\cite\{[^}]*\}|\$\^.*?\$", "", name_cell).strip()
    name = re.sub(r"\\textbf\{(.*)\}", r"\1", name)
    main[name] = {"eff": [num(c) for c in cells[2:5]], "dsifn": [num(c) for c in cells[5:10]], "levir": [num(c) for c in cells[10:15]]}
# --- SYSU / WHU from final_tables.py (re-use its data) ----------------------------------------------------------------------------
ns = {}
src = (Path(__file__).parent / "final_tables.py").read_text().split("\nrank = ")[0]
ns = {"__file__": str(Path(__file__).parent / "final_tables.py")}
exec(compile(src, "final_tables", "exec"), ns)
data, MODELS, MARK = ns["data"], ns["MODELS"], dict(ns["MARK"])
# measured WHU-CD results for BiFA / EdgeRefNet / CD-Lamba
def run_metrics(rel):
    j = json.load(open(REPO / "experiments" / rel / "metrics/final_test.json")); return tuple(round(100 * j[k], 2) for k in ("recall", "precision", "oa", "f1", "bf1"))
whu_new = json.load(open(OUT / "whu_new_runs.json"))
for m, rel in whu_new.items():
    data["whu"][m] = run_metrics(rel)
for k in [("whu", "bifa"), ("whu", "edgerefnet")]: MARK.pop(k, None)
NAME = {n: m for _, ms in MODELS for n, m, _ in ms}
NAME["ORBIT-Mamba"] = "ORBIT"
def block(cols, hdr_cols, dscols):
    pass
def rank_of(vals): return sorted({v for v in vals if v is not None}, reverse=True)[:3]
def fmt(v, r):
    if v is None: return "--"
    s = f"{v:.2f}"
    return (r"\first{%s}", r"\second{%s}", r"\third{%s}")[r.index(v)] % s if v in r else s
def getv(name, key):
    m = NAME[name]
    if key == "eff": return main.get(name, {}).get("eff", [None] * 3)
    if key == "sysu": return list(data["sysu"][m]) if data["sysu"][m] else [None] * 5
    if key == "whu": return list(data["whu"][m]) if data["whu"][m] else [None] * 5
    return main[name][key]
def build(keys, headers, label, caption, show_eff):
    rows = [(t, [(n, c) for n, m, c in ms]) for t, ms in MODELS] + [("O", [("ORBIT-Mamba", None)])]
    allnames = [n for _, ms in rows for n, _ in ms]
    ranks = {(k, c): rank_of([getv(n, k)[c] for n in allnames]) for k in keys if k != "eff" for c in range(5)}
    ncol = (3 if show_eff else 0) + 5 * len([k for k in keys if k != "eff"])
    spec = "@{}cl@{\\hspace{5pt}}" + ("rrr@{\\hspace{6pt}}" if show_eff else "") + "@{\\hspace{6pt}}".join("rrrrr" for k in keys if k != "eff") + "@{}"
    L = [rf"""\begin{{table*}}[!t]
\centering
\caption{{{caption}}}
\label{{{label}}}
\footnotesize
\setlength{{\tabcolsep}}{{2.4pt}}
\renewcommand{{\arraystretch}}{{1.08}}
\begin{{tabular}}{{{spec}}}
\toprule"""]
    top = " & & " + ("\\multicolumn{3}{c}{Efficiency} & " if show_eff else "") + " & ".join(f"\\multicolumn{{5}}{{c}}{{{h}}}" for h in headers) + r" \\"
    L.append(top)
    cm, pos = [], 3
    if show_eff: cm.append(f"\\cmidrule(lr){{{pos}-{pos+2}}}"); pos += 3
    for i in range(len(headers)):
        cm.append(f"\\cmidrule({'l' if i == len(headers)-1 else 'lr'}){{{pos}-{pos+4}}}"); pos += 5
    L.append("".join(cm))
    L.append("Type & Method & " + ("Params (M) & Mem. (MiB) & FPS & " if show_eff else "") + " & ".join(["Rec. & Pre. & OA & F1 & BF1"] * len(headers)) + r" \\")
    L.append(r"\midrule")
    for t, ms in rows:
        for i, (n, cite) in enumerate(ms):
            cells = []
            if show_eff:
                e = getv(n, "eff"); cells += ["--" if v is None else (f"{v:.2f}" if j == 0 else f"{v:.1f}") for j, v in enumerate(e)]
            for k in keys:
                if k == "eff": continue
                v = getv(n, k); cells += [fmt(v[c], ranks[(k, c)]) for c in range(5)]
            c = f" \\cite{{{cite}}}" if cite else ""
            mk = "".join(MARK.get((k, NAME[n]), "") for k in keys if k in ("sysu", "whu"))
            if t == "O":
                L.append(r"\textbf{Ours} & \textbf{ORBIT-Mamba} & " + " & ".join(cells) + r" \\")
            else:
                L.append((f"\\multirow{{{len(ms)}}}{{*}}{{{t}}}\n" if i == 0 else "") + f" & {n}{c}{mk} & " + " & ".join(cells) + r"  \\")
        if t != "O": L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(L) + "\n"
hdr = "% Needs \\usepackage{booktabs,multirow,xcolor} and the \\first/\\second/\\third macros of the main table.\n% BF1: previously trained checkpoints use the earlier BF1 implementation; the remaining runs use the cdbench BF1 (2-px tolerance, pooled).\n"
rc = "the best, second-best and third-best results are shown in \\textcolor{rankone}{\\textbf{red}}, \\textcolor{ranktwo}{blue} and \\textcolor{rankthree}{green}, respectively."
A = hdr + build(["sysu", "levir", "dsifn"], ["SYSU-CD", "LEVIR-CD+", "DSIFN-CD"], "tab:acc_three", "Comparison of binary change detection methods on SYSU-CD, LEVIR-CD+ and DSIFN-CD. For each column and dataset, " + rc, False)
B = hdr + "% Efficiency: RTX 6000 Ada, batch 1, 256x256 pairs, FP32, eager mode (benchmark report ib_20261107_102538_ad59, preliminary); -- = not measured.\n" + build(["eff", "whu"], ["WHU-CD"], "tab:eff_whu", "Model size, inference cost and accuracy on WHU-CD. Efficiency is measured on one RTX 6000 Ada GPU (batch 1, $256{\\times}256$ pairs, FP32, eager mode). For each accuracy column, " + rc, True)
(OUT / "table_A_sysu_levir_dsifn.tex").write_text(A); (OUT / "table_B_efficiency_whu.tex").write_text(B)
print(A); print(B)
