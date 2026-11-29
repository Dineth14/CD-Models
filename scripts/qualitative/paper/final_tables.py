#!/usr/bin/env python
"""SYSU-CD + WHU-CD table for exactly the models of the main DSIFN-CD/LEVIR-CD+ table.
Priority per cell group: (1) values already in the manuscript's SYSU-CD / WHU-CD tables (kept verbatim), (2) the organised experiment runs
(WHU-CD: the run from the previously trained checkpoint when one exists, else the latest tested run).  ORBIT-Mamba is the manuscript's own row.  Missing = '--'."""
import csv, glob, json, os
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
MODELS = [("C", [("SChanger", "schanger", "zhou2025schanger"), ("CGNet", "cgnet", "han2023cgnet"), ("FC-Siam-Conc", "fc_siam_conc", "daudt2018fully"), ("FC-EF", "fc_ef", "daudt2018fully"),
          ("Siam-NestedUNet", "siam_nestedunet", "fang2022snunet"), ("FC-Siam-Diff", "fc_siam_diff", "daudt2018fully"), ("STANet", "stanet", "chen2020stanet"), ("DSAMNet", "dsamnet", "shi2022dsamnet"),
          ("HANet", "hanet", "hanet"), ("IFNet", "ifnet", "zhang2020dsifn")]),
          ("T", [("BIT", "bit_cd", "chen2022bit"), ("ChangeFormer", "changeformer", "bandara2022changeformer"), ("BiFA", "bifa", "zhang2024bifa")]),
          ("E", [("EGAFNet", "egafnet", "wang2026egafnet"), ("EGENet", "egenet", "jing2024egenet"), ("EdgeRefNet", "edgerefnet", "hussin2026edgerefnet"), ("EGPNet", "egpnet", "zhu2023egpnet")]),
          ("M", [("ChangeMamba", "changemamba", "chen2024changemamba"), ("CDMamba", "cdmamba", "zhang2025cdmamba"), ("CD-Lamba", "cd_lamba", "wu2026cdlamba"), ("RSM-CD", "rsm_cd", "zhao2024rsmamba"),
                 ("MambaRefine-CD", "mambarefine_cd", None)]),
          ("F", [("SAM-Mamba (B+)", "sam_mamba_hiera_base", "li2025sammamba"), ("PeftCD-SAM2-LoRA", "peftcd_sam2_lora", "dong2026peftcd")])]
MARK = {("whu", "bifa"): r"$^{\dagger}$", ("whu", "cdmamba"): r"$^{\dagger}$", ("whu", "edgerefnet"): r"$^{\ddagger}$", ("sysu", "cd_lamba"): r"$^{\mathrm{p}}$"}
N = None
GIVEN = {   # verbatim from the manuscript's SYSU-CD / WHU-CD tables (Rec, Pre, OA, F1, BF1)
 "sysu": {"fc_siam_conc": (76.09, 79.55, 89.75, 77.78, 19.39), "stanet": (78.41, 76.19, 89.13, 77.28, 19.62), "fc_ef": (75.96, 78.28, 89.36, 77.10, 18.57), "fc_siam_diff": (71.29, 82.08, 89.56, 76.30, 18.53),
          "ifnet": (67.72, 75.62, 87.24, 71.45, 11.58), "changeformer": (78.63, 74.20, 88.51, 76.35, 15.91), "bit_cd": (75.84, 76.52, 88.81, 76.18, 17.80), "egafnet": (82.44, 84.32, 92.24, 83.37, 21.64),
          "egenet": (77.16, 74.54, 88.40, 75.83, 11.40), "edgerefnet": (78.55, 74.81, 88.70, 76.63, 12.33), "changemamba": (76.77, 88.36, 92.14, 82.16, 31.97), "cdmamba": (77.75, 73.89, 88.27, 75.77, 12.73),
          "cd_lamba": (80.84, 83.00, 91.58, 81.91, 19.81), "rsm_cd": (78.32, 77.99, 89.68, 78.16, 16.45), "mambarefine_cd": (82.40, 84.41, 92.26, 83.39, 41.14), "sam_mamba_hiera_base": (83.07, 85.23, 92.61, 84.14, 23.38),
          "peftcd_sam2_lora": (84.17, 86.09, 93.06, 85.12, 26.26), "ORBIT": (83.71, 84.99, 92.67, 84.35, 44.73)},
 "whu": {"cgnet": (92.99, 93.64, 99.36, 93.31, 81.38), "dsamnet": (91.67, 86.57, 98.91, 89.05, 58.55), "ifnet": (81.47, 86.44, 98.49, 83.89, 32.45), "fc_ef": (80.67, 87.29, 98.50, 83.85, 58.18),
         "fc_siam_conc": (89.07, 69.20, 97.56, 77.89, 47.33), "fc_siam_diff": (95.40, 56.99, 96.31, 71.35, 21.48), "bit_cd": (88.45, 90.37, 98.99, 89.40, 68.79), "bifa": (93.60, 95.15, 99.56, 94.37, N),
         "edgerefnet": (90.90, 95.51, N, 93.15, N), "changemamba": (94.01, 96.44, 99.54, 95.21, 86.05), "cdmamba": (92.01, 95.58, 99.51, 93.76, N), "mambarefine_cd": (95.15, 95.57, 99.55, 95.36, 91.94),
         "ORBIT": (95.31, 96.83, 99.62, 96.06, 92.86)}}
idx = list(csv.DictReader(open(REPO / "experiments/INDEX.csv")))
def from_runs(m, ds):
    cand = [r for r in idx if r["model"] == m and r["dataset"] == ds and r["result_file"] == "final_test.json"]
    if not cand: return None
    old = [r for r in cand if "CD-Models" in r["source_checkpoint"]]
    r = (old or sorted(cand, key=lambda r: r["run"]))[-1]
    j = json.load(open(REPO / "experiments" / r["family"] / m / ds / r["run"] / "metrics/final_test.json"))
    return tuple(round(100 * j[k], 2) for k in ("recall", "precision", "oa", "f1", "bf1")), f'{r["family"]}/{m}/{ds}/{r["run"]}'
data, src = {"sysu": {}, "whu": {}}, {}
for ds in data:
    for _, ms in MODELS:
        for _, m, _ in ms:
            if m in GIVEN[ds]: data[ds][m] = GIVEN[ds][m]; src[(ds, m)] = "manuscript"
            else:
                r = from_runs(m, ds); data[ds][m] = r[0] if r else None; src[(ds, m)] = r[1] if r else "NONE"
    data[ds]["ORBIT"] = GIVEN[ds]["ORBIT"]
rank = {(ds, c): sorted({v[c] for v in data[ds].values() if v and v[c] is not None}, reverse=True)[:3] for ds in data for c in range(5)}
def f(ds, m, c):
    v = data[ds][m]
    if v is None or v[c] is None: return "--"
    s = f"{v[c]:.2f}"; r = rank[(ds, c)]
    return (r"\first{%s}", r"\second{%s}", r"\third{%s}")[r.index(v[c])] % s if v[c] in r else s
L = [r"""% SYSU-CD + WHU-CD: same models and order as the main table. Needs \first/\second/\third. Marks $^{\dagger}$ $^{\ddagger}$ $^{\mathrm{p}}$ as in the manuscript tables (add their footnote text).
% BF1: values from the previously trained checkpoints use the earlier BF1 implementation; the rest use the cdbench BF1 (2-px tolerance, pooled).
\begin{table*}[!t]
\centering
\caption{Comparison of binary change detection methods on SYSU-CD and WHU-CD. For each column and dataset, the best, second-best and third-best results are shown in
\textcolor{rankone}{\textbf{red}}, \textcolor{ranktwo}{blue} and \textcolor{rankthree}{green}, respectively.}
\label{tab:sysu_whu_results}
\footnotesize
\setlength{\tabcolsep}{2.6pt}
\renewcommand{\arraystretch}{1.08}
\begin{tabular}{@{}cl@{\hspace{5pt}}rrrrr@{\hspace{6pt}}rrrrr@{}}
\toprule
 & & \multicolumn{5}{c}{SYSU-CD} & \multicolumn{5}{c}{WHU-CD} \\
\cmidrule(lr){3-7}\cmidrule(l){8-12}
Type & Method & Rec. & Pre. & OA & F1 & BF1 & Rec. & Pre. & OA & F1 & BF1 \\
\midrule"""]
for t, ms in MODELS:
    for i, (name, m, cite) in enumerate(ms):
        c = f" \\cite{{{cite}}}" if cite else ""
        nm = name + c + MARK.get(("sysu", m), "") if False else name + c
        mk = MARK.get(("sysu", m), "") or MARK.get(("whu", m), "")
        L.append((f"\\multirow{{{len(ms)}}}{{*}}{{{t}}}\n" if i == 0 else "") + f" & {name}{c}{mk} & " + " & ".join(f("sysu", m, k) for k in range(5)) + " & " + " & ".join(f("whu", m, k) for k in range(5)) + r"  \\")
    L.append(r"\midrule")
L.append(r"\textbf{Ours} & \textbf{ORBIT-Mamba} & " + " & ".join(f("sysu", "ORBIT", k) for k in range(5)) + " & " + " & ".join(f("whu", "ORBIT", k) for k in range(5)) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
(REPO / "results/qualitative_paper/table_sysu_whu_final.tex").write_text("\n".join(L) + "\n")
print("\n".join(L)); print()
for k, v in src.items():
    if v not in ("manuscript",): print(k, v)
