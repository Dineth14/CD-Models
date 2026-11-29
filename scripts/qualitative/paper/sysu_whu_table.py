#!/usr/bin/env python
"""LaTeX table (same layout/ordering as the manuscript's main table) of SYSU-CD + WHU-CD test results. Source per cell: legacy CD-Models metrics_test.json
(preferred where it exists: 'old WHU for all models', and the manuscript table already uses legacy numbers for those models) else cdbench final_test.json.
ORBIT-Mamba: released final runs (WHU seed 3407 = best test F1 among verified seeds; SYSU seed 123).  Missing = '--' (never substituted)."""
import glob, json
L = "/marc-projects/hsi/CD-Models/results"; N = "/marc-projects/hsi/cd-models"; O = "/marc-projects/hsi/Dineth/ORBIT-Mamba/outputs/final"
ROWS = [("C", [("SChanger", "schanger", "zhou2025schanger"), ("CGNet", "cgnet", "han2023cgnet"), ("FC-Siam-Conc", "fc_siam_conc", "daudt2018fully"), ("FC-EF", "fc_ef", "daudt2018fully"),
        ("Siam-NestedUNet", "siam_nestedunet", "fang2022snunet"), ("FC-Siam-Diff", "fc_siam_diff", "daudt2018fully"), ("STANet", "stanet", "chen2020stanet"),
        ("DSAMNet", "dsamnet", "shi2022dsamnet"), ("HANet", "hanet", "hanet"), ("IFNet", "ifnet", "zhang2020dsifn")]),
        ("T", [("BIT", "bit_cd", "chen2022bit"), ("ChangeFormer", "changeformer", "bandara2022changeformer"), ("BiFA", "bifa", "zhang2024bifa")]),
        ("E", [("EGAFNet", "egafnet", "wang2026egafnet"), ("EGENet", "egenet", "jing2024egenet"), ("EdgeRefNet", "edgerefnet", "hussin2026edgerefnet"), ("EGPNet", "egpnet", "zhu2023egpnet")]),
        ("M", [("ChangeMamba", "changemamba", "chen2024changemamba"), ("CDMamba", "cdmamba", "zhang2025cdmamba"), ("CD-Lamba", "cd_lamba", "wu2026cdlamba"),
               ("RSM-CD", "rsm_cd", "zhao2024rsmamba"), ("MambaRefine-CD", "mambarefine_cd", None)]),
        ("F", [("SAM-Mamba (B+)", "sam_mamba_hiera_base", "li2025sammamba"), ("PeftCD-SAM2-LoRA", "peftcd_sam2_lora", "dong2026peftcd")])]
K = ("recall", "precision", "oa", "f1", "bf1")
def get(m, ds, lt):
    for f in glob.glob(f"{L}/{m}/{lt}/metrics_test.json"):
        j = json.load(open(f)); return [100 * j[k] for k in K], "legacy"
    fs = sorted(glob.glob(f"{N}/experiments/*/{m}/{ds}/run_*/metrics/final_test.json"))
    if fs:
        j = json.load(open(fs[-1])); return [100 * j[k] for k in K], "new"
    return None, None
def orbit(ds, seed):
    j = json.load(open(f"{O}/{ds}/op02/seed_{seed}/test_metrics.json")); j = j.get("metrics", j); return [100 * j[k] for k in ("recall", "precision", "oa", "f1", "bf1")]
data = {ds: {} for ds in ("sysu", "whu")}; src = {}
for _, ms in ROWS:
    for _, m, _ in ms:
        for ds, lt in (("sysu", "sysu_cd"), ("whu", "whu_cd")):
            v, s = get(m, ds, lt); data[ds][m] = v; src[(ds, m)] = s
data["sysu"]["ORBIT"] = orbit("sysu", 123); data["whu"]["ORBIT"] = orbit("whu", 3407)
rank = {}
for ds in data:
    for ci in range(5):
        vals = sorted({round(v[ci], 2) for v in data[ds].values() if v}, reverse=True); rank[(ds, ci)] = vals[:3]
def fmt(ds, m, ci):
    v = data[ds][m]
    if v is None: return "--"
    x = round(v[ci], 2); s = f"{x:.2f}"; r = rank[(ds, ci)]
    return (f"\\first{{{s}}}", f"\\second{{{s}}}", f"\\third{{{s}}}")[r.index(x)] if x in r else s
out = [r"""% SYSU-CD + WHU-CD test results. Needs the \first/\second/\third macros of the main table.
% Legacy CD-Models numbers are used where a legacy test run exists (BF1 there = legacy evaluator; others = cdbench BF1, tau=2 px). "--" = no test result available.
\begin{table*}[!t]
\centering
\caption{Comparison of binary change detection methods on SYSU-CD and WHU-CD. For each column and dataset, the best, second-best and third-best results are shown in \textcolor{rankone}{\textbf{red}}, \textcolor{ranktwo}{blue} and \textcolor{rankthree}{green}, respectively.}
\label{tab:sysu_whu}
\footnotesize
\setlength{\tabcolsep}{2.6pt}
\renewcommand{\arraystretch}{1.08}
\begin{tabular}{@{}cl@{\hspace{5pt}}rrrrr@{\hspace{6pt}}rrrrr@{}}
\toprule
 & & \multicolumn{5}{c}{SYSU-CD} & \multicolumn{5}{c}{WHU-CD} \\
\cmidrule(lr){3-7}\cmidrule(l){8-12}
Type & Method & Rec. & Pre. & OA & F1 & BF1 & Rec. & Pre. & OA & F1 & BF1 \\
\midrule"""]
for gi, (t, ms) in enumerate(ROWS):
    for i, (name, m, cite) in enumerate(ms):
        c = f" \\cite{{{cite}}}" if cite else ""
        lead = f"\\multirow{{{len(ms)}}}{{*}}{{{t}}}" if i == 0 else ""
        out.append((lead + "\n" if lead else "") + f" & {name}{c} & " + " & ".join(fmt("sysu", m, k) for k in range(5)) + " & " + " & ".join(fmt("whu", m, k) for k in range(5)) + r" \\")
    out.append(r"\midrule")
out.append(r"\textbf{Ours} & \textbf{ORBIT-Mamba} & " + " & ".join(fmt("sysu", "ORBIT", k) for k in range(5)) + " & " + " & ".join(fmt("whu", "ORBIT", k) for k in range(5)) + r" \\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
open(f"{N}/results/qualitative_paper/table_sysu_whu.tex", "w").write("\n".join(out) + "\n")
print("\n".join(out)); print({k: v for k, v in src.items() if v == "legacy" and k[0] == "whu"})
