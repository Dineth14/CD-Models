#!/usr/bin/env python
"""Render the IEEE-TGRS qualitative figures from the selected examples (qualitative_selected_samples.csv) and the saved predictions.

    python generate_qualitative_figures.py                # two consolidated figures + four-figure fallback + contact sheets + tables

Panels: upper row  T1 | T2 | GT | semantic error maps (TP white, TN black, FP red, FN blue) for 5 baselines + ORBIT-Mamba
        lower row  T1 and T2 with the GT contour | GT contour | predicted-vs-GT contour for every model (full image, no zoom).
Contours are extracted from the FINAL binary semantic prediction (cdbench extract_boundary, 1 px inner boundary), identically for every model;
yellow = pixels that are exactly in both contours (exact overlap, NOT tolerance based).  The training-only boundary head is never rendered.
No prediction is modified, thresholded again, or post-processed here."""
import argparse, csv, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle, Patch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qcommon import REPO, load_config, load_masks

cfg = load_config()
MASKS = Path(cfg["paths"]["masks_dir"]); STAGED = Path(cfg["paths"]["staged_data"]); OUT = REPO / cfg["paths"]["out_dir"]
ORB = cfg["orbit"]["label"]
C = {k: tuple(int(v[i:i + 2], 16) / 255 for i in (1, 3, 5)) for k, v in cfg["colors"].items()}
NAMES = {"bit_cd": "BIT", "cgnet": "CGNet", "changemamba_tiny": "ChangeMamba\n(Tiny)", "changemamba": "ChangeMamba", "changemamba_small": "ChangeMamba\n(Small)",
         "changemamba_base": "ChangeMamba\n(Base)", "peftcd_sam2_adapter": "PEFT-CD\n(Adapter)", "peftcd_sam2_lora": "PEFT-CD\n(LoRA)", "egafnet": "EGAFNet",
         "cd_lamba": "CD-Lamba", "rsm_cd": "RSM-CD", "sam_mamba_hiera_base": "SAM-Mamba", "change3d": "Change3D", "egpnet": "EGPNet",
         "edgerefnet": "EdgeRefNet", "changeformer": "ChangeFormer", "bifa": "BiFA", "dsamnet": "DSAMNet", "fc_siam_conc": "FC-Siam-Conc",
         "fc_siam_diff": "FC-Siam-Diff", "fc_ef": "FC-EF", "ifnet": "IFNet", "schanger": "SChanger", "hanet": "HANet", "stanet": "STANet",
         "tinycd": "TinyCD", "cdmamba": "CDMamba", "siam_nestedunet": "SNUNet", "egrcnn": "EGRCNN", "elgcnet": "ELGCNet", "dsifn": "DSIFN"}
nm = lambda m: NAMES.get(m, m)
plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.size": cfg["figure"]["font_pt"],
                     "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "axes.linewidth": 0.4})
from cdbench.metrics.boundary import extract_boundary


def load_pair(ds, stem):
    d = STAGED / ds / cfg["datasets"][ds]["split"]
    out = []
    for f in ("A", "B"):
        p = next((q for q in (d / f).glob(stem + ".*")), None)
        if p is None:
            raise FileNotFoundError(f"{ds}/{stem} not found in {d/f}")
        im = Image.open(p).convert("RGB")
        if im.size != (256, 256):
            im = im.resize((256, 256), Image.BILINEAR)     # frozen direct-resize protocol (DSIFN 512 -> 256)
        out.append(np.asarray(im))
    a, b = out
    return (b, a) if cfg["swap_t1_t2"].get(ds) else (a, b)


def err_map(pred, gt):
    img = np.zeros(pred.shape + (3,)); img[:] = C["tn"]
    img[gt & pred] = C["tp"]; img[~gt & pred] = C["fp"]; img[gt & ~pred] = C["fn"]
    return img


def dark_gray(img):
    g = np.asarray(Image.fromarray(img).convert("L"), float) / 255 * 0.45
    return np.dstack([g] * 3)


def thick(m):
    """Identical line-thickness for every contour (display only; the category of each pixel is decided on the 1-px contours first)."""
    from scipy import ndimage as ndi
    n = int(cfg["figure"]["boundary_dilate_px"])
    return ndi.binary_dilation(m, structure=np.ones((3, 3), bool), iterations=n) if n > 0 else m


def contour_img(bg, pred, gt):
    pb, gb = extract_boundary(pred), extract_boundary(gt)
    out = dark_gray(bg)
    g_only, p_only, both = thick(gb & ~pb), thick(pb & ~gb), thick(pb & gb)
    out[g_only] = C["gt_boundary"]; out[p_only] = C["pred_boundary"]; out[both] = C["overlap_boundary"]      # exact overlap drawn on top
    return out


def show(ax, img, interp="nearest"):
    ax.imshow(img, interpolation=interp, aspect="equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.3)


def examples(ds_list):
    sel = list(csv.DictReader(open(OUT / "qualitative_selected_samples.csv")))
    man = json.load(open(OUT / "qualitative_selection_manifest.json"))["datasets"]
    res = []
    for ds in ds_list:
        for ex in ("A", "B"):
            r = next(r for r in sel if r["dataset"] == ds and r["example"] == ex)
            res.append((ds, ex, r["image_id"], man[ds]["baselines"]))
    return res


def get_preds(ds, stem, baselines):
    seed = json.load(open(OUT / "qualitative_selection_manifest.json"))["datasets"][ds]["orbit_seed"]
    out = {}
    for m in baselines + [ORB]:
        p = MASKS / ds / (f"orbit_mamba__seed_{seed}.npz" if m == ORB else f"{m}.npz")
        st, P = load_masks(p)
        out[m] = P[st.index(stem)]
    st, G = load_masks(MASKS / ds / "gt.npz")
    return out, G[st.index(stem)]


def render(ds_list, stem_out, letters="abcd", exs=None, plain=False, outdir=None):
    exs = exs or examples(ds_list)
    outdir = outdir or OUT
    W = cfg["figure"]["width_in"]; lm, rm = 0.20, 0.07; gap = 0.018
    cw = (W - lm - rm - 8 * gap) / 9
    hdr_h, leg_h = 0.27, 0.28
    rows_h = len(exs) * (2 * cw + gap) + gap * len(exs)
    n_hdr = len(ds_list)
    H = hdr_h * n_hdr + rows_h + leg_h + 0.04
    fig = plt.figure(figsize=(W, H), facecolor="white")
    y = H - 0.02
    letter_i = 0
    for ds in ds_list:
        block = [e for e in exs if e[0] == ds]
        bl = block[0][3]
        y -= hdr_h
        heads = ["T1", "T2", "GT"] + [nm(m) for m in bl] + [ORB]
        for c, h in enumerate(heads):
            x0 = lm + c * (cw + gap)
            fig.text((x0 + cw / 2) / W, (y + hdr_h * 0.45) / H, h, ha="center", va="center", fontsize=cfg["figure"]["font_pt"] - 1,
                     fontweight="bold" if h == ORB else "normal", linespacing=0.95)
        for (_, ex, stem, _) in block:
            preds, gt = get_preds(ds, stem, bl)
            t1, t2 = load_pair(ds, stem)
            top = [t1, t2, np.dstack([gt * 1.0] * 3)] + [err_map(preds[m], gt) for m in bl + [ORB]]
            gtb = extract_boundary(gt)
            gbt = thick(gtb)
            ref_on = lambda bg: (lambda o: (o.__setitem__(gbt, C["gt_boundary"]), o)[1])(dark_gray(bg))   # reference contour on a darkened image
            on_black = np.zeros(gt.shape + (3,)); on_black[gbt] = C["gt_boundary"]
            bot = [ref_on(t1), ref_on(t2), on_black] + [contour_img(t2, preds[m], gt) for m in bl + [ORB]]
            for r, imgs in enumerate((top, bot)):
                yy = y - (r + 1) * cw - r * gap - (0 if r == 0 else 0)
                for c, im in enumerate(imgs):
                    ax = fig.add_axes([(lm + c * (cw + gap)) / W, yy / H, cw / W, cw / H]); show(ax, im)
            label = cfg['datasets'][ds]['label'] if plain else f"({letters[letter_i]}) {cfg['datasets'][ds]['label']} — Example {ex}"
            fig.text(0.005, (y - (2 * cw + gap) / 2) / W * W / H, label, rotation=90, ha="left", va="center", fontsize=cfg["figure"]["font_pt"] - 1)
            letter_i += 1
            y -= 2 * cw + 2 * gap
    # ORBIT-Mamba column: thin black outline spanning all of its panels
    x0 = lm + 8 * (cw + gap)
    fig.add_artist(Rectangle(((x0 - gap / 2) / W, (leg_h + 0.02) / H), (cw + gap) / W, (H - leg_h - 0.04 - 0.0) / H, fill=False, ec="black", lw=0.6))
    # legend
    items = [("TP", C["tp"]), ("TN", C["tn"]), ("FP", C["fp"]), ("FN", C["fn"]), ("GT contour", C["gt_boundary"]),
             ("Predicted contour", C["pred_boundary"]), ("Exact overlap", C["overlap_boundary"])]
    lax = fig.add_axes([0, 0.0, 1, leg_h * 0.8 / H]); lax.axis("off")
    lax.legend([Patch(fc=c, ec="black", lw=0.4) for _, c in items], [n for n, _ in items], ncol=7, loc="center", frameon=False, fontsize=cfg["figure"]["font_pt"] - 0.5,
               handlelength=1.1, columnspacing=1.2, handletextpad=0.4)
    for ext in ("pdf", "svg"):
        fig.savefig(outdir / f"{stem_out}.{ext}", dpi=cfg["figure"]["dpi"], facecolor="white")
    fig.savefig(outdir / f"{stem_out}.png", dpi=cfg["figure"]["dpi"], facecolor="white")
    plt.close(fig)
    print("wrote", stem_out, f"({W:.2f} x {H:.2f} in)")


def contact_sheets():
    """Top-k candidates per dataset and criterion: T2 / GT / ORBIT-Mamba error map, labelled with rank, F1, BF1 (for visual inspection)."""
    rows = list(csv.DictReader(open(OUT / "qualitative_candidate_rankings.csv")))
    man = json.load(open(OUT / "qualitative_selection_manifest.json"))["datasets"]
    (OUT / "contact_sheets").mkdir(exist_ok=True)
    for ds in cfg["datasets"]:
        if man.get(ds, {}).get("status") != "OK":
            continue
        for crit in ("A_semantic", "B_boundary"):
            cand = [r for r in rows if r["dataset"] == ds and r["criterion"] == crit]
            sel = man[ds]["example_A" if crit.startswith("A") else "example_B"]
            fig, axes = plt.subplots(3, len(cand), figsize=(len(cand) * 0.95, 3 * 0.95 + 0.5))
            for j, r in enumerate(cand):
                preds, gt = get_preds(ds, r["image_id"], man[ds]["baselines"])
                _, t2 = load_pair(ds, r["image_id"])
                for i, im in enumerate((t2, np.dstack([gt * 1.0] * 3), err_map(preds[ORB], gt))):
                    show(axes[i, j], im)
                mark = "*" if r["image_id"] == sel else ""
                axes[0, j].set_title(f"#{r['rank']}{mark}\nF1 {float(r['orbit_F1']):.2f} BF1 {float(r['orbit_BF1']):.2f}", fontsize=5.5)
            fig.suptitle(f"{cfg['datasets'][ds]['label']} \u2013 {crit} candidates (top {len(cand)}; * = selected); rows: T2, GT, ORBIT-Mamba error map", fontsize=6.5)
            fig.tight_layout(pad=0.3)
            fig.savefig(OUT / "contact_sheets" / f"{ds}_{crit}.png", dpi=200); plt.close(fig)
    print("wrote contact sheets")


def tables_and_captions():
    sel = list(csv.DictReader(open(OUT / "qualitative_selected_samples.csv")))
    man = json.load(open(OUT / "qualitative_selection_manifest.json"))["datasets"]
    f = lambda v: "-" if v in ("", None) else f"{float(v):.3f}"
    lines = ["# Per-example F1 / BF1 of the illustrated examples (figure-selection table; NOT dataset-level results)", ""]
    for ds in cfg["datasets"]:
        if man.get(ds, {}).get("status") != "OK":
            continue
        bl = man[ds]["baselines"]
        lines += [f"## {cfg['datasets'][ds]['label']} (split: {man[ds]['split']}; ORBIT seed {man[ds]['orbit_seed']}; baselines at their stored thresholds)", "",
                  "| Example | image | GT change % | " + " | ".join(f"{nm(m).replace(chr(10), ' ')} F1/BF1" for m in bl) + f" | {ORB} F1/BF1 |",
                  "|---|---|---|" + "---|" * (len(bl) + 1)]
        for r in (x for x in sel if x["dataset"] == ds):
            lines.append(f"| {r['example']} | {r['image_id']} | {100*float(r['gt_change_frac']):.1f} | " +
                         " | ".join(f"{f(r['F1__'+m])} / {f(r['BF1__'+m])}" for m in bl) + f" | {f(r['orbit_F1'])} / {f(r['orbit_BF1'])} |")
        lines.append("")
    (OUT / "qualitative_per_example_metrics.md").write_text("\n".join(lines))
    cap1 = ("Qualitative comparison on DSIFN-CD and SYSU-CD using two selected examples per dataset. Semantic error maps show true positives (white), "
            "true negatives (black), false positives (red), and false negatives (blue). Boundary panels (lower rows, full image) show reference contours (green), predicted contours (red), and exact contour-pixel overlap (yellow). Contours are "
            "extracted from each model's final binary prediction. Examples were selected to illustrate semantic and boundary improvements and are not "
            "statistically representative.")
    cap2 = ("Qualitative comparison on WHU-CD and LEVIR-CD+ using two selected examples per dataset. Visualization conventions are identical to those in "
            "Fig.~1. The selected cases highlight differences in changed-region completeness and boundary localization. LEVIR-CD+ examples are drawn "
            "from the validation tiles (no independent test split).")
    tex = ["% Insert in the manuscript preamble: \\usepackage{graphicx}", "\\begin{figure*}[!t]", "  \\centering",
           "  \\includegraphics[width=\\textwidth]{ORBIT_Qualitative_DSIFN_SYSU.pdf}", f"  \\caption{{{cap1}}}", "  \\label{fig:qual_dsifn_sysu}", "\\end{figure*}", "",
           "\\begin{figure*}[!t]", "  \\centering", "  \\includegraphics[width=\\textwidth]{ORBIT_Qualitative_WHU_LEVIR.pdf}", f"  \\caption{{{cap2}}}",
           "  \\label{fig:qual_whu_levir}", "\\end{figure*}"]
    (OUT / "qualitative_figures_latex.tex").write_text("\n".join(tex).replace("\\\\", "\\") + "\n")
    print("wrote per-example table and LaTeX snippet")


def render_large():
    """Second figure set: one figure per dataset, two large-change examples, row label = dataset name only."""
    man = json.load(open(OUT / "qualitative_large_change_manifest.json"))["datasets"]
    od = OUT / "large_change"; od.mkdir(exist_ok=True)
    for ds, info in man.items():
        if info.get("status") != "OK":
            continue
        exs = [(ds, "A", info["example_A"], info["baselines"]), (ds, "B", info["example_B"], info["baselines"])]
        render([ds], f"ORBIT_Qualitative_{ds}_large_change", exs=exs, plain=True, outdir=od)


def render_high():
    """Third figure set: ORBIT-Mamba F1 and BF1 both very high; two datasets per figure, two images per dataset, row label = dataset name only."""
    man = json.load(open(OUT / "qualitative_high_score_manifest.json"))["datasets"]
    od = OUT / "high_score"; od.mkdir(exist_ok=True)
    for pair, name in ((["dsifn", "sysu"], "ORBIT_Qualitative_DSIFN_SYSU_high_score"), (["whu", "levir_plus"], "ORBIT_Qualitative_WHU_LEVIR_high_score")):
        exs = [(ds, str(k), man[ds][f"example_{k}"], man[ds]["baselines"]) for ds in pair for k in (1, 2)]
        render(pair, name, exs=exs, plain=True, outdir=od)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", choices=["primary", "fallback", "large", "high"], default=None)
    a = ap.parse_args()
    avail = json.load(open(OUT / "qualitative_selection_manifest.json"))["datasets"]
    ok = lambda ds: avail.get(ds, {}).get("status") == "OK"
    if a.only in (None, "primary"):
        if ok("dsifn") and ok("sysu"):
            render(["dsifn", "sysu"], "ORBIT_Qualitative_DSIFN_SYSU")
        if ok("whu") and ok("levir_plus"):
            render(["whu", "levir_plus"], "ORBIT_Qualitative_WHU_LEVIR")
    if a.only in (None, "primary"):
        contact_sheets(); tables_and_captions()
    if a.only == "high":
        render_high()
    if a.only == "large":
        render_large()
    if a.only in (None, "fallback"):
        for ds in ("dsifn", "sysu", "whu", "levir_plus"):
            if ok(ds):
                render([ds], f"fallback/ORBIT_Qualitative_{ds}", letters="ab")
