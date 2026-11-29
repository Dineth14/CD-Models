#!/usr/bin/env python
"""STEP 4: render Fig. 5 (WHU-CD + LEVIR-CD+) and Fig. 6 (DSIFN-CD + SYSU-CD) on a 600-dpi pixel grid in the design of the paper's existing figures.

Per sample two rows: change map (T1, T2, GT, error maps TP white / TN black / FP red / FN blue) and boundary (T1 blank, darkened T2 + green GT contour, GT contour
on black, per-model green/red/yellow contours on black).  Columns: T1 | T2 | GT | 6 competitors (grouped CNN > Transformer > Edge-aware > Mamba > Foundation) | ORBIT-Mamba
(crimson cell borders).  Contours: 1-px inner boundary (the BF1 evaluator's operator) at native 256 x 256; yellow = predicted-contour pixels within 1 px of the GT contour
(visualisation tolerance).  Nothing is re-thresholded or post-processed.  Caption lives outside the graphics file."""
import argparse, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_common import REPO, DS_LABEL, TYPE_ORDER, display, type_tag, load_pair, mask_at
from cdbench.metrics.boundary import extract_boundary

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(REPO / "results/qualitative_paper")); ap.add_argument("--dpi", type=int, default=600)
a = ap.parse_args(); OUT = Path(a.out)
fam = {}
import csv
for r in csv.DictReader(open(REPO / "results/reports/experiment_completion_matrix.csv")):
    fam[r["model"]] = r["family"]
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "serif",
                     "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "STIXGeneral"], "axes.linewidth": 0})
LM, GX, GY, GS, TOPH, DSH, COLH, LEGH, MG = 180, 12, 12, 24, 90, 70, 130, 90, 10
NCOL = 10                                   # T1, T2, GT, 6 competitors, ORBIT-Mamba
W = 180 + 9 * 448 + 8 * GX                  # 4308 px = 7.18 in, as specified
CELL = (W - LM - (NCOL - 1) * GX) // NCOL   # 402 px: the 448-px cell of the 9-column spec cannot hold 10 columns in 7.18 in
RGB = {"tp": (255, 255, 255), "tn": (0, 0, 0), "fp": (220, 40, 40), "fn": (30, 110, 255), "green": (0, 200, 90), "red": (255, 40, 40), "yellow": (255, 214, 0)}
CRIMSON = "#C0233B"; GRAY = "#808080"


def up_rgb(im):
    return np.asarray(Image.fromarray(im).resize((CELL, CELL), Image.LANCZOS))


def up_mask(m):
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((CELL, CELL), Image.NEAREST)) > 127


def err_map(P, G):
    o = np.zeros(P.shape + (3,), np.uint8); o[G & P] = RGB["tp"]; o[~G & ~P] = RGB["tn"]; o[~G & P] = RGB["fp"]; o[G & ~P] = RGB["fn"]
    return np.asarray(Image.fromarray(o).resize((CELL, CELL), Image.NEAREST))


def contour_panel(bg, P, G, with_pred=True):
    """bg: 448 RGB; contours computed at native 256 then nearest-upscaled."""
    out = bg.copy(); gb = extract_boundary(G)
    out[up_mask(gb)] = RGB["green"]
    if with_pred:
        pb = extract_boundary(P)
        near = ndi.distance_transform_edt(~gb) <= 1.0
        out[up_mask(pb)] = RGB["red"]
        out[up_mask(pb & near)] = RGB["yellow"]           # exact/1-px overlap drawn on top
    return out


def sample_cells(ds, stem, comps, orbit_mask, gt_npz):
    t1, t2 = load_pair(ds, stem)
    G = mask_at(Path(gt_npz), stem)
    preds = [(display(c["architecture"]), mask_at(Path(c["mask"]), stem)) for c in comps] + [("ORBIT-Mamba", mask_at(Path(orbit_mask), stem))]
    for n, P in preds:
        assert P.shape == G.shape == (256, 256) == t1.shape[:2] == t2.shape[:2], (ds, stem, n, P.shape, G.shape)
    black = np.zeros((CELL, CELL, 3), np.uint8)
    dark = (up_rgb(t2).astype(float) * 0.32).astype(np.uint8)
    row1 = [up_rgb(t1), up_rgb(t2), np.asarray(Image.fromarray(np.where(G[..., None], 255, 0).astype(np.uint8).repeat(3, 2)).resize((CELL, CELL), Image.NEAREST))] + [err_map(P, G) for _, P in preds]
    row2 = [None, contour_panel(dark, G, G, with_pred=False), contour_panel(black, G, G, with_pred=False)] + [contour_panel(black, P, G) for _, P in preds]
    return row1, row2


def figure(ds_list, name):
    blocks = []
    for ds in ds_list:
        ms = json.load(open(OUT / f"model_selection_{ds}.json"))
        comps = sorted(ms["competitors_top6"], key=lambda c: (TYPE_ORDER.index(type_tag(c["architecture"], fam.get(c["architecture"], ""))), display(c["architecture"])))
        blocks.append((ds, ms, comps))
    # vertical layout
    y = MG; layout = []; y += TOPH
    for bi, (ds, ms, comps) in enumerate(blocks):
        if bi: y += GS
        layout.append(("ds", ds, y)); y += DSH; layout.append(("col", ds, y)); y += COLH
        for si in range(2):
            if si: y += GS
            layout.append(("sample", (ds, si), y)); y += 2 * CELL + GY
    legend_y = y + 8; H = legend_y + LEGH + MG
    fig = plt.figure(figsize=(W / a.dpi, H / a.dpi), dpi=a.dpi, facecolor="white")
    fx = lambda x: x / W; fy = lambda yy: 1 - yy / H
    cx = lambda c: LM + c * (CELL + GX)
    pt = lambda p: p
    # group headers (top only)
    hy = MG + TOPH * 0.45
    for txt, c0, c1 in (("Bi-temporal input", 0, 1), ("Reference", 2, 2), ("Predictions", 3, NCOL - 1)):
        xm = (cx(c0) + cx(c1) + CELL) / 2
        fig.text(fx(xm), fy(hy), txt, ha="center", va="center", fontsize=7, style="italic")
        fig.add_artist(Line2D([fx(cx(c0) + 6), fx(cx(c1) + CELL - 6)], [fy(MG + TOPH - 14)] * 2, color="black", lw=0.5))
    letter = 0; letters = "abcdef"
    for kind, key, y0 in layout:
        if kind == "ds":
            fig.text(fx(8), fy(y0 + DSH * 0.55), DS_LABEL[key], ha="left", va="center", fontsize=7, weight="bold")
        elif kind == "col":
            ds = key; ms = next(b for b in blocks if b[0] == ds)
            comps = ms[2]
            titles = [("T1", None), ("T2", None), ("GT", None)] + [(display(c["architecture"]), type_tag(c["architecture"], fam.get(c["architecture"], ""))) for c in comps] + [("ORBIT-Mamba", "Proposed")]
            for c, (t, tag) in enumerate(titles):
                xm = cx(c) + CELL / 2
                bold = t == "ORBIT-Mamba"
                tt = fig.text(fx(xm), fy(y0 + 48), t, ha="center", va="center", fontsize=6.5, weight="bold" if bold else "normal")
                wpx = tt.get_window_extent(fig.canvas.get_renderer()).width
                if wpx > CELL + GX - 6:                                   # long model names: shrink to fit the cell (never overlap the neighbour)
                    tt.set_fontsize(max(4.6, 6.5 * (CELL + GX - 6) / wpx))
                if tag:
                    fig.text(fx(xm), fy(y0 + 98), f"[{tag}]", ha="center", va="center", fontsize=5.5, color=GRAY)
        else:
            ds, si = key; b = next(b for b in blocks if b[0] == ds); ms, comps = b[1], b[2]
            smp = ms["samples"][si]; O = ms["orbit"]
            gtp = comps[0]["gt"]
            row1, row2 = sample_cells(ds, smp["image_id"], comps, O["mask"], gtp)
            for r, row in enumerate((row1, row2)):
                yy = y0 + r * (CELL + GY)
                for c, im in enumerate(row):
                    if im is None:
                        continue
                    ax = fig.add_axes([fx(cx(c)), fy(yy + CELL), CELL / W, CELL / H]); ax.imshow(im, interpolation="nearest", aspect="auto"); ax.axis("off")
                    if c == NCOL - 1:
                        ins = (1.2 / 72 * a.dpi / 2) / CELL
                        ax.add_patch(Rectangle((ins, ins), 1 - 2 * ins, 1 - 2 * ins, transform=ax.transAxes, fill=False, ec=CRIMSON, lw=1.2, clip_on=False))
                fig.text(fx(120), fy(yy + CELL / 2), ("change map", "boundary")[r], rotation=90, ha="center", va="center", fontsize=5.5, color=GRAY)
            fig.text(fx(40), fy(y0 + CELL + GY / 2), f"({letters[letter]})", ha="center", va="center", fontsize=6.5)
            letter += 1
    # legend (one centred line)
    items = [("t", "Change map:"), ("sq", RGB["tp"], True), ("t", "TP /"), ("sq", RGB["tn"], False), ("t", "TN /"), ("sq", RGB["fp"], False), ("t", "FP /"), ("sq", RGB["fn"], False), ("t", "FN"),
             ("t", "|"), ("t", "Boundary:"), ("ln", RGB["green"]), ("t", "reference contour (green),"), ("ln", RGB["red"]), ("t", "predicted contour (red),"), ("ln", RGB["yellow"]), ("t", "overlap (yellow)")]
    rend = fig.canvas.get_renderer(); pad = 14; SQ = 40; LN = 52
    def width(it):
        if it[0] == "t":
            t = fig.text(0, 0, it[1], fontsize=6); w = t.get_window_extent(rend).width; t.remove(); return w
        return SQ if it[0] == "sq" else LN
    tot = sum(width(i) for i in items) + pad * (len(items) - 1)
    x = (W - tot) / 2; ly = legend_y + LEGH * 0.45
    for it in items:
        w = width(it)
        if it[0] == "t":
            fig.text(fx(x), fy(ly), it[1], ha="left", va="center", fontsize=6)
        elif it[0] == "sq":
            fig.add_artist(Rectangle((fx(x), fy(ly + SQ / 2)), SQ / W, SQ / H, fc=tuple(v / 255 for v in it[1]), ec="black", lw=0.5 if it[2] or True else 0))
        else:
            fig.add_artist(Line2D([fx(x), fx(x + LN)], [fy(ly)] * 2, color=tuple(v / 255 for v in it[1]), lw=1.4))
        x += w + pad
    stem = OUT / name
    fig.savefig(f"{stem}.pdf", dpi=a.dpi, facecolor="white", pad_inches=0.0)
    fig.savefig(f"{stem}.png", dpi=a.dpi, facecolor="white", pad_inches=0.0)
    fig.savefig(f"{stem}_preview.png", dpi=150, facecolor="white", pad_inches=0.0)
    plt.close(fig); print("wrote", name, f"{W}x{H}px = {W/a.dpi:.2f} x {H/a.dpi:.2f} in")


figure(["whu", "levir_plus"], "fig5_whu_levir_qualitative")
figure(["dsifn", "sysu"], "fig6_dsifn_sysu_qualitative")
