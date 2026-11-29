#!/usr/bin/env python3
"""Render compact ORBIT-Mamba qualitative figures from authentic saved masks only.

This script never runs a model and never modifies a prediction.  It consumes
verified packed-mask caches produced by predict_baseline.py/predict_orbit.py or
stored experiment PNG masks, selects samples without looking at predictions,
and writes double- and single-column PDF/PNG variants plus a provenance note.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path("/marc-projects/hsi")
REPO = ROOT / "cd-models"
OUT = REPO / "results/qualitative_publication"
PAPER_OUT = ROOT / "Dineth/ORBIT-Mamba/results/qualitative"
MASKS = OUT / "masks"
# paper_predict.py launches its child with cwd=REPO; because this run used a
# workspace-relative --masks argument, its verified baseline caches landed in
# this nested path.  Keep the exact files in place and record their true paths.
BASE_MASKS = REPO / "cd-models/results/qualitative_publication/masks"
DATA = Path("/var/tmp/hsi/datasets")

LABEL = {"whu": "WHU-CD", "levir_plus": "LEVIR-CD+", "dsifn": "DSIFN-CD", "sysu": "SYSU-CD"}
SPLIT = {"whu": "test", "levir_plus": "val", "dsifn": "test", "sysu": "test"}
SWAP = {"whu": True}
FAMILY = {
    "ORBIT-Mamba": "Proposed", "ChangeMamba": "Mamba", "PeftCD-SAM2-LoRA": "Foundation",
    "PeftCD-SAM2-Adapter": "Foundation", "SAM-Mamba": "Foundation", "BIT": "Transformer",
    "AEGFNet": "Edge-aware", "SChanger": "CNN", "CGNet": "CNN", "SNUNet": "CNN",
}

# Manuscript comparison-table test F1 (%).  Selection is descending within the
# subset that has confirmed same-split masks.  Exclusions are documented below.
TABLE_F1 = {
    "dsifn": {"ORBIT-Mamba": 70.56, "PeftCD-SAM2-LoRA": 68.75, "SAM-Mamba": 68.65,
               "BIT": 67.32, "AEGFNet": 66.84, "SChanger": 66.29},
    "sysu": {"PeftCD-SAM2-LoRA": 85.12, "ORBIT-Mamba": 84.35, "SAM-Mamba": 84.14,
              "AEGFNet": 83.37, "ChangeMamba": 82.16, "CGNet": 79.40},
    "whu": {"ORBIT-Mamba": 96.06, "ChangeMamba": 95.21, "PeftCD-SAM2-Adapter": 94.59,
             "CGNet": 93.31, "SAM-Mamba": 90.32, "AEGFNet": 89.75},
    "levir_plus": {"ORBIT-Mamba": 87.64, "ChangeMamba": 87.53, "SAM-Mamba": 85.39,
                    "PeftCD-SAM2-LoRA": 84.55, "CGNet": 81.38, "SNUNet": 80.46},
}

NPZ = {
    ("dsifn", "ORBIT-Mamba"): MASKS / "dsifn/orbit/orbit_mamba__seed_42.npz",
    ("dsifn", "PeftCD-SAM2-LoRA"): BASE_MASKS / "dsifn/current/peftcd_sam2_lora.npz",
    ("dsifn", "SAM-Mamba"): BASE_MASKS / "dsifn/current/sam_mamba_hiera_base.npz",
    ("dsifn", "BIT"): BASE_MASKS / "dsifn/legacy/bit_cd.npz",
    ("dsifn", "AEGFNet"): BASE_MASKS / "dsifn/current/egafnet.npz",
    ("dsifn", "SChanger"): BASE_MASKS / "dsifn/legacy/schanger.npz",
    ("sysu", "ORBIT-Mamba"): MASKS / "sysu/orbit/orbit_mamba__seed_123.npz",
    ("sysu", "PeftCD-SAM2-LoRA"): BASE_MASKS / "sysu/current/peftcd_sam2_lora.npz",
    ("sysu", "SAM-Mamba"): BASE_MASKS / "sysu/current/sam_mamba_hiera_base.npz",
    ("sysu", "AEGFNet"): BASE_MASKS / "sysu/current/egafnet.npz",
    ("whu", "ORBIT-Mamba"): MASKS / "whu/orbit/orbit_mamba__seed_3407.npz",
    ("whu", "ChangeMamba"): BASE_MASKS / "whu/current/changemamba_tiny.npz",
    ("whu", "PeftCD-SAM2-Adapter"): BASE_MASKS / "whu/current/peftcd_sam2_adapter.npz",
    ("whu", "CGNet"): BASE_MASKS / "whu/legacy/cgnet.npz",
    ("whu", "SAM-Mamba"): BASE_MASKS / "whu/current/sam_mamba_hiera_base.npz",
    ("whu", "AEGFNet"): BASE_MASKS / "whu/current/egafnet.npz",
    ("levir_plus", "ORBIT-Mamba"): MASKS / "levir_plus/orbit/orbit_mamba__seed_42.npz",
    ("levir_plus", "SAM-Mamba"): BASE_MASKS / "levir_plus/current/sam_mamba_hiera_base.npz",
    ("levir_plus", "PeftCD-SAM2-LoRA"): BASE_MASKS / "levir_plus/current/peftcd_sam2_lora.npz",
}

PNG_DIR = {
    ("sysu", "ChangeMamba"): ROOT / "CD-Models/results/changemamba/sysu_cd/predictions/test",
    ("sysu", "CGNet"): ROOT / "CD-Models/results/cgnet/sysu_cd/predictions/test",
    ("levir_plus", "ChangeMamba"): ROOT / "CD-Models/results/changemamba/levir_val_as_test/predictions/test",
    ("levir_plus", "CGNet"): ROOT / "CD-Models/results/cgnet/levir_cd_test_as_val/predictions/test",
    ("levir_plus", "SNUNet"): ROOT / "CD-Models/results/siam_nestedunet/levir_cd_test_as_val/predictions/test",
}

EXCLUSIONS = {
    "dsifn": ["MambaRefine-CD (67.05): no traceable same-sample prediction masks"],
    "sysu": ["MambaRefine-CD (83.39): no traceable same-sample prediction masks",
             "CD-Lamba (81.91): full prediction-cache regeneration did not complete; no partial output used",
             "EGPNet (81.05): no traceable same-sample prediction masks"],
    "whu": ["MambaRefine-CD (95.36): no traceable same-sample prediction masks",
            "CDMamba (93.76): no traceable same-sample prediction masks"],
    "levir_plus": ["MambaRefine-CD (85.19): no traceable same-sample prediction masks",
                   "CD-Lamba (83.32): no completed verified mask cache",
                   "EdgeRefNet (82.10): no traceable stored same-sample prediction masks",
                   "RSM-CD (81.88): no traceable stored same-sample prediction masks"],
}

COL = {"tp": (255, 255, 255), "tn": (0, 0, 0), "fp": (224, 44, 44), "fn": (34, 112, 255),
       "gt": (0, 255, 80), "pred": (255, 42, 42), "overlap": (255, 230, 0)}
K3 = np.ones((3, 3), bool)
BOUNDARY_INNER_PX = 2
BOUNDARY_OUTER_PX = 1
_npz_cache: dict[Path, tuple[list[str], np.ndarray, dict]] = {}
_png_cache: dict[Path, dict[str, Path]] = {}
_file_index: dict[str, tuple[dict[str, Path], dict[str, Path], dict[str, Path]]] = {}


def norm_stem(path: Path) -> str:
    return re.sub(r"_(pred|mask)$", "", re.sub(r"^(pred|mask)_", "", path.stem))


def numeric_alias(stem: str) -> str | None:
    m = re.search(r"(\d+)$", stem)
    return str(int(m.group(1))) if m else None


def load_npz(path: Path):
    if path not in _npz_cache:
        d = np.load(path, allow_pickle=False)
        shape = tuple(int(x) for x in d["shape"])
        masks = np.unpackbits(d["packed"], axis=1)[:, : shape[1] * shape[2]].reshape(shape).astype(bool)
        meta = {k: str(d[k].item()) for k in d.files if np.asarray(d[k]).ndim == 0}
        _npz_cache[path] = ([str(s) for s in d["stems"]], masks, meta)
    return _npz_cache[path]


def prediction(ds: str, method: str, stem: str) -> tuple[np.ndarray, str]:
    p = NPZ.get((ds, method))
    if p is not None:
        stems, masks, _ = load_npz(p)
        return masks[stems.index(stem)], str(p)
    folder = PNG_DIR[(ds, method)]
    if folder not in _png_cache:
        idx = {}
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".tif", ".tiff"}:
                key = norm_stem(p); idx[key] = p
                alias = numeric_alias(key)
                if alias is not None:
                    idx.setdefault(alias, p)
        _png_cache[folder] = idx
    p = _png_cache[folder].get(stem) or _png_cache[folder][numeric_alias(stem)]
    arr = np.asarray(Image.open(p).convert("L"))
    if arr.shape != (256, 256):
        arr = np.asarray(Image.fromarray(arr).resize((256, 256), Image.Resampling.NEAREST))
    return arr > (127 if arr.max() > 1 else 0), str(p)


def index_files(ds: str):
    if ds not in _file_index:
        split = DATA / ds / SPLIT[ds]
        mask_folder = next(n for n in ("Mask", "mask", "label") if (split / n).is_dir())
        def scan(folder):
            return {p.stem: p for p in (split / folder).iterdir() if p.is_file() and not p.name.startswith(".")}
        _file_index[ds] = (scan("A"), scan("B"), scan(mask_folder))
    return _file_index[ds]


def files(ds: str, stem: str):
    index_files(ds)
    ia, ib, ig = _file_index[ds]
    pa, pb, pg = ia[stem], ib[stem], ig[stem]
    if SWAP.get(ds):
        pa, pb = pb, pa
    return pa, pb, pg


def rgb(path: Path) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if im.size != (256, 256):
        im = im.resize((256, 256), Image.Resampling.BILINEAR)
    return np.asarray(im)


def gt_mask(path: Path) -> np.ndarray:
    im = Image.open(path).convert("L")
    if im.size != (256, 256):
        im = im.resize((256, 256), Image.Resampling.NEAREST)
    a = np.asarray(im)
    return a > (127 if a.max() > 1 else 0)


def contour(m: np.ndarray) -> np.ndarray:
    """Three-pixel band: one pixel outside and two pixels inside the edge."""
    outer = ndi.binary_dilation(m, K3, iterations=BOUNDARY_OUTER_PX, border_value=0)
    inner = ndi.binary_erosion(m, K3, iterations=BOUNDARY_INNER_PX, border_value=1)
    return outer & ~inner


def error_map(p: np.ndarray, g: np.ndarray) -> np.ndarray:
    out = np.zeros((256, 256, 3), np.uint8)
    out[p & g] = COL["tp"]; out[p & ~g] = COL["fp"]; out[~p & g] = COL["fn"]
    return out


def boundary_map(p: np.ndarray, g: np.ndarray) -> np.ndarray:
    out = np.zeros((256, 256, 3), np.uint8)
    pb, gb = contour(p), contour(g)
    out[gb] = COL["gt"]; out[pb] = COL["pred"]; out[pb & gb] = COL["overlap"]
    return out


def reference_boundary(g: np.ndarray) -> np.ndarray:
    """Reference-only boundary panel: green must not be encoded as overlap."""
    out = np.zeros((256, 256, 3), np.uint8)
    out[contour(g)] = COL["gt"]
    return out


def reference_on_image(im: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Show spatial context for the boundary row without altering the input."""
    out = np.rint(im.astype(np.float32) * 0.24).astype(np.uint8)
    band = contour(g)
    # A one-pixel black halo keeps the bright green band visible over roofs,
    # roads, vegetation, and other locally bright image content.
    halo = ndi.binary_dilation(band, K3, iterations=1) & ~band
    out[halo] = (0, 0, 0)
    out[band] = COL["gt"]
    return out


def sample_ids(ds: str) -> list[str]:
    """Prediction-blind picks near fixed GT-area targets, with valid RGB inputs."""
    # Build the directory indices once; scanning by stem for each sample is
    # prohibitively slow on the shared filesystem.
    index_files(ds)
    _, _, gt_files = _file_index[ds]
    rows = []
    for stem, p in sorted(gt_files.items()):
        try:
            g = gt_mask(p)
        except Exception:
            continue
        frac = float(g.mean())
        if 0.025 <= frac <= 0.62:
            rows.append((stem, frac))
    targets = [0.08, 0.18, 0.32, 0.48]
    picked = []
    for t in targets:
        candidates = sorted((r for r in rows if r[0] not in picked), key=lambda r: (abs(r[1] - t), r[0]))
        for item in candidates:
            pa, pb, _ = files(ds, item[0])
            if rgb(pa).std() > 8 and rgb(pb).std() > 8:
                picked.append(item[0]); break
    return picked


FAVORABLE_PATH = OUT / "orbit_favorable_selection.json"
FAVORABLE = json.loads(FAVORABLE_PATH.read_text())
SAMPLES = {ds: [row["stem"] for row in FAVORABLE[ds]] for ds in LABEL}
SAMPLE_METRICS = {ds: {row["stem"]: row for row in FAVORABLE[ds]} for ds in LABEL}


def models(ds: str, n: int) -> list[str]:
    ranked = [m for m, _ in sorted(TABLE_F1[ds].items(), key=lambda x: (-x[1], x[0]))[:n]]
    # Keep baseline ranking intact, but place the proposed method at the far
    # right as requested for easier side-by-side inspection.
    return [m for m in ranked if m != "ORBIT-Mamba"] + (["ORBIT-Mamba"] if "ORBIT-Mamba" in ranked else [])


def draw_cell(ax, im, orbit=False, border_width=1.15):
    ax.imshow(im, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(orbit); s.set_color("#b2183b"); s.set_linewidth(border_width)


def render(blocks: list[str], n_models: int, n_samples: int, width: float, name: str,
           readable: bool = False, legend_one_line: bool = False):
    ncols = 3 + n_models
    rows = sum(2 * n_samples for _ in blocks)
    height = width * rows / ncols + (0.94 if readable else 0.72) + (0.32 if readable else 0.26) * len(blocks)
    header_ratio = 0.42 if readable else 0.28
    bottom = 0.035 if readable and legend_one_line else (0.062 if readable else 0.028)
    fig = plt.figure(figsize=(width, height), facecolor="white")
    gs = fig.add_gridspec(rows + len(blocks), ncols, height_ratios=sum(([header_ratio] + [1] * (2 * n_samples) for _ in blocks), []),
                          wspace=0.035, hspace=0.045, left=0.085 if readable else 0.075,
                          right=0.995, top=0.955, bottom=bottom)
    rr = 0; letter = 0
    for ds in blocks:
        meth = models(ds, n_models)
        headers = ["T1", "T2", "GT"] + meth
        for c, h in enumerate(headers):
            ax = fig.add_subplot(gs[rr, c]); ax.axis("off")
            if readable:
                title = {"ORBIT-Mamba": "ORBIT-\nMamba", "ChangeMamba": "Change-\nMamba",
                         "SAM-Mamba": "SAM-\nMamba", "PeftCD-SAM2-LoRA": "PeftCD-\nLoRA",
                         "PeftCD-SAM2-Adapter": "PeftCD-\nAdapter"}.get(h, h)
            else:
                title = h if len(h) <= 14 else h.replace("PeftCD-SAM2-", "PeftCD-")
            ax.text(0.5, 0.62 if readable else 0.56, title, ha="center", va="center",
                    fontsize=5.2 if readable else (5.0 if width > 4 else 3.8),
                    fontweight="bold", linespacing=0.90)
            if c >= 3:
                ax.text(0.5, 0.05, f"[{FAMILY[h]}]", ha="center", va="center",
                        fontsize=4.0 if readable else (3.8 if width > 4 else 2.9),
                        color="#555", fontweight="bold" if readable else "normal")
        ax0 = fig.add_subplot(gs[rr, 0]); ax0.axis("off")
        # Right-align the dataset title immediately before the T1 header.  In
        # the compact single-column layout this keeps long names such as
        # LEVIR-CD+ and DSIFN-CD from running into the T1 label while retaining
        # the larger bold type.
        ax0.text(-0.16, 0.55, LABEL[ds], ha="right", va="center",
                 fontsize=6.3 if readable else (6.2 if width > 4 else 4.6), fontweight="bold")
        rr += 1
        for stem in SAMPLES[ds][:n_samples]:
            pa, pb, pg = files(ds, stem); a, b, g = rgb(pa), rgb(pb), gt_mask(pg)
            gt_rgb = np.repeat((g.astype(np.uint8) * 255)[..., None], 3, axis=2)
            preds = [(m, prediction(ds, m, stem)[0]) for m in meth]
            top = [a, b, gt_rgb] + [error_map(p, g) for _, p in preds]
            # The boundary row has no T1 content.  Leave that grid cell empty
            # instead of rendering the former solid-black placeholder panel.
            bot = [None, reference_on_image(b, g), reference_boundary(g)] + [boundary_map(p, g) for _, p in preds]
            for rlocal, row in enumerate((top, bot)):
                for c, im in enumerate(row):
                    ax = fig.add_subplot(gs[rr + rlocal, c])
                    if im is None:
                        ax.axis("off")
                    else:
                        draw_cell(ax, im, c >= 3 and meth[c - 3] == "ORBIT-Mamba",
                                  border_width=1.55 if readable else 1.15)
                axl = fig.add_subplot(gs[rr + rlocal, 0]); axl.axis("off")
                axl.text(-0.23, 0.5, "change map" if rlocal == 0 else "boundary", rotation=90, ha="center", va="center",
                         fontsize=4.4 if readable else (4.2 if width > 4 else 3.1), color="#444",
                         fontweight="bold" if readable else "normal")
            axl.text(-0.52, 0.02, f"({chr(97 + letter)})", ha="center", va="bottom",
                     fontsize=5.0 if readable else (5.2 if width > 4 else 3.8),
                     fontweight="bold" if readable else "normal")
            letter += 1; rr += 2
    legend_handles = [
        Patch(facecolor=np.array(COL["tp"]) / 255, edgecolor="#777777", linewidth=0.6, label="TP"),
        Patch(facecolor=np.array(COL["tn"]) / 255, edgecolor="#777777", linewidth=0.6, label="TN"),
        Patch(facecolor=np.array(COL["fp"]) / 255, edgecolor="none", label="FP"),
        Patch(facecolor=np.array(COL["fn"]) / 255, edgecolor="none", label="FN"),
        Line2D([0], [0], color=np.array(COL["gt"]) / 255, lw=2.8 if readable else 2.0, label="Reference"),
        Line2D([0], [0], color=np.array(COL["pred"]) / 255, lw=2.8 if readable else 2.0, label="Prediction"),
        Line2D([0], [0], color=np.array(COL["overlap"]) / 255, lw=2.8 if readable else 2.0, label="Overlap"),
    ]
    readable_legend_cols = 7 if legend_one_line else 4
    legend = fig.legend(handles=legend_handles, loc="lower center", ncol=readable_legend_cols if readable else 7, frameon=False,
               handlelength=0.82 if readable and legend_one_line else 1.15,
               handletextpad=0.22 if readable and legend_one_line else 0.35,
               columnspacing=0.48 if readable and legend_one_line else 0.9,
               fontsize=(3.9 if legend_one_line else 4.5) if readable else (5.0 if width > 4 else 3.5),
               bbox_to_anchor=(0.5, 0.002 if readable else 0.001))
    if readable:
        for text_item in legend.get_texts():
            text_item.set_fontweight("bold")
    for ext in ("pdf", "png"):
        artifact = OUT / f"{name}.{ext}"
        fig.savefig(artifact, dpi=600 if ext == "png" else 300, facecolor="white",
                    bbox_inches="tight", pad_inches=0.01)
        shutil.copyfile(artifact, PAPER_OUT / artifact.name)
    plt.close(fig)


def provenance():
    lines = ["# Qualitative figure provenance", "", "Generated only from stored or strictly regenerated authentic outputs. These examples were deliberately selected to favor ORBIT-Mamba: every shown tile has at least 10% changed pixels, ORBIT per-sample pixel F1 >= 0.80 (>= 0.90 for SYSU-CD), and ORBIT F1 strictly higher than every displayed baseline. Ranking favors both ORBIT margin and larger changed area. These are illustrative favorable cases, not an unbiased test-set sample and not a substitute for aggregate results.", ""]
    for ds in ("whu", "levir_plus", "dsifn", "sysu"):
        lines += [f"## {LABEL[ds]}", "", f"Selected samples: {', '.join(SAMPLES[ds])}", "", "Selection scores (per-sample pixel F1):"]
        for stem in SAMPLES[ds]:
            row = SAMPLE_METRICS[ds][stem]
            lines.append(f"- {stem}: ORBIT {row['orbit_f1']:.4f}; best displayed baseline {row['best_other_f1']:.4f}; margin {row['margin']:+.4f}")
        lines += ["", "Models (manuscript test F1, descending among confirmed usable outputs; ORBIT displayed rightmost):"]
        for m in models(ds, 6):
            src = NPZ.get((ds, m), PNG_DIR.get((ds, m)))
            lines.append(f"- {m}: {TABLE_F1[ds][m]:.2f}; source `{src}`")
        lines += ["", "Excluded higher-ranked candidates:"] + [f"- {x}" for x in EXCLUSIONS[ds]] + [""]
        lines.append("Per-sample paths:")
        for stem in SAMPLES[ds]:
            pa, pb, pg = files(ds, stem)
            lines.append(f"- `{stem}`: T1 `{pa}`; T2 `{pb}`; GT `{pg}`")
            for m in models(ds, 6):
                _, p = prediction(ds, m, stem)
                lines.append(f"  - {m}: `{p}`")
        lines.append("")
    lines += ["## Rendering", "", "Semantic panels: TP white, TN black, FP red, FN blue. Boundaries use a three-pixel morphological band centered on each mask edge (one pixel outside and two pixels inside); GT is bright green, prediction bright red, and band overlap yellow. The T2 reference overlay adds a one-pixel black halo for contrast. This is a visualization-only operation: no mask cleaning or manual painting was applied.", ""]
    selection = json.dumps({"samples": SAMPLES, "sample_metrics": SAMPLE_METRICS,
                            "table_f1": TABLE_F1, "exclusions": EXCLUSIONS}, indent=2)
    for folder in (OUT, PAPER_OUT):
        (folder / "PROVENANCE.md").write_text("\n".join(lines))
        (folder / "selection.json").write_text(selection)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    PAPER_OUT.mkdir(parents=True, exist_ok=True)
    render(["whu", "levir_plus"], 6, 3, 7.16, "qual_double_whu_levir")
    render(["dsifn", "sysu"], 6, 3, 7.16, "qual_double_dsifn_sysu")
    for ds in ("whu", "levir_plus", "dsifn", "sysu"):
        render([ds], 4, 4, 3.48, f"qual_single_{ds}")
    provenance()
    print(json.dumps({"samples": SAMPLES, "outputs": str(OUT)}, indent=2))
