#!/usr/bin/env python3
"""Build a cdbench-readable WHU-CD tree from the OFFICIAL zip ("Building change detection dataset_add.zip").

The official archive ships 256x256 image tiles for 2012 and 2016 (train 1260 / test 690) and per-date BUILDING labels, but the
CHANGE label only as two whole-area rasters.  This script therefore (1) extracts what is needed to a NEW directory, (2) PROVES
the tile grid by pixel-comparing tiles with crops of the whole images (it stops if no hypothesis matches exactly), (3) crops the
whole-area change label with the verified grid, (4) writes lists with a seeded val subset of train tiles.  Nothing inside the
zip or any pre-existing dataset directory is modified.

  python scripts/prepare_whu_official.py --zip <zip> --out <new dir> [--val-fraction 0.2] [--seed 42]
Output: <out>/{train,test}/{A,B,label}/<r_c>.{tif,tif,png}, <out>/list/{train,val,test}.txt, <out>/PREPARE_REPORT.json
"""
import argparse, json, random, shutil, sys, zipfile
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser()
ap.add_argument("--zip", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--val-fraction", type=float, default=0.2); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--tile", type=int, default=512); ap.add_argument("--probe", type=int, default=40)
a = ap.parse_args()
out = Path(a.out)
if out.exists() and any(out.iterdir()):
    sys.exit(f"refusing: {out} is not empty")
out.mkdir(parents=True)
z = zipfile.ZipFile(a.zip)
PRE = "Building change detection dataset_add/1. The two-period image data/"
mem = {i.filename[len(PRE):]: i for i in z.infolist() if i.filename.startswith(PRE) and not i.is_dir()}
raw = out / "_raw"; raw.mkdir()


def extract(rel: str) -> Path:
    dst = raw / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    with z.open(mem[rel]) as s, open(dst, "wb") as d:
        shutil.copyfileobj(s, d, 1 << 22)
    return dst


report = {"zip": str(a.zip), "tile": a.tile, "seed": a.seed, "val_fraction": a.val_fraction}
splits = {}
for sp in ("train", "test"):
    for yr, sub in (("2012", "A"), ("2016", "B")):
        for kind in ("image",):
            names = sorted(n.split("/")[-1] for n in mem if n.startswith(f"{yr}/splited_images/{sp}/{kind}/"))
            d = out / sp / sub; d.mkdir(parents=True, exist_ok=True)
            for n in names:
                with z.open(mem[f"{yr}/splited_images/{sp}/{kind}/{n}"]) as s, open(d / n, "wb") as f:
                    shutil.copyfileobj(s, f)
            splits.setdefault(sp, set()).update(names) if sub == "A" else None
    (out / sp / "label").mkdir(parents=True, exist_ok=True)
report["tiles"] = {k: len(v) for k, v in splits.items()}
B_names = {sp: sorted(p.name for p in (out / sp / "B").iterdir()) for sp in splits}
for sp in splits:
    if sorted(splits[sp]) != B_names[sp]:
        sys.exit(f"{sp}: 2012 and 2016 tile name sets differ")

# ---- verify the tile grid against the whole-area image
# Tile files are named 0_<k>: a running index over a grid of ceil(H/T) x ceil(W/T) windows.  Two orderings (row-major /
# column-major) are possible and edge windows could be zero-padded or end-aligned (shifted back to lie inside the image).
# Observed on the official archive (see PREPARE_REPORT.json): row-major, edge tiles END-ALIGNED (origin clamped to H-T / W-T).
# Every candidate is tested by EXACT pixel equality on all edge tiles plus random interior probes; if no hypothesis matches
# every checked tile the script stops.
import math
grid = {}
for sp in ("train", "test"):
    whole = Image.open(extract(f"2012/whole_image/{sp}/image/2012_{sp}.tif")).convert("RGB")
    W, H = whole.size
    chg = Image.open(extract(f"change_label/{sp}/change_label.tif"))
    report[f"{sp}_whole_size_WxH"] = [W, H]; report[f"{sp}_change_label_size_WxH"] = list(chg.size)
    if chg.size != (W, H):
        sys.exit(f"{sp}: change label size {chg.size} != whole image size {(W, H)}; cannot crop safely")
    T = a.tile
    nrows, ncols = math.ceil(H / T), math.ceil(W / T)
    names = sorted(splits[sp])
    report[f"{sp}_grid"] = {"nrows": nrows, "ncols": ncols, "expected_tiles": nrows * ncols, "found_tiles": len(names)}
    if nrows * ncols != len(names):
        sys.exit(f"{sp}: padded grid {nrows}x{ncols}={nrows * ncols} != {len(names)} tiles; grid assumption invalid")
    ks = sorted(int(n[:-4].split("_")[1]) for n in names)
    if ks != list(range(len(names))) or any(n.split("_")[0] != "0" for n in names):
        sys.exit(f"{sp}: tile names are not 0_<running index>; refusing to guess the grid")
    wa = np.asarray(whole)

    def origin(k, hyp):
        r, c = (k // ncols, k % ncols) if hyp.startswith("row_major") else (k % nrows, k // nrows)
        y0, x0 = r * T, c * T
        if hyp.endswith("end_aligned"):
            y0, x0 = min(y0, H - T), min(x0, W - T)
        return y0, x0

    def is_edge(n, hyp):
        r, c = divmod(int(n[:-4].split("_")[1]), ncols) if hyp.startswith("row_major") else (int(n[:-4].split("_")[1]) % nrows, int(n[:-4].split("_")[1]) // nrows)
        return r == nrows - 1 or c == ncols - 1

    def tile_matches(n, hyp):
        k = int(n[:-4].split("_")[1]); y0, x0 = origin(k, hyp)
        t = np.asarray(Image.open(out / sp / "A" / n).convert("RGB"))
        if t.shape[:2] != (T, T):
            return False
        crop = wa[y0:y0 + T, x0:x0 + T]
        h, w = crop.shape[:2]
        if h == 0 or w == 0:
            return False
        valid_ok = np.array_equal(t[:h, :w], crop)
        pad_ok = (t[h:, :].max(initial=0) == 0) and (t[:, w:].max(initial=0) == 0)   # zero-padded remainder (empty when end-aligned)
        return bool(valid_ok and pad_ok)

    HYPS = ("row_major_end_aligned", "row_major_zero_pad", "col_major_end_aligned", "col_major_zero_pad")

    rng = random.Random(a.seed)
    interior = rng.sample(names, min(a.probe, len(names)))
    scores, checked = {}, {}
    for h in HYPS:
        edge = [n for n in names if is_edge(n, h)]
        chk = sorted(set(interior) | set(edge))
        checked[h] = len(chk)
        scores[h] = sum(tile_matches(n, h) for n in chk)
    best = max(scores, key=scores.get)
    report[f"{sp}_grid_probe"] = {"scores_exact": scores, "tiles_checked": checked}
    if scores[best] != checked[best]:
        sys.exit(f"{sp}: tile grid NOT verified ({scores} exact of {checked}); refusing to crop change labels")
    grid[sp] = best
    del wa, whole
    ca = np.asarray(chg)
    if ca.ndim == 3:
        ca = ca[..., 0]
    vals = sorted(int(v) for v in np.unique(ca))
    report[f"{sp}_change_label_values"] = vals
    if not set(vals) <= {0, 1, 255}:
        sys.exit(f"{sp}: unexpected change-label values {vals[:10]}")
    empty = 0
    for n in names:
        k = int(n[:-4].split("_")[1]); y0, x0 = origin(k, best)
        m = np.zeros((T, T), np.uint8)
        crop = (ca[y0:y0 + T, x0:x0 + T] > 0).astype(np.uint8) * 255
        m[:crop.shape[0], :crop.shape[1]] = crop            # only non-empty remainder under the zero-pad hypothesis
        empty += int(m.max() == 0)
        Image.fromarray(m).save(out / sp / "label" / (n[:-4] + ".png"))
    report[f"{sp}_empty_change_tiles"] = empty
    del ca, chg
report["grid_hypothesis"] = grid

# ---- lists (val = seeded subset of the official train tiles; derived protocol, NOT an official split)
lst = out / "list"; lst.mkdir()
tr = sorted(splits["train"]); rng = random.Random(a.seed)
val = set(rng.sample(tr, int(round(len(tr) * a.val_fraction))))
(lst / "train.txt").write_text("\n".join(n[:-4] + ".tif" for n in tr if n not in val) + "\n")
(lst / "val.txt").write_text("\n".join(n[:-4] + ".tif" for n in tr if n in val) + "\n")
(lst / "test.txt").write_text("\n".join(n[:-4] + ".tif" for n in sorted(splits["test"])) + "\n")
report["lists"] = {"train": len(tr) - len(val), "val": len(val), "test": len(splits["test"])}
shutil.rmtree(raw)
(out / "PREPARE_REPORT.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
