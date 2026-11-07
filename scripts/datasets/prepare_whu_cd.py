#!/usr/bin/env python
"""Build the WHU-CD 256x256 patch POOL (candidate patches) from the official whole-image GeoTIFFs.

Facts established from the official archive (`Building change detection dataset_add`):
  2012/2016 whole images: train 21243x15354, test 11265x15354 (WxH), RGB uint8; change_label: bool {0,1}.
Hypothesis checked here (NOT proven): the widely used 7620-patch version is the horizontally concatenated image
(train|test, 32508x15354) cropped into non-overlapping 256x256 patches with zero padding to 127 cols x 60 rows
= 7620 patches, then split 80/10/10 (6096/762/762). The count matches exactly; the ASSIGNMENT is not recoverable
from the archive, so every patch is written with split = "unassigned". Nothing here creates an orbit_v1 split.

Outputs (under --out): manifest.csv (patch id, row, col, x, y, source region, padded flag, change fraction, pixel
SHA256 of T1/T2/label), provenance.json, contact_sheet.png. Patch pixels are NOT written unless --write-patches.
Pixel hash = sha256 of the C-contiguous uint8 array bytes (HxWx3 for images, HxW with 0/1 for labels).
"""
from __future__ import annotations

import argparse, csv, hashlib, json, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
P = 256


def load_rgb(path: Path) -> np.ndarray:
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return a


def load_mask(path: Path) -> np.ndarray:
    im = Image.open(path)
    a = np.asarray(im)
    vals = np.unique(a)
    if not set(vals.tolist()) <= {0, 1, 255}:
        raise SystemExit(f"{path}: unexpected label values {vals[:10]}")
    return (a > 0).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="dir written by extract_whu_cd_whole.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--order", choices=["train_test", "test_train"], default="train_test")
    ap.add_argument("--write-patches", default=None, help="optional dir: write all patches as PNG (A/B/label)")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    order = a.order.split("_")
    t0 = time.time()

    imgs, lab, widths = {}, [], []
    for y in ("2012", "2016"):
        imgs[y] = np.concatenate([load_rgb(raw / f"whole_image/{s}/image/{y}_{s}.tif") for s in order], axis=1)
    lab = np.concatenate([load_mask(raw / f"change_label/{s}/change_label.tif") for s in order], axis=1)
    H, W, _ = imgs["2012"].shape
    assert imgs["2016"].shape == imgs["2012"].shape and lab.shape == (H, W), (imgs["2016"].shape, lab.shape, (H, W))
    # width of the first region, for source labelling
    first = Image.open(raw / f"whole_image/{order[0]}/image/2012_{order[0]}.tif").size[0]
    rows, cols = -(-H // P), -(-W // P)
    padH, padW = rows * P, cols * P
    def pad(x):
        pw = [(0, padH - H), (0, padW - W)] + [(0, 0)] * (x.ndim - 2)
        return np.pad(x, pw)
    t1, t2, ch = pad(imgs["2012"]), pad(imgs["2016"]), pad(lab)
    del imgs
    print(f"concatenated {W}x{H}; grid {cols} cols x {rows} rows = {cols*rows} patches ({time.time()-t0:.0f}s)")

    wp = Path(a.write_patches) if a.write_patches else None
    if wp:
        for k in ("A", "B", "label"):
            (wp / k).mkdir(parents=True, exist_ok=True)
    recs = []
    for r in range(rows):
        for c in range(cols):
            y0, x0 = r * P, c * P
            A_, B_, L_ = t1[y0:y0+P, x0:x0+P], t2[y0:y0+P, x0:x0+P], ch[y0:y0+P, x0:x0+P]
            padded = (y0 + P > H) or (x0 + P > W)
            src = order[0] if x0 + P <= first else (order[1] if x0 >= first else "straddle")
            pid = f"r{r:02d}_c{c:03d}"
            h = lambda z: hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest()
            recs.append({"patch_id": pid, "row": r, "col": c, "x": x0, "y": y0, "w": P, "h": P, "source_region": src,
                         "padded": int(padded), "change_fraction": float(L_.mean()),
                         "sha256_t1": h(A_), "sha256_t2": h(B_), "sha256_label": h(L_), "split": "unassigned"})
            if wp:
                Image.fromarray(A_).save(wp / "A" / f"{pid}.png"); Image.fromarray(B_).save(wp / "B" / f"{pid}.png")
                Image.fromarray(L_ * 255).save(wp / "label" / f"{pid}.png")
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0])); w.writeheader(); w.writerows(recs)

    # contact sheet: 4 patches with the most change, 2 with a little, 2 empty; T1 | T2 | label
    unp = [x for x in recs if not x["padded"]]
    by = sorted(unp, key=lambda x: -x["change_fraction"])
    pick = by[:4] + [x for x in by if 0.01 < x["change_fraction"] < 0.05][:2] + [x for x in unp if x["change_fraction"] == 0][:2]
    sheet = Image.new("RGB", (3 * P, len(pick) * P))
    for i, x in enumerate(pick):
        y0, x0 = x["y"], x["x"]
        sheet.paste(Image.fromarray(t1[y0:y0+P, x0:x0+P]), (0, i * P))
        sheet.paste(Image.fromarray(t2[y0:y0+P, x0:x0+P]), (P, i * P))
        sheet.paste(Image.fromarray(ch[y0:y0+P, x0:x0+P] * 255).convert("RGB"), (2 * P, i * P))
    sheet.save(out / "contact_sheet.png")
    prov = {"source": "official WHU-CD archive 'Building change detection dataset_add' (gpcv.whu.edu.cn)",
            "order": a.order, "concatenated_size_WxH": [W, H], "patch": P, "stride": P, "overlap": False,
            "grid_cols": cols, "grid_rows": rows, "n_patches": len(recs), "padded_patches": sum(r["padded"] for r in recs),
            "hypothesis": "7620 = ceil(32508/256) x ceil(15354/256) = 127 x 60 (count only; split assignment unknown)",
            "split": "unassigned (NOT orbit_v1)", "label_encoding": "bool 0=unchanged 1=changed (raw already 0/1)",
            "pixel_hash": "sha256 of C-contiguous uint8 bytes", "contact_sheet_rows": [x["patch_id"] for x in pick],
            "seconds": round(time.time() - t0, 1)}
    (out / "provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps(prov, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
