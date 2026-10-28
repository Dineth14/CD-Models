#!/usr/bin/env python3
"""Recover the source coordinates of the WHU-CD 256x256 patches (orbit_v1) once the legacy folder is readable.

  python scripts/locate_whu_patches.py --patches <WHU-CD dir with {train,val,test}/A> --whole-train 2012_train.tif --whole-test 2012_test.tif --out coords.csv

Exact pixel equality against the nonoverlapping 256 grid of the official whole-area 2012 images (they come from the official
archive 'Building change detection dataset_add.zip', 1. The two-period image data/2012/whole_image/{train,test}/image).
Reports located / ambiguous / unmatched patches, whether any two patches share a grid cell, and how many val/test patches touch
a train patch (spatial separation).  Writes nothing under the dataset directories.
"""
import argparse, csv, json, os, sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cdbench.data.locate import locate_patches  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser()
ap.add_argument("--patches", required=True); ap.add_argument("--whole-train", required=True); ap.add_argument("--whole-test", required=True)
ap.add_argument("--size", type=int, default=256); ap.add_argument("--out", required=True)
a = ap.parse_args()
root = Path(a.patches)
whole = {"train_area": np.asarray(Image.open(a.whole_train).convert("RGB")), "test_area": np.asarray(Image.open(a.whole_test).convert("RGB"))}
patches = [(sp, n, np.asarray(Image.open(root / sp / "A" / n).convert("RGB"))) for sp in ("train", "val", "test") for n in sorted(os.listdir(root / sp / "A"))]
res = locate_patches(whole, patches, a.size)
with open(a.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["split", "name", "area", "origin_y", "origin_x"]); w.writeheader(); w.writerows(res.pop("rows"))
print(json.dumps({k: (v if not isinstance(v, list) else {"n": len(v), "examples": v[:5]}) for k, v in res.items()}, indent=2))
