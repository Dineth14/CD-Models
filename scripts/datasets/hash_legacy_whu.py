#!/usr/bin/env python
"""RUN BY THE OWNER of the original WHU-CD folder (6096/762/762 patches). Emits only names + pixel hashes (no pixels).

    python hash_legacy_whu.py --root /marc-projects/hsi/Datasets/WHU-CD --out whu_legacy_hashes.csv

Expected layout: <root>/{train,val,test}/{A,B,label}/<name>.png. Pixel hash = sha256 of the C-contiguous uint8 bytes of the
decoded array: RGB HxWx3 for A/B, and (label > 0) as uint8 0/1, HxW, for label - the same scheme as prepare_whu_cd.py.
Send the CSV back; `verify_whu_cd.py --legacy-hashes` then recovers the exact patch coordinates by hash matching.
"""
import argparse, csv, hashlib
from pathlib import Path

import numpy as np
from PIL import Image


def h(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); root = Path(a.root)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["split", "name", "sha256_t1", "sha256_t2", "sha256_label", "h", "w"])
        for s in ("train", "val", "test"):
            for p in sorted((root / s / "A").iterdir()):
                A_ = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
                B_ = np.asarray(Image.open(root / s / "B" / p.name).convert("RGB"), dtype=np.uint8)
                L_ = (np.asarray(Image.open(root / s / "label" / p.name).convert("L")) > 0).astype(np.uint8)
                w.writerow([s, p.name, h(A_), h(B_), h(L_), A_.shape[0], A_.shape[1]])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
