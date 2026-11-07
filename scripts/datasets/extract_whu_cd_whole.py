#!/usr/bin/env python
"""Safely extract ONLY the whole-image GeoTIFFs and change labels of the official WHU-CD archive.

Skips .ovr/.aux/.xml sidecars, rejects absolute paths, '..' components and symlink entries, never overwrites.
"""
import argparse, sys, zipfile
from pathlib import Path, PurePosixPath

KEEP = ("/whole_image/", "/change_label/")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    dest = Path(a.dest).resolve(); dest.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(a.zip) as z:
        for i in z.infolist():
            name = i.filename
            p = PurePosixPath(name)
            if i.is_dir() or not name.endswith(".tif") or not any(k in name for k in KEEP):
                continue
            if p.is_absolute() or ".." in p.parts or (i.external_attr >> 16) & 0o170000 == 0o120000:
                raise SystemExit(f"unsafe archive entry refused: {name}")
            rel = Path(*p.parts[-4:]) if "whole_image" in name else Path(*p.parts[-3:])
            out = (dest / rel).resolve()
            if dest not in out.parents:
                raise SystemExit(f"entry escapes destination: {name}")
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.exists() and out.stat().st_size == i.file_size:
                print("exists", rel); continue
            tmp = out.with_suffix(".tif.part")
            with z.open(i) as src, open(tmp, "wb") as dst:
                while chunk := src.read(1 << 22):
                    dst.write(chunk)
            tmp.rename(out); n += 1; print("extracted", rel, i.file_size, flush=True)
    print("done", n, "files ->", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
