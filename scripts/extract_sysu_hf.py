#!/usr/bin/env python3
"""Unpack the Hugging Face parquet mirror of SYSU-CD into the A/B/label PNG layout, byte-for-byte
(no decode/re-encode), then compare sha256 against an existing on-disk SYSU-CD copy where readable.

  python scripts/extract_sysu_hf.py --src <dir with data/*.parquet> --out <new dir> [--compare <existing SYSU-CD>]
Refuses to write into a non-empty --out.  Writes <out>/EXTRACT_REPORT.json.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--out", required=True); ap.add_argument("--compare")
a = ap.parse_args()
src, out = Path(a.src), Path(a.out)
if out.exists() and any(out.iterdir()):
    sys.exit(f"refusing: {out} is not empty")
out.mkdir(parents=True, exist_ok=True)

COLS = {"imageA": "A", "imageB": "B", "label": "label"}
counts, rows = {}, {}
cmp = {"compared": 0, "identical": 0, "different": [], "missing_in_existing": 0, "unreadable_split": []}
cmp_root = Path(a.compare) if a.compare else None
for f in sorted((src / "data").glob("*.parquet")):
    split = f.name.split("-")[0]
    for sub in COLS.values():
        (out / split / sub).mkdir(parents=True, exist_ok=True)
    for batch in pq.ParquetFile(f).iter_batches(batch_size=64):
        for r in batch.to_pylist():
            names = {r[c]["path"] for c in COLS}
            if len(names) != 1:
                sys.exit(f"filename mismatch within a sample in {f}: {names}")
            name = names.pop()
            for c, sub in COLS.items():
                b = r[c]["bytes"]
                (out / split / sub / name).write_bytes(b)
                if cmp_root is not None:
                    ex = cmp_root / split / sub / name
                    try:
                        if not ex.exists():
                            cmp["missing_in_existing"] += 1; continue
                        cmp["compared"] += 1
                        if hashlib.sha256(ex.read_bytes()).hexdigest() == hashlib.sha256(b).hexdigest():
                            cmp["identical"] += 1
                        elif len(cmp["different"]) < 20:
                            cmp["different"].append(f"{split}/{sub}/{name}")
                    except PermissionError:
                        if split not in cmp["unreadable_split"]:
                            cmp["unreadable_split"].append(split)
            counts[split] = counts.get(split, 0) + 1
    print(split, counts.get(split), flush=True)
(out / "EXTRACT_REPORT.json").write_text(json.dumps({"samples_per_split": counts, "compare_vs": str(cmp_root) if cmp_root else None, "comparison": cmp}, indent=2))
print(json.dumps({"samples_per_split": counts, "comparison": cmp}, indent=2))
