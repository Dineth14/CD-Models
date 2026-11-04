#!/usr/bin/env python
"""Copy the files of one dataset protocol from the (slow, NFS) dataset root to local disk.

Reads only the files listed in the manifest CSVs, copies them with many threads (the NFS cost is per-file latency, not
bandwidth), verifies every copy by size, and prints the environment variable that makes ``cdbench`` read from the copy.
The source is never modified.

    python scripts/stage_dataset.py --dataset levir_plus --protocol orbit_v1_levir_plus_637_348_val_only --dest /tmp/cdbench_data
    export CDBENCH_DATA_LEVIR_PLUS=/tmp/cdbench_data/levir_plus
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cdbench.data.manifest import SPLITS, ManifestSet  # noqa: E402


def _copy(args):
    src, dst = args
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, tmp)
    if tmp.stat().st_size != src.stat().st_size:
        raise OSError(f"size mismatch copying {src}")
    tmp.replace(dst)
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--protocol", required=True, help="manifest protocol id (directory under datasets/manifests/<dataset>)")
    ap.add_argument("--dest", required=True, help="local directory; files go to <dest>/<dataset>/<relative path>")
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args()

    ms = ManifestSet.load(REPO / "datasets" / "manifests" / a.dataset / a.protocol)
    src_root, dst_root = Path(ms.meta["root"]), Path(a.dest) / a.dataset
    jobs = []
    for split in SPLITS:
        for r in ms.rows(split):
            for k in ("t1", "t2", "mask"):
                jobs.append((src_root / r[k], dst_root / r[k]))
    jobs = list({j[1]: j for j in jobs}.values())
    print(f"{len(jobs)} files: {src_root} -> {dst_root}", flush=True)
    t0, done, copied = time.time(), 0, 0
    with ThreadPoolExecutor(a.threads) as ex:
        for n in ex.map(_copy, jobs):
            done += 1
            copied += n
            if done % 2000 == 0:
                print(f"  {done}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    bad = [d for s, d in jobs if not d.exists() or d.stat().st_size != s.stat().st_size]
    print(f"copied {copied}, already present {done - copied}, verified {len(jobs) - len(bad)}/{len(jobs)} by size "
          f"in {time.time() - t0:.0f}s")
    if bad:
        print("MISSING/MISMATCHED:", *bad[:5], sep="\n  ")
        return 1
    print(f"\nexport CDBENCH_DATA_{a.dataset.upper()}={dst_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
