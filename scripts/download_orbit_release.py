#!/usr/bin/env python
"""Download the released ORBIT-Mamba checkpoints from Hugging Face at a pinned revision and verify them against the Hub's LFS SHA-256.

    python scripts/download_orbit_release.py [--dest DIR] [--datasets dsifn-cd levir-cd-plus sysu-cd whu-cd]

Public, ungated repository ``dineth18/ORBIT-Mamba``.  Weights are NOT stored in git: the default destination is outside the repository
(``$CDBENCH_ORBIT_DIR`` or ``/var/tmp/hsi/orbit_mamba``).  Writes ``download_manifest.json`` (repo, revision, sha256 per file) next to the weights.
The checkpoints need the original ORBIT-Mamba model code to be run (see docs/ORBIT_BOUNDARY_TOLERANCE_ANALYSIS.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO_ID = "dineth18/ORBIT-Mamba"
REVISION = "36c37e5d6ddb7d2d674a4307a5d28ad6343faa0f"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    from huggingface_hub import HfApi, hf_hub_download
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", default=os.environ.get("CDBENCH_ORBIT_DIR", "/var/tmp/hsi/orbit_mamba"))
    ap.add_argument("--datasets", nargs="+", default=["dsifn-cd", "levir-cd-plus", "sysu-cd", "whu-cd"])
    a = ap.parse_args(argv)
    info = HfApi().model_info(REPO_ID, revision=REVISION, files_metadata=True)
    lfs = {s.rfilename: s.lfs.sha256 for s in info.siblings if getattr(s, "lfs", None)}
    out, ok = {}, True
    for d in a.datasets:
        f = f"models/{d}/model.pth"
        if f not in lfs:
            print(f"{f}: not in the release", file=sys.stderr); ok = False; continue
        p = hf_hub_download(REPO_ID, f, revision=REVISION, local_dir=a.dest)
        h = sha256(Path(p))
        out[d] = {"file": f, "path": p, "sha256": h, "hub_lfs_sha256": lfs[f], "match": h == lfs[f]}
        ok &= h == lfs[f]
        print(d, "OK" if h == lfs[f] else "SHA256 MISMATCH", h[:16])
    Path(a.dest, "download_manifest.json").write_text(json.dumps({"repo": REPO_ID, "revision": REVISION, "files": out}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
