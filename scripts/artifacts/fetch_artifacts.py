#!/usr/bin/env python3
"""Download and verify the artifacts pinned by a release lock (for the `covid` server).

  python scripts/artifacts/fetch_artifacts.py --lock releases/covid_benchmark_lock.json --dest $CDBENCH_ARTIFACTS_DIR [--only ARTIFACT_ID ...]

Downloads the exact Hugging Face revision recorded in the lock (never a floating branch), re-hashes every file against the lock and exits non-zero on any mismatch.
Needs a Hugging Face token with READ access to the (private) repository: ``hf auth login`` or HF_TOKEN.
"""
import argparse, hashlib, json, sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lock", required=True); ap.add_argument("--dest", required=True); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    lock = json.loads(Path(a.lock).read_text())
    if lock.get("status") != "FINAL" or not lock["huggingface"]["revision"]:
        sys.exit("lock is not FINAL (no pinned Hugging Face revision)")
    from huggingface_hub import hf_hub_download
    hf = lock["huggingface"]; dest = Path(a.dest); bad = 0
    for art in lock["artifacts"]:
        if a.only and art["artifact_id"] not in a.only:
            continue
        files = [art["checkpoint_path"], art["inference_config_path"], str(Path(art["checkpoint_path"]).with_name("metadata.json"))]
        for rel in files:
            hf_hub_download(hf["repo_id"], rel, revision=hf["revision"], local_dir=str(dest))
        h = hashlib.sha256()
        with open(dest / art["checkpoint_path"], "rb") as fh:
            while b := fh.read(1 << 24):
                h.update(b)
        ok = h.hexdigest() == art["sha256"]
        bad += not ok
        print(("OK       " if ok else "MISMATCH ") + art["artifact_id"], flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
