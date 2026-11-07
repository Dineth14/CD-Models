#!/usr/bin/env python3
"""Phase 7: upload the staged artifact tree to a Hugging Face MODEL repository (resumable; never overwrites another repository).

  python scripts/artifacts/upload_hf_release.py [--repo-id USER/cd-models-checkpoints] [--private] [--dry-run]

The account is taken from the authenticated identity (``HfApi().whoami()``); the token is read by huggingface_hub from HF_TOKEN or the local login and is never printed.
The default repo name is ``<authenticated user>/cd-models-checkpoints``; the existing ORBIT-Mamba and CD-Models repositories are refused as targets.
The repository is created PRIVATE; ``--public`` is refused while any artifact has an unverified redistribution status.
Uses ``upload_large_folder`` (resumable, retries; re-running continues).  Writes results/reports/hf_upload.json with the resulting revision.
"""
import argparse, json, sys, datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cdbench.artifacts import common as C  # noqa: E402
PROTECTED = {"orbit-mamba", "cd-models", "mambarefine-cd", "mamba-segmentation"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo-id"); ap.add_argument("--staging", default=str(C.STAGING_DIR)); ap.add_argument("--public", action="store_true")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from huggingface_hub import HfApi
    st = Path(a.staging)
    man = json.loads((st / "manifest.json").read_text())
    api = HfApi()
    try:
        who = api.whoami()["name"]
    except Exception as e:
        sys.exit(f"BLOCKED: no valid Hugging Face authentication ({type(e).__name__}). Run `hf auth login` (a token with WRITE access) or export HF_TOKEN, then re-run. Nothing was uploaded.")
    repo = a.repo_id or f"{who}/cd-models-checkpoints"
    if repo.split("/")[-1].lower() in PROTECTED:
        sys.exit(f"refusing: {repo} is an existing repository that must not be modified")
    unverified = [x["artifact_id"] for x in man["artifacts"] if "UNVERIFIED" in str(x.get("redistribution_status"))]
    if a.public and unverified:
        sys.exit(f"refusing --public: {len(unverified)} artifacts have an unverified redistribution status")
    n, size = len(man["artifacts"]), sum(x.get("size_bytes", 0) for x in man["artifacts"])
    print(f"authenticated as {who}; target {repo} ({'public' if a.public else 'private'}); {n} artifacts, {size/1e9:.2f} GB")
    if a.dry_run:
        return
    api.create_repo(repo, repo_type="model", private=not a.public, exist_ok=True)
    api.upload_large_folder(repo_id=repo, repo_type="model", folder_path=str(st), num_workers=a.workers,
                            ignore_patterns=["reports/load_verification*", "*.part", "*.tmp", ".cache/*"])
    info = api.repo_info(repo, repo_type="model")
    out = {"repo_id": repo, "private": info.private, "revision": info.sha, "uploaded_at": dt.datetime.now().isoformat(timespec="seconds"), "n_artifacts": n, "bytes": size}
    (ROOT / "results/reports/hf_upload.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
