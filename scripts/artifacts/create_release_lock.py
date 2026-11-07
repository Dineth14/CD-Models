#!/usr/bin/env python3
"""Phase 8: write releases/covid_benchmark_lock.json, pinning immutable GitHub and Hugging Face revisions.

  python scripts/artifacts/create_release_lock.py --github-url URL --github-commit FULLSHA --hf-repo USER/REPO --hf-revision FULLSHA

Refuses floating refs (branch names) and any revision that does not look like a full 40-hex commit.  The GitHub source commit is the code revision the artifacts were built
and verified with; the commit that later *contains* this lock file is a different, newer commit and is recorded after the push (``release_lock_commit``).
With --allow-pending the lock is written as ``.draft.json`` with the unresolved fields set to null (used before publication succeeded).
"""
import argparse, datetime as dt, hashlib, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cdbench.artifacts import common as C  # noqa: E402
HEX40 = re.compile(r"^[0-9a-f]{40}$")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--github-url"); ap.add_argument("--github-commit"); ap.add_argument("--hf-repo"); ap.add_argument("--hf-revision")
    ap.add_argument("--staging", default=str(C.STAGING_DIR)); ap.add_argument("--allow-pending", action="store_true"); ap.add_argument("--only-benchmark-ready", action="store_true")
    a = ap.parse_args()
    for nme, v in (("github-commit", a.github_commit), ("hf-revision", a.hf_revision)):
        if v is None and a.allow_pending:
            continue
        if not v or not HEX40.match(v):
            sys.exit(f"--{nme} must be a full 40-hex commit hash (floating refs such as 'main' are not allowed); got {v!r}")
    mpath = Path(a.staging) / "manifest.json"
    man = json.loads(mpath.read_text())
    arts = [m for m in man["artifacts"] if (m["benchmark_ready"] or not a.only_benchmark_ready)]
    lock = {
        "schema_version": C.SCHEMA_VERSION, "created": dt.datetime.now().isoformat(timespec="seconds"),
        "status": "FINAL" if (a.github_commit and a.hf_revision) else "DRAFT_PENDING_PUBLICATION",
        "github": {"url": a.github_url, "source_commit": a.github_commit, "release_lock_commit": None,
                   "note": "source_commit built/verified the artifacts; release_lock_commit is the later commit that adds this file (record after pushing)"},
        "huggingface": {"repo_id": a.hf_repo, "revision": a.hf_revision, "repo_type": "model"},
        "artifact_manifest": {"path": "manifest.json", "sha256": hashlib.sha256(mpath.read_bytes()).hexdigest()},
        "selection": "benchmark_ready only" if a.only_benchmark_ready else "all staged artifacts (see benchmark_ready flag)",
        "artifacts": [{"artifact_id": m["artifact_id"], "model_id": m["model_id"], "origin": m["origin"], "dataset": m["dataset"], "sha256": m["checkpoint_sha256"],
                       "size_bytes": m.get("size_bytes"), "checkpoint_path": m["checkpoint_relative_path"], "inference_config_path": m["inference_config_relative_path"],
                       "environment_id": m["environment_id"], "benchmark_ready": m["benchmark_ready"], "checkpoint_status": m["checkpoint_status"]} for m in arts],
        "required_environments": sorted({m["environment_id"] for m in arts}),
    }
    out = ROOT / "releases" / ("covid_benchmark_lock.json" if lock["status"] == "FINAL" else "covid_benchmark_lock.draft.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(lock, indent=1))
    print(f"wrote {out} ({len(arts)} artifacts, status {lock['status']})")


if __name__ == "__main__":
    main()
