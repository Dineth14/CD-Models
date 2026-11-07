#!/usr/bin/env python3
"""Phase 7: independently verify an uploaded release against the staged manifest.

  python scripts/artifacts/verify_hf_release.py --repo-id USER/cd-models-checkpoints [--revision SHA] [--download-sample 3]

Lists the remote tree at an immutable revision, checks that every manifest artifact exists with the right size and the LFS SHA256 equal to the local SHA256, and
downloads a sample to re-hash.  Only artifacts passing every check are marked UPLOADED_VERIFIED in results/reports/hf_upload_verification.json.
"""
import argparse, hashlib, json, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cdbench.artifacts import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo-id", required=True); ap.add_argument("--revision"); ap.add_argument("--staging", default=str(C.STAGING_DIR)); ap.add_argument("--download-sample", type=int, default=3)
    a = ap.parse_args()
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    rev = a.revision or api.repo_info(a.repo_id, repo_type="model").sha
    tree = {e.path: e for e in api.list_repo_tree(a.repo_id, repo_type="model", revision=rev, recursive=True, expand=True) if hasattr(e, "size")}
    man = json.loads((Path(a.staging) / "manifest.json").read_text())["artifacts"]
    res = []
    for m in man:
        rel = m["checkpoint_relative_path"]; e = tree.get(rel)
        r = {"artifact_id": m["artifact_id"], "path": rel, "status": "UPLOADED_VERIFIED", "problems": []}
        if e is None:
            r["problems"].append("missing on hub")
        else:
            if e.size != m["size_bytes"]:
                r["problems"].append(f"size {e.size} != {m['size_bytes']}")
            lfs = getattr(e, "lfs", None)
            sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
            if sha != m["checkpoint_sha256"]:
                r["problems"].append(f"hub sha256 {sha} != local {m['checkpoint_sha256']}")
        for extra in ("metadata.json", "inference_config.yaml"):
            if str(Path(rel).with_name(extra)) not in tree:
                r["problems"].append(f"missing {extra}")
        if r["problems"]:
            r["status"] = "FAILED"
        res.append(r)
    sample = sorted([m for m in man], key=lambda m: m["size_bytes"])[:a.download_sample]
    for m in sample:
        with tempfile.TemporaryDirectory() as td:
            p = hf_hub_download(a.repo_id, m["checkpoint_relative_path"], revision=rev, local_dir=td)
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                while b := fh.read(1 << 24):
                    h.update(b)
        ok = h.hexdigest() == m["checkpoint_sha256"]
        for r in res:
            if r["artifact_id"] == m["artifact_id"]:
                r["downloaded_sha256_matches"] = ok
                if not ok:
                    r["status"] = "FAILED"; r["problems"].append("downloaded sha256 differs")
    out = {"repo_id": a.repo_id, "revision": rev, "n_artifacts": len(res), "verified": sum(r["status"] == "UPLOADED_VERIFIED" for r in res), "artifacts": res}
    (ROOT / "results/reports/hf_upload_verification.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("repo_id", "revision", "n_artifacts", "verified")}))
    sys.exit(0 if out["verified"] == len(res) else 1)


if __name__ == "__main__":
    main()
