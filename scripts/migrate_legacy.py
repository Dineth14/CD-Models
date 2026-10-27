#!/usr/bin/env python3
"""Inventory, back up and index the legacy CD-Models checkout WITHOUT modifying it.

    python scripts/migrate_legacy.py --dry-run     # scan + plan, writes reports only
    python scripts/migrate_legacy.py --execute     # additionally creates aliases / archive / index

Guarantees
----------
* The legacy tree is opened read-only.  Nothing in it is moved, rewritten or deleted.
* Symlinks are recorded, never followed.
* Large artifacts (checkpoints, predictions, logs) are *aliased* (one directory symlink under
  results/historical/) and hashed in place; they are not copied.
* Small working-tree files (code, configs, docs) are copied into legacy_archive/snapshot/ and
  SHA-256 verified; the git history is saved as a verifiable ``git bundle``.
* Existing destination files are never overwritten (exclusive create; a collision aborts that file).
* Every file gets a row in migration_manifest.csv.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_LEGACY = REPO.parent / "CD-Models"

CKPT_EXT = {".pth", ".pt", ".ckpt", ".safetensors", ".bin", ".pkl"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
CODE_EXT = {".py", ".sh", ".yaml", ".yml", ".toml", ".cfg", ".txt", ".ini", ".ipynb"}
SNAPSHOT_MAX = 2 * 1024 * 1024  # copy (rather than alias) source/config/doc files up to 2 MiB
UPSTREAM_CLONES = {"AEGFNet", "AERNet", "BiFA", "BIT_CD", "BSCNet", "CDMamba", "Change3D", "ChangeFormer", "DMSHNet",
                   "EGRCNN", "IFNet", "RSM-CD", "SChanger", "Siam-NestedUNet", "STANet", "model_repos", "third_party"}
HARDCODED = re.compile(rb"/(?:new-home|storage/scratch2?|home)/buddhiw[^\s\"')]*")


def classify(rel: str, ext: str) -> str:
    low = rel.lower()
    if ext in CKPT_EXT:
        return "checkpoint"
    if "events.out.tfevents" in low:
        return "tensorboard"
    if ext in IMG_EXT:
        return "image"
    if ext == ".log" or "/logs/" in low or low.endswith(".out"):
        return "log"
    if ext in (".json", ".csv", ".jsonl", ".tsv") and ("results/" in low or "metrics" in low or "report" in low or "inventory" in low):
        return "result_metric"
    if ext in (".xlsx", ".xls"):
        return "result_excel"
    if ext in (".md", ".rst"):
        return "doc"
    if ext in CODE_EXT or ext in (".json", ".csv"):
        return "source_or_config"
    return "other"


def run_id_for(rel: str) -> str:
    parts = Path(rel).parts
    if parts[0] == "results" and len(parts) >= 3 and (Path(rel).parents[0] != Path("results")):
        return f"results/{parts[1]}/{parts[2]}" if len(parts) > 3 else f"results/{parts[1]}"
    if parts[0] in UPSTREAM_CLONES and len(parts) > 2 and parts[1] in ("experiments", "runs", "preds", "vis", "seed20"):
        return "/".join(parts[:3])
    return parts[0] if len(parts) > 1 else "(toplevel)"


def sha256(path: Path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def scan(root: Path):
    """Walk without following symlinks.  Yields dicts; does not descend into .git directories."""
    stack = [root]
    git_repos, skipped_perm = [], []
    while stack:
        d = stack.pop()
        try:
            it = list(os.scandir(d))
        except PermissionError:
            skipped_perm.append(str(d))
            continue
        for e in it:
            p = Path(e.path)
            rel = str(p.relative_to(root))
            if e.is_symlink():
                try:
                    tgt = os.readlink(e.path)
                except OSError:
                    tgt = "?"
                yield {"rel": rel, "kind": "symlink", "size": 0, "mtime": 0, "target": tgt}
            elif e.is_dir(follow_symlinks=False):
                if e.name == ".git":
                    git_repos.append(str(p.parent))
                    continue
                if e.name == "__pycache__":
                    continue
                stack.append(p)
            elif e.is_file(follow_symlinks=False):
                try:
                    st = e.stat(follow_symlinks=False)
                except OSError:
                    continue
                yield {"rel": rel, "kind": "file", "size": st.st_size, "mtime": st.st_mtime}
    scan.git_repos, scan.skipped_perm = git_repos, skipped_perm


def hash_wanted(rec: dict, hash_all: bool) -> bool:
    if rec["kind"] != "file":
        return False
    if hash_all:
        return True
    return rec["type"] in ("checkpoint", "result_metric", "result_excel", "log", "doc", "source_or_config") or rec["size"] <= 0


def load_cache(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--execute", action="store_true")
    ap.add_argument("--legacy-root", type=Path, default=DEFAULT_LEGACY)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--hash-all", action="store_true", help="also hash prediction images (slow on NFS)")
    ap.add_argument("--skip-hash", action="store_true", help="plan only; leave sha256 empty")
    a = ap.parse_args()
    root = a.legacy_root.resolve()
    if not root.is_dir():
        sys.exit(f"legacy root {root} not found")
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    (REPO / "audit" / "logs").mkdir(parents=True, exist_ok=True)
    (REPO / "audit" / "reports").mkdir(parents=True, exist_ok=True)
    cache_p = REPO / "audit" / "logs" / "legacy_hash_cache.json"
    cache = load_cache(cache_p)

    print(f"[1/5] scanning {root} (read-only, symlinks not followed)", flush=True)
    recs = []
    for r in scan(root):
        if r["kind"] == "file":
            r["type"] = classify(r["rel"], Path(r["rel"]).suffix.lower())
        else:
            r["type"] = "symlink"
        r["run_id"] = run_id_for(r["rel"])
        recs.append(r)
        if len(recs) % 50000 == 0:
            print(f"      {len(recs)} entries", flush=True)
    print(f"      {len(recs)} entries; git repos: {len(scan.git_repos)}; unreadable dirs: {len(scan.skipped_perm)}", flush=True)

    print("[2/5] hashing important artifacts", flush=True)
    todo = [r for r in recs if hash_wanted(r, a.hash_all) and not a.skip_hash]

    def do_hash(r):
        p = root / r["rel"]
        key = f"{r['rel']}|{r['size']}|{int(r['mtime'])}"
        if key in cache:
            r["sha256"] = cache[key]
            return
        try:
            r["sha256"] = sha256(p)
            cache[key] = r["sha256"]
        except OSError as e:
            r["sha256"] = ""
            r["hash_error"] = str(e)

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for i, _ in enumerate(ex.map(do_hash, todo), 1):
            if i % 2000 == 0:
                print(f"      hashed {i}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
                cache_p.write_text(json.dumps(cache))
    cache_p.write_text(json.dumps(cache))

    print("[3/5] analysing duplicates, symlinks, external dependencies", flush=True)
    by_hash = defaultdict(list)
    for r in recs:
        if r.get("sha256"):
            by_hash[(r["size"], r["sha256"])].append(r["rel"])
    dups = {f"{k[1][:16]}:{k[0]}": v for k, v in by_hash.items() if len(v) > 1 and k[0] > 0}
    def _ext(r):
        t = r["target"]
        t = t if os.path.isabs(t) else os.path.join(os.path.dirname(str(root / r["rel"])), t)
        return not os.path.normpath(t).startswith(str(root) + os.sep)
    ext_links = [r for r in recs if r["kind"] == "symlink" and _ext(r)]
    hard = defaultdict(int)
    for r in recs:
        if r["kind"] == "file" and r["type"] == "source_or_config" and r["size"] < 1_000_000 and not r["rel"].split("/")[0] in UPSTREAM_CLONES:
            try:
                n = len(HARDCODED.findall((root / r["rel"]).read_bytes()))
            except OSError:
                n = 0
            if n:
                hard[r["rel"]] = n
    by_type = defaultdict(lambda: [0, 0])
    for r in recs:
        by_type[r["type"]][0] += 1
        by_type[r["type"]][1] += r["size"]
    clone_info = []
    for gp in scan.git_repos:
        gp = Path(gp)
        def g(*args):
            try:
                return subprocess.run(["git", "-c", f"safe.directory={gp}", "-C", str(gp), *args], capture_output=True, text=True, timeout=120).stdout.strip()
            except Exception:
                return ""
        clone_info.append({"path": str(gp.relative_to(root)) if gp != root else ".", "remote": g("remote", "get-url", "origin"),
                           "commit": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
                           "dirty_files": len([l for l in g("status", "--porcelain", "--untracked-files=no").splitlines() if l])})
    summary = {"legacy_root": str(root), "scanned_at": ts, "entries": len(recs),
               "total_bytes": sum(r["size"] for r in recs), "by_type": {k: {"count": v[0], "bytes": v[1]} for k, v in sorted(by_type.items())},
               "git_repos": clone_info, "unreadable_dirs": scan.skipped_perm,
               "symlinks": sum(r["kind"] == "symlink" for r in recs), "external_symlinks": [(r["rel"], r["target"]) for r in ext_links][:200],
               "duplicate_groups": len(dups), "duplicate_files": sum(len(v) for v in dups.values()),
               "duplicate_bytes_redundant": sum(int(k.split(":")[1]) * (len(v) - 1) for k, v in dups.items()),
               "files_with_hardcoded_buddhiw_paths": dict(sorted(hard.items(), key=lambda kv: -kv[1])[:100]),
               "hash_errors": [r["rel"] for r in recs if r.get("hash_error")][:100]}
    (REPO / "audit" / "reports" / f"legacy_scan_{ts}.json").write_text(json.dumps(summary, indent=2))
    (REPO / "audit" / "reports" / f"legacy_duplicates_{ts}.json").write_text(json.dumps(dups, indent=1))

    print("[4/5] writing migration_manifest.csv" + (" and executing" if a.execute else " (dry-run plan)"), flush=True)
    hist = REPO / "results" / "historical"
    snap = REPO / "legacy_archive" / "snapshot"
    actions = {"alias_dirs": [], "copied": 0, "collisions": [], "verify_fail": []}
    alias_done: dict[str, str] = {}

    def alias_target(rel: str):
        """Directory-level alias for bulk artifacts: results/<model>/<dataset> and other top-level result dirs."""
        parts = Path(rel).parts
        if parts[0] == "results" and len(parts) >= 4:
            return Path("results") / parts[1] / parts[2], hist / parts[1] / parts[2]
        if parts[0] == "results" and len(parts) == 3:
            return Path("results") / parts[1], hist / "_results_misc" / parts[1]
        if parts[0] in UPSTREAM_CLONES and len(parts) > 2 and parts[1] in ("experiments", "runs", "preds", "vis", "seed20"):
            return Path(*parts[:3]), hist / "_external" / parts[0] / parts[1] / parts[2]
        return None

    manifest_rows = []
    for r in recs:
        rel = r["rel"]
        method, new_path, status, notes = "indexed_in_place", str(root / rel), "planned", ""
        al = alias_target(rel) if r["kind"] == "file" else None
        small_src = (r["kind"] == "file" and r["type"] in ("source_or_config", "doc") and r["size"] <= SNAPSHOT_MAX
                     and not rel.startswith(("results/", ".claude/")) and rel.split("/")[0] not in UPSTREAM_CLONES)
        if r["kind"] == "symlink":
            method, notes = "symlink_recorded", f"target={r['target']}"
        elif small_src:
            method, new_path = "copy_to_snapshot", str(snap / rel)
        elif al is not None:
            src_dir, alias_dir = al
            method, new_path = "directory_alias", str(alias_dir / Path(rel).relative_to(src_dir))
            alias_done.setdefault(str(alias_dir), str(root / src_dir))
        manifest_rows.append({"original_path": str(root / rel), "new_path": new_path, "file_type": r["type"], "size_bytes": r["size"],
                              "sha256": r.get("sha256", ""), "migration_method": method, "verification_status": status,
                              "original_run_id": r["run_id"], "notes": notes or r.get("hash_error", "")})

    if a.execute:
        # (a) directory aliases: symlink results/historical/... -> original directory (never overwrite)
        for alias, target in sorted(alias_done.items()):
            ap_ = Path(alias)
            ap_.parent.mkdir(parents=True, exist_ok=True)
            if ap_.is_symlink() or ap_.exists():
                if os.path.realpath(ap_) == os.path.realpath(target):
                    continue
                actions["collisions"].append(alias)
                continue
            os.symlink(target, ap_)
            actions["alias_dirs"].append(alias)
        # (b) snapshot copy of small working-tree sources (exclusive create + hash verify)
        for row in manifest_rows:
            if row["migration_method"] != "copy_to_snapshot":
                continue
            src, dst = Path(row["original_path"]), Path(row["new_path"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                with open(src, "rb") as fi, open(dst, "xb") as fo:
                    shutil.copyfileobj(fi, fo)
                actions["copied"] += 1
            except FileExistsError:
                if sha256(dst) != row["sha256"]:
                    actions["collisions"].append(str(dst))
                    row["verification_status"] = "COLLISION_NOT_OVERWRITTEN"
                    continue
            ok = sha256(dst) == row["sha256"]
            row["verification_status"] = "verified_sha256" if ok else "VERIFY_FAILED"
            if not ok:
                actions["verify_fail"].append(str(dst))
        # (c) git history bundle (committed state) + per-clone dirty diffs
        arch = REPO / "legacy_archive"
        arch.mkdir(exist_ok=True)
        bundle = arch / f"CD-Models_{ts}.bundle"
        if (root / ".git").exists():
            subprocess.run(["git", "-c", f"safe.directory={root}", "-C", str(root), "bundle", "create", str(bundle), "--all"], check=False, capture_output=True)
            if bundle.exists():
                v = subprocess.run(["git", "bundle", "verify", str(bundle)], capture_output=True, text=True)
                actions["git_bundle"] = {"path": str(bundle), "sha256": sha256(bundle), "verify_ok": v.returncode == 0}
        pdir = arch / "upstream_local_changes"
        pdir.mkdir(exist_ok=True)
        for ci in clone_info:
            if ci["dirty_files"]:
                gp = root / ci["path"]
                out = pdir / (ci["path"].replace("/", "__") + f"_{ts}.diff")
                d = subprocess.run(["git", "-c", f"safe.directory={gp}", "-C", str(gp), "diff"], capture_output=True)
                if not out.exists():
                    out.write_bytes(d.stdout)
        # (d) verify aliases / in-place entries
        for row in manifest_rows:
            if row["migration_method"] == "directory_alias":
                np_, op_ = Path(row["new_path"]), Path(row["original_path"])
                ok = np_.exists() and np_.stat().st_size == op_.stat().st_size
                row["verification_status"] = "verified_alias_size" if ok else "ALIAS_MISMATCH"
                if not ok:
                    actions["verify_fail"].append(row["new_path"])
            elif row["migration_method"] in ("indexed_in_place", "symlink_recorded"):
                row["verification_status"] = "verified_in_place" if os.path.lexists(row["original_path"]) else "MISSING"
    mf = REPO / "migration_manifest.csv"
    cols = ["original_path", "new_path", "file_type", "size_bytes", "sha256", "migration_method", "verification_status", "original_run_id", "notes"]
    with open(mf, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(manifest_rows)

    print("[5/5] summary", flush=True)
    summary["actions"] = actions
    summary["manifest_rows"] = len(manifest_rows)
    summary["verification_counts"] = {k: sum(1 for r in manifest_rows if r["verification_status"] == k) for k in sorted({r["verification_status"] for r in manifest_rows})}
    (REPO / "audit" / "reports" / f"legacy_scan_{ts}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("entries", "total_bytes", "by_type", "duplicate_groups", "duplicate_files", "symlinks", "manifest_rows", "verification_counts", "actions")}, indent=1))
    if a.execute and (actions["verify_fail"] or actions["collisions"]):
        sys.exit("completed WITH problems: see report")


if __name__ == "__main__":
    main()
