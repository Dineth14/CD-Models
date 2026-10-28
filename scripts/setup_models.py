#!/usr/bin/env python3
"""Clone the EXACT pinned upstream revisions from third_party/sources.lock.yaml.

Idempotent: a source whose HEAD already equals the pin is skipped.  Nothing is ever updated to
'latest'.  --offline seeds clones from the local legacy checkout (no network).  Sources with no
resolvable commit are reported, not guessed.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("CDBENCH_ROOT", Path(__file__).resolve().parents[1]))
LEGACY = Path(os.environ.get("CDBENCH_LEGACY_ROOT", ROOT.parent / "CD-Models"))


def git(*args, cwd=None):
    return subprocess.run(["git", "-c", "safe.directory=*", *args], cwd=cwd, text=True, capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    lock = yaml.safe_load((ROOT / "third_party" / "sources.lock.yaml").read_text())
    dest_root = ROOT / "third_party" / "sources"
    dest_root.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, s in lock["sources"].items():
        if a.only and name not in a.only:
            continue
        if not s.get("used_by") and not a.only:
            continue  # external comparison sources without adapters are not needed for setup
        dest = dest_root / name
        pin = s["commit"]
        if (dest / ".git").exists():
            head = git("rev-parse", "HEAD", cwd=dest).stdout.strip()
            if head.startswith(pin):
                print(f"[ok   ] {name} @ {head[:10]}")
                continue
        legacy = LEGACY / s.get("legacy_clone", "__none__")
        src = str(legacy) if (a.offline and (legacy / ".git").exists()) else s["url"]
        if a.offline and src == s["url"]:
            print(f"[skip ] {name}: offline and no local clone")
            failed.append(name)
            continue
        if dest.exists() and not (dest / ".git").exists():
            print(f"[FAIL ] {name}: {dest} exists but is not a git clone; refusing to overwrite")
            failed.append(name)
            continue
        if not dest.exists():
            r = git("clone", "--no-checkout", src, str(dest))
            if r.returncode:
                print(f"[FAIL ] {name}: clone failed: {r.stderr.strip()[:200]}")
                failed.append(name)
                continue
        r = git("checkout", "--detach", pin, cwd=dest)
        if r.returncode:
            git("fetch", "origin", pin, cwd=dest)
            r = git("checkout", "--detach", pin, cwd=dest)
        if r.returncode:
            print(f"[FAIL ] {name}: cannot check out pinned commit {pin}: {r.stderr.strip()[:200]}")
            failed.append(name)
            continue
        for p in s.get("patches", []):
            pf = ROOT / "third_party" / "patches" / p
            r = git("apply", "--check", str(pf), cwd=dest)
            if r.returncode == 0:
                git("apply", str(pf), cwd=dest)
        print(f"[ok   ] {name} @ {git('rev-parse', '--short', 'HEAD', cwd=dest).stdout.strip()}")
    if failed:
        print("unresolved:", ", ".join(failed), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
