"""Atomic checkpoints and the run-finalisation retention policy.

Retention rules (new-framework runs only)
-----------------------------------------
* While training: ``best.pth`` and ``latest.pth`` only, each replaced atomically.
* On success, after the final test has produced metrics: ``latest.pth`` of THAT
  run is removed.  Nothing else is ever deleted.
* On failure / interruption / failed test: both files are kept.
* Cleanup refuses to run on a directory without the ``.cdbench_run`` marker, so
  legacy run directories can never be touched.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import torch

from cdbench.utils.io import read_json, write_json

MARKER = ".cdbench_run"
REQUIRED_META = ("epoch", "val_f1", "threshold")


def save_checkpoint(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    os.close(fd)
    try:
        torch.save(payload, tmp)
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load_checkpoint(path: Path, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)


def verify_best_checkpoint(path: Path) -> dict:
    """Load best.pth from disk and verify required metadata.  Returns the meta dict."""
    ck = load_checkpoint(path)
    if "model" not in ck or "meta" not in ck:
        raise ValueError(f"{path}: not a cdbench checkpoint (needs 'model' and 'meta')")
    missing = [k for k in REQUIRED_META if ck["meta"].get(k) is None]
    if missing:
        raise ValueError(f"{path}: checkpoint meta missing {missing}")
    return ck["meta"]


def finalize_run(run_dir: Path) -> dict:
    """Verify a finished run and remove its redundant latest.pth.

    Returns {'finalized': bool, 'removed': [...], 'problems': [...]}.  If any
    verification step fails nothing is removed.
    """
    run_dir = Path(run_dir)
    problems: list[str] = []
    if not (run_dir / MARKER).exists():
        return {"finalized": False, "removed": [], "problems": [f"{run_dir} is not a cdbench run (no {MARKER}); refusing to clean up"]}
    ck_dir = run_dir / "checkpoints"
    best, latest = ck_dir / "best.pth", ck_dir / "latest.pth"
    try:
        verify_best_checkpoint(best)
    except Exception as e:
        problems.append(f"best checkpoint: {e}")
    test_json = run_dir / "metrics" / "final_test.json"
    if not test_json.exists():
        problems.append("metrics/final_test.json missing (final test did not complete)")
    else:
        try:
            if "f1" not in read_json(test_json):
                problems.append("final_test.json has no f1")
        except Exception as e:
            problems.append(f"final_test.json unreadable: {e}")
    for rel in ("config.yaml", "run_manifest.json", "metrics/history.csv", "summary.json"):
        if not (run_dir / rel).exists():
            problems.append(f"{rel} missing")
    if problems:
        return {"finalized": False, "removed": [], "problems": problems}
    removed = []
    if latest.exists():
        # guard: only ever delete the file named latest.pth directly under THIS run's checkpoints dir
        assert latest.parent.resolve() == ck_dir.resolve() and latest.name == "latest.pth"
        latest.unlink()
        removed.append(str(latest))
    return {"finalized": True, "removed": removed, "problems": []}
