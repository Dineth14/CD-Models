"""Repository and legacy-root path resolution."""
from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """Root of this repository (override with CDBENCH_ROOT)."""
    env = os.environ.get("CDBENCH_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[3]


def legacy_root() -> Path | None:
    """Location of the untouched legacy CD-Models checkout (override with CDBENCH_LEGACY_ROOT)."""
    env = os.environ.get("CDBENCH_LEGACY_ROOT")
    if env:
        p = Path(env)
    else:
        p = repo_root().parent / "CD-Models"
    return p if p.exists() else None


def experiments_root() -> Path:
    return Path(os.environ.get("CDBENCH_EXPERIMENTS", repo_root() / "experiments"))


def datasets_root() -> Path:
    return Path(os.environ.get("CDBENCH_DATASETS", repo_root() / "datasets"))
