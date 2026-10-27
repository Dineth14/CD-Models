"""Capture software / hardware / git provenance for run manifests."""
from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-c", f"safe.directory={cwd}", "-C", str(cwd), *args],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def git_info(root: Path) -> dict:
    status = _git(["status", "--porcelain", "--untracked-files=no"], root)
    return {"commit": _git(["rev-parse", "HEAD"], root), "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], root),
            "dirty": None if status is None else bool(status)}


def environment_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "hostname": platform.node(), "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
            "cdbench_env_id": os.environ.get("CDBENCH_ENV_ID", os.environ.get("CONDA_DEFAULT_ENV")),
            "prefix": sys.prefix}
    try:
        import torch
        info.update(torch=torch.__version__, cuda_runtime=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version(), cuda_available=torch.cuda.is_available(),
                    gpu_count=torch.cuda.device_count(),
                    gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    except ImportError:
        info["torch"] = None
    return info
