#!/usr/bin/env python3
"""Verify the installation for real: imports, CUDA fwd/bwd, unit tests.  Exit 1 on any failure."""
import importlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
fails = []
for m in ("numpy", "scipy", "PIL", "yaml", "pandas", "cv2", "torch", "torchvision", "timm", "einops", "cdbench"):
    try:
        mod = importlib.import_module(m)
        print(f"[ok ] import {m} {getattr(mod, '__version__', '')}")
    except Exception as e:
        print(f"[BAD] import {m}: {e}")
        fails.append(m)
try:
    import torch
    print(f"[{'ok ' if torch.cuda.is_available() else 'WARN'}] torch.cuda.is_available() = {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        x = torch.randn(64, 64, device="cuda", requires_grad=True)
        (x @ x).sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        print("[ok ] GPU forward + backward")
except Exception as e:
    print(f"[BAD] CUDA check: {e}")
    fails.append("cuda")
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/unit", "-x"], cwd=ROOT)
if r.returncode:
    fails.append("unit-tests")
sys.exit(1 if fails else 0)
