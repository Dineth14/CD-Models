#!/usr/bin/env python3
"""Run scripts/smoke_model.py for every registered model that has an adapter, one subprocess each."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from cdbench.registry import load_specs
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--only", nargs="*"); ap.add_argument("--timeout", type=int, default=900)
a = ap.parse_args()
out = ROOT / "audit" / "reports" / "smoke"; out.mkdir(parents=True, exist_ok=True)
for name, s in sorted(load_specs().items()):
    if not s.adapter or s.status == "TEST_ONLY" or (a.only and name not in a.only):
        continue
    t = time.time()
    py = sys.executable
    if s.environment and s.environment != "cdbench":
        cand = Path(sys.executable).resolve().parents[2] / s.environment / "bin" / "python"   # <conda>/envs/<env>/bin/python
        if not cand.exists():
            print(f"{name}: ENV_MISSING ({s.environment} not built)", flush=True); continue
        py = str(cand)
    try:
        r = subprocess.run([py, str(ROOT / "scripts" / "smoke_model.py"), "--model", name, "--device", a.device, "--out", str(out / f"{name}.json")],
                           capture_output=True, text=True, timeout=a.timeout, env=dict(os.environ, CDBENCH_NO_DISPATCH="1"))
        print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else f"{name}: no output; stderr tail: {r.stderr[-300:]}", f"({time.time()-t:.0f}s)", flush=True)
    except subprocess.TimeoutExpired:
        print(f"{name}: TIMEOUT after {a.timeout}s", flush=True)
