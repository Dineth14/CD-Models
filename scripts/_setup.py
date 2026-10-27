#!/usr/bin/env python3
"""Restartable setup driver (stdlib only).  State is kept in environments/.setup_state.json;
a step is re-run only if its inputs changed or it never completed verification."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("CDBENCH_ROOT", Path(__file__).resolve().parents[1]))
CONDA = os.environ.get("CONDA_EXE", "conda")
STATE_P = ROOT / "environments" / ".setup_state.json"
ENV_YAML = ROOT / "environments" / "cdbench.yaml"


def sh(cmd, **kw):
    return subprocess.run(cmd, text=True, capture_output=True, **kw)


def fhash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


class Setup:
    def __init__(self, a):
        self.a = a
        self.state = json.loads(STATE_P.read_text()) if STATE_P.exists() else {}

    def save(self):
        STATE_P.parent.mkdir(exist_ok=True)
        STATE_P.write_text(json.dumps(self.state, indent=2))

    def step(self, name, key, fn, desc):
        """Run fn unless already completed with the same input key."""
        if self.state.get(name, {}).get("key") == key and not self.a.force:
            print(f"[skip ] {name}: already done ({desc})")
            return True
        print(f"[{'plan ' if self.a.dry_run else 'run  '}] {name}: {desc}")
        if self.a.dry_run:
            return True
        t0 = time.time()
        try:
            fn()
        except Exception as e:
            print(f"[FAIL ] {name}: {e}\n        re-run the same command to continue from this step.", file=sys.stderr)
            self.state.pop(name, None); self.save()
            return False
        self.state[name] = {"key": key, "seconds": round(time.time() - t0, 1), "when": time.strftime("%F %T")}
        self.save()
        return True

    # ---- steps
    def probe(self):
        out = ROOT / "environments" / "compatibility" / f"{platform.node()}_probe.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        smi = sh(["nvidia-smi"]).stdout if shutil.which("nvidia-smi") else "nvidia-smi not found (CPU-only host?)"
        q = sh(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version", "--format=csv"]).stdout if shutil.which("nvidia-smi") else ""
        disk = shutil.disk_usage(ROOT)
        txt = (f"# Server probe ({platform.node()}, {time.strftime('%F %T')})\n\n- OS: {platform.platform()}\n- Python (system): {platform.python_version()}\n"
               f"- gcc: {(sh(['gcc','--version']).stdout.splitlines() or ['none'])[0] if shutil.which('gcc') else 'none'}\n"
               f"- nvcc: {(sh(['nvcc','--version']).stdout.splitlines() or ['none'])[-1] if shutil.which('nvcc') else 'not on PATH'}\n"
               f"- free disk at repo: {disk.free / 2**30:.0f} GiB\n- conda: {sh([CONDA, '--version']).stdout.strip()}\n\n## GPUs\n```\n{q}\n```\n\n## nvidia-smi\n```\n{smi}\n```\n"
               "\nThe GPUs are SHARED: check utilisation before launching (cdbench never kills other users' processes).\n")
        out.write_text(txt)
        print(f"        wrote {out}")

    def env_exists(self) -> bool:
        r = sh([CONDA, "env", "list", "--json"])
        return any(Path(p).name == "cdbench" for p in json.loads(r.stdout).get("envs", []))

    def create_env(self):
        if self.env_exists():
            cmd = [CONDA, "env", "update", "-n", "cdbench", "-f", str(ENV_YAML)]   # additive update, no --prune
        else:
            cmd = [CONDA, "env", "create", "-y", "-f", str(ENV_YAML)]
        subprocess.run(cmd, check=True)

    def install_pkg(self):
        subprocess.run([CONDA, "run", "--no-capture-output", "-n", "cdbench", "python", "-m", "pip", "install", "-e", str(ROOT), "--no-deps"], check=True)

    def models(self):
        flags = ["--offline"] if self.a.offline else []
        subprocess.run([sys.executable, str(ROOT / "scripts" / "setup_models.py"), *flags], check=True)

    def datasets(self):
        subprocess.run([CONDA, "run", "--no-capture-output", "-n", "cdbench", "python", "-m", "cdbench", "datasets", "prepare", "--all"], check=False)

    def verify(self):
        subprocess.run([CONDA, "run", "--no-capture-output", "-n", "cdbench", "python", str(ROOT / "scripts" / "validate_install.py")], check=True)

    def run(self):
        a = self.a
        want_core = a.core or a.all or not (a.models or a.datasets or a.verify)
        ok = self.step("probe", "v1", self.probe, "record GPU / driver / compiler / disk facts (environments/compatibility/)")
        if want_core:
            ok &= self.step("conda_env", fhash(ENV_YAML), self.create_env, "create or update conda env 'cdbench' (pinned in environments/cdbench.yaml)")
            ok &= self.step("install_pkg", fhash(ROOT / "pyproject.toml"), self.install_pkg, "pip install -e . (editable, no deps)")
        if a.models or a.all:
            ok &= self.step("models", fhash(ROOT / "third_party" / "sources.lock.yaml"), self.models, "clone pinned upstream sources into third_party/sources/")
        if a.datasets or a.all:
            ok &= self.step("datasets", "v1", self.datasets, "build split manifests for datasets that exist on disk (no downloads)")
        if a.verify or a.all:
            ok &= self.step("verify", str(time.time()), self.verify, "imports, CUDA forward/backward, unit tests")
        return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="setup.sh")
    for f in ("core", "models", "datasets", "verify", "all", "offline", "dry-run", "yes", "force"):
        ap.add_argument(f"--{f}", action="store_true")
    sys.exit(Setup(ap.parse_args()).run())
