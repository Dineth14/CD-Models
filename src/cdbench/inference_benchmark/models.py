"""Which models can be benchmarked, in which interpreter, and with which checkpoint."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from cdbench.registry import ModelSpec, load_specs
from cdbench.utils.io import read_json, sha256_file
from cdbench.utils.paths import experiments_root

DEFAULT_DATASET = "levir_plus"      # only used to resolve a model config (256x256 input) and to look up checkpoints


@dataclass
class Candidate:
    name: str
    family: str
    categories: list
    status: str
    environment: str
    python: str | None
    skip_reason: str | None = None
    # per-artifact benchmarking (scripts/benchmark_gpu2_all_models.py): name is then a unique artifact label
    model_name: str | None = None          # registry model the label refers to
    dataset: str | None = None
    checkpoint: str | None = None
    checkpoint_sha256: str | None = None
    artifact: dict | None = None


def env_python(environment: str) -> str | None:
    """Interpreter of the named conda env, derived from the running interpreter (no conda activation needed)."""
    prefix = Path(sys.prefix)
    if prefix.name == environment:
        return sys.executable
    envs = prefix.parent if prefix.parent.name == "envs" else prefix / "envs"
    for cand in (envs / environment / "bin" / "python", Path(os.environ.get("CONDA_PREFIX_1", "/nonexistent")) / "envs" / environment / "bin" / "python"):
        if cand.exists():
            return str(cand)
    return None


def candidate(spec: ModelSpec, allow_test: bool = False) -> Candidate:
    py = env_python(spec.environment)
    why = None
    if spec.status != "READY" and not (allow_test and spec.status == "TEST_ONLY"):
        why = f"registry status {spec.status}" + (f": {spec.notes.strip().splitlines()[0][:160]}" if spec.notes else "")
    elif not spec.adapter:
        why = "no adapter registered"
    elif py is None:
        why = f"conda environment '{spec.environment}' not found"
    return Candidate(spec.name, spec.family, spec.categories, spec.status, spec.environment, py, why)


def discover(names: list[str] | None, all_ready: bool, allow_test: bool = False) -> tuple[list[Candidate], list[Candidate]]:
    """(runnable, skipped).  ``all_ready`` -> every READY non-test model; explicit names may include non-READY ones, which are
    returned as skipped with the registry status as the reason.  Unknown names raise KeyError."""
    specs = load_specs()
    if names:
        unknown = [n for n in names if n not in specs]
        if unknown:
            raise KeyError(f"unknown model(s) {unknown}. Known: {', '.join(sorted(specs))}")
        chosen = [specs[n] for n in names]
    elif all_ready:
        chosen = [s for s in specs.values() if s.status == "READY" and s.family != "test"]
    else:
        raise ValueError("give --model NAME [NAME...] or --all-ready")
    cands = [candidate(s, allow_test) for s in sorted(chosen, key=lambda s: (s.family, s.name))]
    return [c for c in cands if not c.skip_reason], [c for c in cands if c.skip_reason]


def registry_overview() -> list[Candidate]:
    """Every registered non-test model (for the 'models discovered' table)."""
    return [candidate(s) for s in sorted(load_specs().values(), key=lambda s: (s.family, s.name)) if s.family != "test"]


def config_dataset(spec_datasets: list, preferred: str = DEFAULT_DATASET) -> str:
    return preferred if (not spec_datasets or preferred in spec_datasets) else spec_datasets[0]


def find_checkpoint(model: str, dataset: str, root: Path | None = None) -> Path | None:
    """Newest *completed* cdbench run's best.pth for (model, dataset); None when the model has no trained checkpoint."""
    root = Path(root) if root else experiments_root()
    best: tuple[float, Path] | None = None
    for run in root.glob(f"*/{model}/{dataset}/run_*"):
        ck = run / "checkpoints" / "best.pth"
        mf = run / "run_manifest.json"
        if not (ck.exists() and mf.exists()):
            continue
        try:
            if read_json(mf).get("status") != "completed":
                continue
        except Exception:
            continue
        m = ck.stat().st_mtime
        if best is None or m > best[0]:
            best = (m, ck)
    return best[1] if best else None


def checkpoint_sha256(path: Path, cache: dict, cache_path: Path | None = None) -> str:
    """SHA-256 of a checkpoint, cached by (path, size, mtime) so a resumed session does not re-read large files over NFS."""
    st = Path(path).stat()
    key = f"{path}|{st.st_size}|{int(st.st_mtime)}"
    if key not in cache:
        cache[key] = sha256_file(Path(path))
        if cache_path:
            from cdbench.utils.io import write_json
            write_json(cache_path, cache)
    return cache[key]


def load_artifact_candidates(path: str | Path) -> tuple[list[Candidate], list[Candidate]]:
    """(runnable, skipped) from a JSON list written by the orchestration script.  Each entry: label, model_name, dataset, checkpoint,
    checkpoint_sha256, optional skip_reason and artifact metadata.  The interpreter is the one of the model's registry environment."""
    import json
    specs = load_specs()
    run, skip = [], []
    for e in json.loads(Path(path).read_text()):
        spec = specs.get(e["model_name"])
        py = env_python(spec.environment) if spec else None
        why = e.get("skip_reason")
        if why is None and spec is None:
            why = f"unknown registry model {e['model_name']}"
        elif why is None and py is None:
            why = f"conda environment '{spec.environment}' not found"
        elif why is None and not Path(e["checkpoint"]).exists():
            why = f"checkpoint not found: {e['checkpoint']}"
        c = Candidate(e["label"], spec.family if spec else "unknown", spec.categories if spec else [], spec.status if spec else "UNKNOWN",
                      spec.environment if spec else "?", py, why, model_name=e["model_name"], dataset=e.get("dataset"), checkpoint=e["checkpoint"],
                      checkpoint_sha256=e.get("checkpoint_sha256"), artifact=e.get("artifact"))
        (skip if why else run).append(c)
    return run, skip
