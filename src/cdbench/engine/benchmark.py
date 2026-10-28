"""Batch benchmark runner (model x dataset x seed) and run reproduction."""
from __future__ import annotations

import json
import sys
import os
import subprocess
import sys
from pathlib import Path

from cdbench.configuration.loader import DatasetBlockedError, cli_protocol, load_yaml, resolve_run_config
from cdbench.data.manifest import ManifestSet
from cdbench.registry import build_adapter, get_spec, load_specs
from cdbench.utils.env import environment_info, git_info
from cdbench.utils.io import read_json, write_json
from cdbench.utils.paths import experiments_root, repo_root

from .pipeline import execute_run, manifest_dir_for
from .run import find_run


def _completed(model: str, dataset: str, protocol: str, seed: int, epochs: int, dataset_protocol: str) -> str | None:
    for s in experiments_root().glob(f"*/{model}/{dataset}/run_*/summary.json"):
        try:
            d = read_json(s)
        except Exception:
            continue
        if (d.get("status") == "completed" and not d.get("smoke") and d["seed"] == seed and d["epochs"] == epochs
                and d["training_protocol"] == protocol and d["dataset_protocol"] == dataset_protocol):
            return str(s.parent)
    return None


def plan_benchmark(spec_cfg: dict) -> tuple[list[dict], list[dict]]:
    """-> (runnable entries, skipped entries with reasons).  Nothing here touches the GPU."""
    specs = load_specs()
    models = spec_cfg["models"] if spec_cfg.get("models") != "all" else sorted(specs)
    protocol = spec_cfg.get("protocol", "standardized")
    seeds = spec_cfg.get("seeds", [42])
    runnable, skipped = [], []
    for m in models:
        for d in spec_cfg["datasets"]:
            for sd in seeds:
                e = {"model": m, "dataset": d, "seed": sd, "protocol": protocol}
                spec = specs.get(m)
                if spec is None:
                    skipped.append({**e, "reason": "unknown model"}); continue
                if spec.status in ("SOURCE_UNVERIFIED", "ENV_BLOCKED", "NOT_IMPLEMENTED"):
                    skipped.append({**e, "reason": f"model status {spec.status}"}); continue
                if spec.status == "TEST_ONLY":
                    skipped.append({**e, "reason": "TEST_ONLY fixture"}); continue
                if spec.status == "UNVERIFIED" and not spec_cfg.get("include_unverified", False):
                    skipped.append({**e, "reason": "UNVERIFIED adapter (set include_unverified: true to run anyway)"}); continue
                if spec.datasets and d not in spec.datasets:
                    skipped.append({**e, "reason": f"dataset not supported by model ({spec.datasets})"}); continue
                try:
                    cfg = resolve_run_config(m, d, protocol=protocol, overrides={"training": {"seed": sd, **spec_cfg.get("overrides", {})}})
                except (FileNotFoundError, DatasetBlockedError) as ex:
                    skipped.append({**e, "reason": str(ex)}); continue
                done = _completed(m, d, cfg["protocol"]["training_protocol"], sd, cfg["training"]["epochs"], cfg["dataset"]["protocol_id"])
                e.update(epochs=cfg["training"]["epochs"], family=spec.family, environment=spec.environment, cfg=cfg)
                (skipped if done else runnable).append({**e, "reason": f"already completed: {done}"} if done else e)
    return runnable, skipped


def _env_python(env_name: str):
    """Interpreter of a sibling conda env when it differs from the current one, else None."""
    prefix = Path(sys.prefix)
    if not env_name or prefix.parent.name != "envs" or prefix.name == env_name:
        return None
    cand = prefix.parent / env_name / "bin" / "python"
    return cand if cand.exists() else None


def run_benchmark(config_path: Path, *, dry_run: bool, device: str) -> None:
    spec_cfg = load_yaml(config_path)
    runnable, skipped = plan_benchmark(spec_cfg)
    print(f"plan: {len(runnable)} run(s) to execute, {len(skipped)} skipped")
    for e in runnable:
        print(f"  RUN   {e['model']:<24}{e['dataset']:<12}seed={e['seed']} epochs={e['epochs']} env={e['environment']}")
    for e in skipped:
        print(f"  SKIP  {e['model']:<24}{e['dataset']:<12}seed={e['seed']}  {e['reason']}")
    status_path = repo_root() / "results" / "reports" / f"benchmark_status_{config_path.stem}.json"
    status = {"config": str(config_path), "runs": {}}
    if dry_run:
        print("dry run: nothing executed.")
        return
    for e in runnable:
        key = f"{e['model']}/{e['dataset']}/{e['seed']}"
        try:
            env_py = _env_python(e["environment"])
            if env_py is not None:    # model needs another conda env: run the same training through the CLI there
                t = e["cfg"]["training"]
                cmd = [str(env_py), "-m", "cdbench.cli", "train", "--model", e["model"], "--dataset", e["dataset"],
                       "--protocol", e["protocol"], "--seed", str(e["seed"]), "--epochs", str(e["epochs"]),
                       "--device", spec_cfg.get("device", device)]
                rc = subprocess.call(cmd, env=dict(os.environ, CDBENCH_NO_DISPATCH="1"))
                if rc:
                    raise RuntimeError(f"train subprocess in env {e['environment']} exited with {rc}")
                status["runs"][key] = {"status": "completed (subprocess)", "env": e["environment"]}
            else:
                s = execute_run(e["cfg"], build_adapter(e["cfg"]), family=e["family"], device=spec_cfg.get("device", device))
                status["runs"][key] = {"status": "completed", "run_id": s["run_id"]}
        except Exception as ex:  # keep going; failures are recorded, never turned into result rows
            status["runs"][key] = {"status": "failed", "error": f"{type(ex).__name__}: {ex}"}
            print(f"  FAILED {key}: {ex}", file=sys.stderr)
        write_json(status_path, status)


def reproduce(run_ref: str, *, execute: bool, device: str) -> None:
    run = find_run(run_ref)
    cfg = run.read_config()
    man = run.read_manifest()
    problems, notes = [], []
    md = manifest_dir_for(cfg)
    if not (md / "split_manifest.json").exists():
        problems.append(f"dataset manifest {md} missing")
    else:
        h = ManifestSet.load(md).manifest_hash()
        if h != man.get("dataset_manifest_hash"):
            problems.append("dataset manifest hash differs from the run's (splits changed since the run)")
    cur_env, old_env = environment_info(), man.get("environment", {})
    for k in ("torch", "cuda_runtime", "python"):
        if cur_env.get(k) != old_env.get(k):
            notes.append(f"{k}: run used {old_env.get(k)}, current {cur_env.get(k)}")
    cur_git, old_git = git_info(repo_root()), man.get("git", {})
    if cur_git.get("commit") != old_git.get("commit"):
        notes.append(f"code commit: run used {old_git.get('commit')}, current {cur_git.get('commit')}")
    if old_git.get("dirty"):
        notes.append("original run was made from a DIRTY working tree: code state not fully recoverable from git")
    det = man.get("determinism", {})
    print(f"run {run.run_id}\n  model={cfg['model']['name']} dataset={cfg['dataset']['name']} protocol={cfg['protocol']['training_protocol']} seed={cfg['training']['seed']}")
    print(f"  deterministic requested: {det.get('deterministic_requested')}  ({det.get('note')})")
    for n in notes:
        print("  note:", n)
    for p in problems:
        print("  PROBLEM:", p)
    t = cfg["training"]
    print(f"  command: cdbench train --model {cfg['model']['name']} --dataset {cfg['dataset']['name']} --protocol {cli_protocol(cfg)}"
          f" --seed {t['seed']} --epochs {t['epochs']} --batch-size {t['batch_size']}  (full resolved config: {run.path / 'config.yaml'})")
    if execute:
        if problems:
            raise RuntimeError("refusing to execute while problems exist")
        spec = get_spec(cfg["model"]["name"])
        execute_run(cfg, build_adapter(cfg), family=spec.family, device=device)
