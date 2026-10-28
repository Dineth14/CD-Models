"""YAML configuration loading, deep merging and run-config resolution.

A resolved run config is the deep merge (later wins) of:
    training protocol  <-  model config (``training:`` overrides)  <-  dataset
    config (``training:`` overrides)  <-  CLI overrides.
Everything resolved is written to the run's ``config.yaml``.
"""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

from cdbench.utils.paths import repo_root

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def expand_env(obj: Any) -> Any:
    if isinstance(obj, str):
        return _ENV.sub(lambda m: os.environ.get(m.group(1), m.group(2) if m.group(2) is not None else m.group(0)), obj)
    if isinstance(obj, dict):
        return {k: expand_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_env(v) for v in obj]
    return obj


def load_yaml(path: Path) -> dict:
    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return expand_env(data)


def parse_overrides(items: list[str] | None) -> dict:
    """['a.b=1', 'x=true'] -> nested dict with YAML-parsed scalars."""
    out: dict = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"override '{item}' must look like key.path=value")
        key, val = item.split("=", 1)
        cur = out
        parts = key.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = yaml.safe_load(val)
    return out


def find_model_config(name: str, root: Path | None = None) -> Path:
    root = root or repo_root()
    hits = sorted((root / "configs" / "models").rglob(f"{name}.yaml"))
    if not hits:
        raise FileNotFoundError(f"no model config named '{name}.yaml' under {root / 'configs' / 'models'}")
    return hits[0]


DATASET_PROTOCOL_SETS = ("orbit_v1",)     # versioned, cross-dataset protocol sets (configs/datasets/<set>/<dataset>.yaml)


class DatasetBlockedError(RuntimeError):
    """The dataset of a protocol set cannot be built/used (e.g. unreadable source); never trained around."""


def load_dataset_config(name: str, root: Path | None = None, protocol_set: str | None = None) -> dict:
    root = root or repo_root()
    if protocol_set:
        if protocol_set not in DATASET_PROTOCOL_SETS:
            raise ValueError(f"unknown dataset protocol set '{protocol_set}' (known: {DATASET_PROTOCOL_SETS})")
        p = root / "configs" / "datasets" / protocol_set / f"{name}.yaml"
        if not p.exists():
            known = sorted(q.stem for q in p.parent.glob("*.yaml"))
            raise FileNotFoundError(f"dataset '{name}' is not part of protocol set '{protocol_set}' (members: {known})")
    else:
        p = root / "configs" / "datasets" / f"{name}.yaml"
        if not p.exists():
            raise FileNotFoundError(f"unknown dataset '{name}': {p} does not exist")
    return load_yaml(p)


def dataset_block_reason(dcfg: dict) -> str | None:
    """Why a dataset config cannot be used right now (None = usable).  ``status: BLOCKED`` is permanent until edited;
    ``blocked_unless_readable: <path>`` blocks only while that path cannot be listed (e.g. permission denied)."""
    why = (dcfg.get("blocked_reason") or "source unavailable").strip()
    if dcfg.get("status") == "BLOCKED":
        return why
    p = dcfg.get("blocked_unless_readable")
    if p:
        try:
            os.listdir(p)
        except OSError as e:
            return f"{why} [{type(e).__name__} listing {p}]"
    return None


def protocol_set_members(protocol_set: str, root: Path | None = None) -> list[str]:
    return sorted(q.stem for q in ((root or repo_root()) / "configs" / "datasets" / protocol_set).glob("*.yaml"))


def cli_protocol(cfg: dict) -> str:
    """Value to pass as ``--protocol`` to reproduce this resolved config."""
    return cfg["protocol"].get("dataset_protocol_set") or cfg["protocol"]["training_protocol"]


def resolve_run_config(model: str, dataset: str, *, protocol: str = "standardized",
                       training: str = "default_200epochs", overrides: dict | None = None,
                       root: Path | None = None) -> dict:
    """Return the fully resolved config dict for one (model, dataset, protocol) run."""
    root = root or repo_root()
    if protocol not in ("standardized", "native", *DATASET_PROTOCOL_SETS):
        raise ValueError(f"protocol must be 'standardized', 'native' or one of {DATASET_PROTOCOL_SETS}")
    # a dataset protocol set (orbit_v1) fixes the dataset side (splits, preprocessing); training uses the standardized recipe
    protocol_set = protocol if protocol in DATASET_PROTOCOL_SETS else None
    if protocol_set:
        protocol = "standardized"
    train_path = root / "configs" / "training" / f"{training}.yaml"
    if protocol == "native":
        native = root / "configs" / "training" / "original_protocols" / f"{model}.yaml"
        if not native.exists():
            raise FileNotFoundError(
                f"no native-protocol config for '{model}' ({native}); native protocol runs are only "
                "available for models whose original training recipe has been transcribed")
        train_path = native
    cfg = {"training": load_yaml(train_path)}
    mcfg = load_yaml(find_model_config(model, root))
    dcfg = load_dataset_config(dataset, root, protocol_set)
    why = dataset_block_reason(dcfg)
    if why:
        raise DatasetBlockedError(f"dataset '{dataset}' is BLOCKED under protocol '{protocol_set or 'default'}': {why}")
    cfg["model"] = {k: v for k, v in mcfg.items() if k != "training"}
    cfg["dataset"] = {k: v for k, v in dcfg.items() if k != "training"}
    cfg["training"] = deep_merge(cfg["training"], mcfg.get("training", {}))
    cfg["training"] = deep_merge(cfg["training"], dcfg.get("training", {}))
    cfg["protocol"] = {"training_protocol": protocol, "training_config": train_path.name,
                       "metric_protocol": "SEM_GLOBAL_CHANGED_CLASS_V1", "bf1_protocol": "BF1_EUCLID_TOL2_GLOBAL_V1"}
    if protocol_set:
        cfg["protocol"]["dataset_protocol_set"] = protocol_set
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg
