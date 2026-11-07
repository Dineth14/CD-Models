"""Shared helpers for the checkpoint-artifact tools: discovery, safe inspection, hashing, provenance.

Nothing here modifies, moves or deletes a source file.  Checkpoint contents are only ever read with
``torch.load(weights_only=True)``; a file that fails the restricted load is reported, never unpickled.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCHEMA_VERSION = "1.0"
WEIGHT_EXTS = (".pth", ".pt", ".ckpt", ".safetensors", ".pth.tar")
MIN_BYTES = 100 * 1024
HSI_ROOT = Path(os.environ.get("CDBENCH_HSI_ROOT", "/marc-projects/hsi"))
PRUNE_DIRS = {"Datasets", "ORBIT-Mamba", "mamba-cd", ".git", "node_modules", "__pycache__"}      # unreadable or non-model storage
DEFAULT_ROOTS = ["cd-models/experiments", "cd-models/pretrained", "CD-Models", "changet3_weights", ".cache"]
DEFAULT_GLOBS = ["VIT3-CD-old-*"]
CACHE_PATH = Path(os.environ.get("CDBENCH_ARTIFACT_CACHE", str(HSI_ROOT / "model_artifacts_cache" / "sha256_cache.json")))
STAGING_DIR = Path(os.environ.get("CDBENCH_ARTIFACT_STAGING", str(HSI_ROOT / "model_artifacts")))
MODEL_KEYS = ("model", "state_dict", "model_state", "model_state_dict", "model_G_state_dict", "G_state_dict", "net", "network", "module", "G", "netG")

# legacy directory tag -> normalised dataset name (only the unambiguous ones; everything else keeps its raw tag)
LEGACY_DATASETS = {"dsifn_cd": "dsifn", "sysu_cd": "sysu", "whu_cd": "whu"}
KNOWN_TAGS = ("levir_cd_test_as_val", "levir_val_as_test", "levir_plus", "levirplus", "levir", "dsifn_cd", "dsifn", "sysu_cd", "sysu",
              "whu_cd", "whu", "wildfire_s2", "wildfires2", "kate_cd", "clcd")


# ----------------------------------------------------------------------------- discovery
def discover(roots: list[Path] | None = None, min_bytes: int = MIN_BYTES) -> list[Path]:
    roots = roots or ([HSI_ROOT / r for r in DEFAULT_ROOTS] + [p for g in DEFAULT_GLOBS for p in sorted(HSI_ROOT.glob(g))])
    out: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for dp, dns, fns in os.walk(root, followlinks=False):
            dns[:] = [d for d in dns if d not in PRUNE_DIRS]
            for fn in fns:
                if fn.endswith(WEIGHT_EXTS):
                    p = Path(dp) / fn
                    try:
                        if p.is_file() and not p.is_symlink() and p.stat().st_size >= min_bytes:
                            out.append(p)
                    except OSError:
                        pass
    return sorted(set(out))


# ----------------------------------------------------------------------------- hashing (resumable cache)
_lock = threading.Lock()


def _load_cache() -> dict:
    try:
        return json.loads(CACHE_PATH.read_text())
    except Exception:
        return {}


def _save_cache(c: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CACHE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(c))
    os.replace(tmp, CACHE_PATH)


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def hash_many(paths: list[Path], workers: int = 4, progress=None) -> dict[str, str | None]:
    """sha256 of each file, cached on (path, size, mtime_ns); resumable (cache saved every few files)."""
    cache = _load_cache()
    res: dict[str, str | None] = {}
    todo = []
    for p in paths:
        st = p.stat()
        k = f"{p}|{st.st_size}|{st.st_mtime_ns}"
        if k in cache:
            res[str(p)] = cache[k]
        else:
            todo.append((p, k))
    done = 0

    def one(item):
        p, k = item
        try:
            return str(p), k, sha256_file(p)
        except OSError:
            return str(p), k, None

    with ThreadPoolExecutor(workers) as ex:
        for p, k, d in ex.map(one, todo):
            res[p] = d
            if d:
                with _lock:
                    cache[k] = d
            done += 1
            if done % 5 == 0:
                _save_cache(cache)
            if progress:
                progress(done, len(todo), p)
    _save_cache(cache)
    return res


# ----------------------------------------------------------------------------- safe checkpoint inspection
def _scalars(d: dict, depth: int = 1) -> dict:
    out = {}
    for k, v in d.items():
        if hasattr(v, "item") and type(v).__module__.startswith("numpy") and getattr(v, "shape", None) == ():
            v = v.item()                                              # numpy scalar -> python scalar
        if isinstance(v, (int, float, str, bool)) or v is None:
            out[k] = v
        elif isinstance(v, dict) and depth > 0 and k not in MODEL_KEYS and k != "config":
            out[k] = _scalars(v, depth - 1)
    return out


def find_state_dict(obj):
    """(key, state_dict) of the tensors holding the weights, or (None, None)."""
    import torch
    if isinstance(obj, dict):
        for k in MODEL_KEYS:
            v = obj.get(k)
            if isinstance(v, dict) and v and all(hasattr(t, "shape") for t in list(v.values())[:3]):
                return k, v
        if obj and all(hasattr(t, "shape") for t in list(obj.values())[:3]):
            return "<root>", obj
    return None, None


def _numpy_data_globals() -> list:
    """Data-only numpy pickle helpers (scalars, dtypes, ndarray reconstruction), under both the numpy 1 and numpy 2 module names so files
    written by either load.  No other global is ever allowlisted."""
    import numpy as np
    try:
        from numpy.core import multiarray as ma
    except Exception:                                                 # numpy 2 without the shim
        from numpy._core import multiarray as ma
    out = []
    for modname in ("numpy.core.multiarray", "numpy._core.multiarray"):
        for n in ("scalar", "_reconstruct"):
            out.append((getattr(ma, n), f"{modname}.{n}"))
    out += [np.ndarray, np.dtype]
    try:
        out += [getattr(np.dtypes, n) for n in dir(np.dtypes) if n.endswith("DType")]
    except Exception:
        pass
    return out


def inspect_checkpoint(path: Path) -> dict:
    """Restricted (weights_only) inspection with mmap so only metadata pages are read.  Never falls back to unrestricted unpickling."""
    import torch
    rec: dict = {"load_status": None}
    obj = None
    for mm in (True, False):
        try:
            with torch.serialization.safe_globals(_numpy_data_globals()):
                obj = torch.load(path, map_location="cpu", weights_only=True, mmap=mm)
            rec["load_status"] = "RESTRICTED_OK"
            break
        except Exception as e:
            err = f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
            m = re.search(r"Unsupported global: GLOBAL ([\w\.]+)", str(e))
            if m:
                rec["blocked_global"] = m.group(1)
                err = f"pickled object of class {m.group(1)} (needs the original code; not unpickled)"
    if obj is None:
        rec["load_status"] = "RESTRICTED_LOAD_FAILED"
        rec["load_error"] = err
        return rec
    rec["container"] = type(obj).__name__
    if isinstance(obj, dict):
        rec["top_keys"] = [str(k) for k in list(obj)[:25]]
        rec["scalars"] = _scalars(obj)
        sk, sd = find_state_dict(obj)
    else:
        sk, sd = None, None
    rec["state_key"] = sk
    if sd:
        shapes = {str(k): tuple(v.shape) for k, v in sd.items() if hasattr(v, "shape")}
        rec["n_tensors"] = len(shapes)
        rec["n_params"] = int(sum(int(__import__("math").prod(s)) for s in shapes.values()))
        rec["keyset_fingerprint"] = hashlib.sha256(json.dumps(sorted((k, list(s)) for k, s in shapes.items())).encode()).hexdigest()[:16]
        rec["first_keys"] = list(shapes)[:3]
        rec["_shapes"] = shapes
        if isinstance(obj, dict) and isinstance(obj.get("config"), dict):
            rec["embedded_config"] = True
            c = obj["config"]
            t = c.get("training", {}) if isinstance(c.get("training"), dict) else {}
            rec["config_subset"] = {"model": (c.get("model") or {}).get("name") if isinstance(c.get("model"), dict) else None,
                                    "mixed_precision": t.get("mixed_precision"), "input_size": t.get("input_size"), "batch_size": t.get("batch_size"),
                                    "epochs": t.get("epochs"), "seed": t.get("seed")}
    return rec


# ----------------------------------------------------------------------------- classification
def classify_role(path: Path) -> str:
    n, p = path.name.lower(), "/".join(path.parts).lower()
    if any(t in p for t in ("pretrained_weight", "/pretrained/", "/pretrain/", "/pretrained_weights/")) or re.match(r"(vssm|resnet|sam2_|seaformer|h-vittt|vittt|pytorch_model)", n):
        return "pretrained_init"
    if n in ("latest.pth", "last_ckpt.pt", "last.pth") or n.startswith("latest_net") or n == "last_model.pth":
        return "latest_resume"
    if re.match(r"(checkpoint_)?epoch[_-]?\d+\.(pt|pth)$", n) or re.match(r"\d+_f1", n) or n.startswith("checkpoint_epoch"):
        return "intermediate_epoch"
    if re.search(r"best", n) and "epoch" in n and "f_score" in n:
        return "best_so_far_snapshot"
    if n.startswith("best") or "best_" in n:
        return "best"
    if re.search(r"_net_[a-z]\.pth$", n):
        return "component_snapshot"
    return "unclassified"


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def infer_legacy_identity(path: Path, registry_names: list[str]) -> dict:
    """Model / dataset tags inferred from the path.  Every value here is an INFERENCE and flagged as such."""
    parts = list(path.parts)
    low = [p.lower() for p in parts]
    out = {"model_id": None, "model_variant": None, "dataset_tag": None, "inferred": True}
    norm_reg = {_norm(n): n for n in registry_names}
    cand = None
    if "results" in low:
        i = low.index("results")
        if i + 1 < len(parts):
            cand = parts[i + 1]
    if cand is None:
        base = parts[parts.index("CD-Models") + 1] if "CD-Models" in parts and parts.index("CD-Models") + 1 < len(parts) else None
        if base is None:
            for p in parts:
                if _norm(p) in norm_reg:
                    base = p
                    break
        cand = base
    if cand and _norm(cand) in norm_reg:
        out["model_id"] = norm_reg[_norm(cand)]
    if out["model_id"] == "changemamba":
        m = re.search(r"mambabcd_(tiny|small|base)", path.as_posix().lower())
        if m:
            out["model_variant"] = m.group(1)
            if f"changemamba_{m.group(1)}" in registry_names:
                out["model_id"] = f"changemamba_{m.group(1)}"
    for p in low:
        for t in KNOWN_TAGS:
            if p == t or p.startswith(t + "-") or p.startswith(t + "_") or p.endswith("_" + t) or t in p.split("-")[0:1]:
                out["dataset_tag"] = out["dataset_tag"] or t
    if out["dataset_tag"] is None:
        for p in low:
            for t in ("dsifn", "sysu", "whu", "levir", "wildfire", "clcd", "kate"):
                if t in p:
                    out["dataset_tag"] = t
                    break
            if out["dataset_tag"]:
                break
    return out


# ----------------------------------------------------------------------------- current-run provenance
def run_dir_of(path: Path) -> Path | None:
    for par in path.parents:
        if par.name.startswith("run_") and (par / "run_manifest.json").exists():
            return par
    return None


def read_json(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def run_provenance(run: Path) -> dict:
    m = read_json(run / "run_manifest.json") or {}
    s = read_json(run / "summary.json") or {}
    bv = read_json(run / "metrics" / "best_validation.json") or {}
    env = m.get("environment", {})
    return {
        "run_id": m.get("run_id") or run.name, "run_status": m.get("status"), "model_id": m.get("model"), "dataset": m.get("dataset"),
        "dataset_protocol": m.get("dataset_protocol"), "training_protocol": (m.get("training_protocol") or {}).get("training_protocol"),
        "training_config": (m.get("training_protocol") or {}).get("training_config"), "seed": m.get("seed"), "epochs_planned": m.get("epochs"),
        "epochs_completed": m.get("epochs_completed"), "best_epoch": m.get("best_epoch") or s.get("best_epoch"), "best_val_f1": bv.get("val_f1"),
        "saved_threshold": bv.get("val_threshold"), "params_total": m.get("params") or s.get("params"), "git_commit": (m.get("git") or {}).get("commit"),
        "git_dirty": (m.get("git") or {}).get("dirty"), "environment_id": env.get("cdbench_env_id") or env.get("conda_env"),
        "python": env.get("python"), "torch": env.get("torch"), "host": env.get("hostname"), "known_leakage": m.get("dataset_known_leakage"),
        "reported_split": m.get("reported_split"), "independent_test": m.get("independent_test"), "smoke": m.get("smoke"),
        "early_stopped": (m.get("status") == "early_stopped") or bool((m.get("early_stopping") or {}).get("stopped")),
        "test_f1": (s.get("test") or {}).get("f1"), "run_dir": str(run),
    }


# ----------------------------------------------------------------------------- strict loading
def materialise_expanded(model) -> int:
    """Give every parameter/buffer that is a zero-stride ``expand()`` view its own memory (values unchanged).

    Some upstream modules build fixed filters with ``tensor.expand(...)``; ``load_state_dict`` cannot copy into such a tensor
    ("more than one element of the written-to tensor refers to a single memory location").  Returns the number of tensors materialised.
    """
    n = 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.dim() > 0 and 0 in t.stride() and t.numel() > 1:
            t.data = t.data.clone()
            n += 1
    return n


def load_state_strict(model, state_dict) -> dict:
    """strict=True load after the documented expanded-view materialisation; returns what was done."""
    n = materialise_expanded(model)
    model.load_state_dict(state_dict, strict=True)
    return {"strict": True, "materialised_expanded_tensors": n}
