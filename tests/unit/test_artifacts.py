"""Checkpoint-artifact tooling: discovery, safe inspection, classification, hashing, path scrubbing and release-lock guards (CPU, synthetic files)."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from cdbench.artifacts import common as C

ROOT = Path(__file__).resolve().parents[2]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "artifacts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Net(nn.Module):
    def __init__(self):
        super().__init__(); self.l = nn.Linear(2, 2)


def _big(n=30000):
    return torch.zeros(n)


def test_discover_skips_pruned_dirs_small_files_and_symlinks(tmp_path):
    (tmp_path / "a").mkdir(); (tmp_path / "Datasets").mkdir(); (tmp_path / "a" / "x").mkdir()
    torch.save({"w": _big()}, tmp_path / "a" / "x" / "best.pth")
    torch.save({"w": _big()}, tmp_path / "Datasets" / "hidden.pth")
    torch.save({"w": torch.zeros(3)}, tmp_path / "a" / "tiny.pth")
    (tmp_path / "a" / "link.pth").symlink_to(tmp_path / "a" / "x" / "best.pth")
    (tmp_path / "a" / "notes.txt").write_text("x")
    found = C.discover([tmp_path])
    assert [p.name for p in found] == ["best.pth"]


def test_inspect_reads_state_dict_metadata_without_unpickling_code(tmp_path):
    p = tmp_path / "c.pth"
    torch.save({"model": {"a.weight": torch.zeros(4, 3), "a.bias": torch.zeros(4)}, "meta": {"epoch": 7, "val_f1": 0.5}, "config": {"model": {"name": "m"}, "training": {"mixed_precision": "off"}}}, p)
    r = C.inspect_checkpoint(p)
    assert r["load_status"] == "RESTRICTED_OK" and r["state_key"] == "model" and r["n_params"] == 16 and r["n_tensors"] == 2
    assert r["scalars"]["meta"]["epoch"] == 7 and r["config_subset"]["mixed_precision"] == "off"


def test_numpy_scalar_checkpoint_loads_but_pickled_module_is_refused(tmp_path):
    p = tmp_path / "np.pt"
    torch.save({"model_G_state_dict": {"w": torch.zeros(5)}, "best_val_acc": np.float64(0.9), "epoch_id": np.int64(3)}, p)
    r = C.inspect_checkpoint(p)
    assert r["load_status"] == "RESTRICTED_OK" and r["state_key"] == "model_G_state_dict" and r["scalars"]["epoch_id"] == 3

    q = tmp_path / "whole.pt"
    torch.save(_Net(), q)
    r2 = C.inspect_checkpoint(q)
    assert r2["load_status"] == "RESTRICTED_LOAD_FAILED" and "not unpickled" in r2["load_error"]


@pytest.mark.parametrize("path,role", [
    ("/x/experiments/m/d/run_1/checkpoints/best.pth", "best"), ("/x/run_1/checkpoints/latest.pth", "latest_resume"),
    ("/x/AEGFNet/ckpt/last_ckpt.pt", "latest_resume"), ("/x/Siam/tmp/checkpoint_epoch_10.pt", "intermediate_epoch"),
    ("/x/EGRCNN/best_model_epoch9_f_score0.7854.pth", "best_so_far_snapshot"), ("/x/pretrained_weight/vssmsmall_dp03_ckpt_epoch_238.pth", "pretrained_init"),
    ("/x/cache/sam2_hiera_base_plus.pt", "pretrained_init"), ("/x/results/bit_cd/ds/checkpoints/best_model.pth", "best")])
def test_role_classification(path, role):
    assert C.classify_role(Path(path)) == role


def test_legacy_identity_is_flagged_inferred_and_unmatched_names_stay_none():
    names = ["bit_cd", "changemamba", "changemamba_small", "egafnet"]
    r = C.infer_legacy_identity(Path("/h/CD-Models/results/bit_cd/levir_cd_test_as_val/checkpoints/best_model.pth"), names)
    assert r["model_id"] == "bit_cd" and r["dataset_tag"] == "levir_cd_test_as_val" and r["inferred"] is True
    r = C.infer_legacy_identity(Path("/h/CD-Models/results/changemamba/whu_cd/checkpoints/WHU/MambaBCD_Small_17/latest.pth"), names)
    assert r["model_id"] == "changemamba_small"
    assert C.infer_legacy_identity(Path("/h/CD-Models/AEGFNet/checkpoints/AEGFNet_DSIFN/best_ckpt.pt"), names)["model_id"] is None     # AEGFNet is not guessed to be EGAFNet


def test_hash_cache_is_resumable_and_keyed_on_size_and_mtime(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "CACHE_PATH", tmp_path / "cache.json")
    f = tmp_path / "w.pth"; f.write_bytes(b"abc" * 1000)
    h1 = C.hash_many([f])[str(f)]
    assert h1 == C.sha256_file(f) and (tmp_path / "cache.json").exists()
    calls = []
    monkeypatch.setattr(C, "sha256_file", lambda p, *a, **k: calls.append(p) or "x")
    assert C.hash_many([f])[str(f)] == h1 and not calls                  # served from the cache
    f.write_bytes(b"abcd" * 1000)
    assert C.hash_many([f])[str(f)] == "x" and calls                      # changed file is re-hashed


def test_scrub_removes_absolute_paths_and_roots():
    prep = _load_script("prepare_hf_release")
    out = prep.scrub({"model": {"encoder_pretrained": "/marc-projects/hsi/p/w.pth", "name": "m", "root": "/data", "rel": "a/b.pth"}})
    assert out["model"]["encoder_pretrained"] == "${CDBENCH_ARTIFACTS_DIR}/external/w.pth" and "root" not in out["model"] and out["model"]["rel"] == "a/b.pth"
    assert "/marc-projects" not in json.dumps(out)


def test_release_lock_refuses_floating_revisions(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"artifacts": []}))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/artifacts/create_release_lock.py"), "--staging", str(tmp_path), "--github-url", "u",
                        "--github-commit", "main", "--hf-repo", "a/b", "--hf-revision", "main"], capture_output=True, text=True, env={"PYTHONPATH": str(ROOT / "src"), "PATH": ""})
    assert r.returncode != 0 and "40-hex" in (r.stdout + r.stderr)


def test_fetch_refuses_non_final_lock(tmp_path):
    lock = tmp_path / "l.json"; lock.write_text(json.dumps({"status": "DRAFT_PENDING_PUBLICATION", "huggingface": {"revision": None}}))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/artifacts/fetch_artifacts.py"), "--lock", str(lock), "--dest", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode != 0 and "not FINAL" in (r.stdout + r.stderr)
