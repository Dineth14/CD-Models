import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _write_pair(root: Path, split: str, i: int, rng, size=48, encoding="0_255"):
    for d in ("A", "B", "label"):
        (root / split / d).mkdir(parents=True, exist_ok=True)
    base = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
    mask = np.zeros((size, size), np.uint8)
    if i % 4:  # some samples have no change at all
        y, x = rng.integers(4, size - 20, 2)
        mask[y:y + 14, x:x + 14] = 1
    post = base.copy()
    post[mask == 1] = 255 - post[mask == 1]
    Image.fromarray(base).save(root / split / "A" / f"{i:04d}.png")
    Image.fromarray(post).save(root / split / "B" / f"{i:04d}.png")
    Image.fromarray(mask * (255 if encoding == "0_255" else 1)).save(root / split / "label" / f"{i:04d}.png")


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    """Tiny on-disk dataset + audited manifest set; returns (cfg_dataset_dict, manifest, experiments_root)."""
    from cdbench.data.audit import audit_manifest
    from cdbench.data.prepare import prepare_dataset

    rng = np.random.default_rng(0)
    root = tmp_path / "ds"
    counts = {"train": 12, "val": 6, "test": 6}
    for split, n in counts.items():
        (root / "list").mkdir(parents=True, exist_ok=True)
        with open(root / "list" / f"{split}.txt", "w") as fh:
            for i in range(n):
                _write_pair(root, split, i, rng)
                fh.write(f"{i:04d}.png\n")
    monkeypatch.setenv("CDBENCH_DATASETS", str(tmp_path / "datasets"))
    monkeypatch.setenv("CDBENCH_EXPERIMENTS", str(tmp_path / "experiments"))
    dcfg = {"name": "synth", "display_name": "synthetic", "protocol_id": "synth_v1", "root": str(root),
            "input_size": [32, 32], "mask_encoding": "0_255", "known_leakage": False,
            "builder": {"kind": "list_files", "split_dirs": {"train": "train", "val": "val", "test": "test"},
                        "t1_dir": "A", "t2_dir": "B", "mask_dir": "label", "mask_exts": ["png"]}}
    ms = prepare_dataset({"dataset": dcfg}, out_root=tmp_path / "datasets" / "manifests")
    audit_manifest(ms, "0_255", out_path=ms.directory / "audit.json")
    return dcfg, ms, tmp_path / "experiments"


def make_cfg(dcfg, epochs=3, **training):
    t = {"seed": 1, "epochs": epochs, "batch_size": 4, "accumulation_steps": 1, "input_size": [32, 32], "workers": 0,
         "optimizer": {"name": "adamw", "lr": 1e-3, "weight_decay": 0.0}, "scheduler": {"name": "cosine"},
         "mixed_precision": "off", "threshold_source": "validation", "tensorboard": False, "val_bf1": True,
         "early_stopping": {"enabled": False}}
    t.update(training)
    return {"training": t, "model": {"name": "tiny_siamese", "width": 4}, "dataset": dcfg,
            "protocol": {"training_protocol": "standardized", "metric_protocol": "SEM_GLOBAL_CHANGED_CLASS_V1",
                         "bf1_protocol": "BF1_EUCLID_TOL2_GLOBAL_V1"}}
