import numpy as np
import pytest
import torch
from PIL import Image

from cdbench.data.audit import audit_manifest, training_allowed
from cdbench.data.dataset import ChangeDetectionDataset, augment, read_mask, resize_pair


def test_sample_contract(synthetic):
    dcfg, ms, _ = synthetic
    ds = ChangeDetectionDataset(ms, "val", input_size=(32, 32))
    s = ds[0]
    assert set(s) == {"image_t1", "image_t2", "mask", "sample_id", "metadata"}
    assert s["image_t1"].shape == (3, 32, 32) and s["image_t1"].dtype == torch.float32
    assert s["mask"].shape == (1, 32, 32) and set(s["mask"].unique().tolist()) <= {0.0, 1.0}
    assert torch.isfinite(s["image_t1"]).all() and isinstance(s["sample_id"], str)


def test_mask_0_255_converted_explicitly_and_bad_values_rejected(tmp_path):
    a = np.zeros((4, 4), np.uint8); a[1, 1] = 255
    Image.fromarray(a).save(tmp_path / "m.png")
    assert read_mask(tmp_path / "m.png", "0_255").tolist()[1][1] == 1
    b = a.copy(); b[0, 0] = 7
    Image.fromarray(b).save(tmp_path / "bad.png")
    with pytest.raises(ValueError, match="not in declared encoding"):
        read_mask(tmp_path / "bad.png", "0_255")
    c = np.zeros((4, 4), np.float32); c[2, 2] = 1.0
    Image.fromarray(c).save(tmp_path / "f.tif")
    assert read_mask(tmp_path / "f.tif", "0_1").sum() == 1


def test_mask_resize_is_nearest_no_new_values():
    m = (np.random.default_rng(0).random((64, 64)) > 0.5).astype(np.uint8) * 255
    r = resize_pair(m, (32, 32), is_mask=True)
    assert set(np.unique(r)) <= {0, 255}


def test_augmentation_is_synchronised_across_dates_and_mask():
    rng = np.random.default_rng(3)
    base = rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)
    m = (base[..., 0] > 128).astype(np.uint8)
    for seed in range(20):
        t1, t2, mm = augment(base, base.copy(), m, np.random.default_rng(seed))
        assert np.array_equal(t1, t2) and np.array_equal(mm, (t1[..., 0] > 128).astype(np.uint8))


def test_train_augmentation_deterministic_per_epoch_val_never_augmented(synthetic):
    _, ms, _ = synthetic
    tr = ChangeDetectionDataset(ms, "train", input_size=(32, 32), seed=5)
    a, b = tr[3]["image_t1"], tr[3]["image_t1"]
    assert torch.equal(a, b)  # same (seed, epoch, index) -> same augmentation
    va = ChangeDetectionDataset(ms, "val", input_size=(32, 32))
    assert not va.train


def test_splits_disjoint_and_audit_passes(synthetic):
    _, ms, _ = synthetic
    ids = [set(r["sample_id"] for r in ms.rows(s)) for s in ("train", "val", "test")]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    rep = audit_manifest(ms, "0_255")
    assert rep["status"] == "PASS", rep["problems"]
    ok, _ = training_allowed(rep, ms.manifest_hash())
    assert ok


def test_audit_detects_cross_split_duplicate_and_blocks_training(synthetic, tmp_path):
    dcfg, ms, _ = synthetic
    import shutil
    from pathlib import Path
    root = Path(dcfg["root"])
    for d in ("A", "B", "label"):  # copy val sample 0 into test as sample 0 (exact duplicate content across splits)
        shutil.copy(root / "val" / d / "0000.png", root / "test" / d / "0000.png")
    rep = audit_manifest(ms, "0_255")
    assert rep["status"] == "FAIL" and rep["leakage"]
    assert not training_allowed(rep, ms.manifest_hash())[0]
    assert training_allowed(rep, ms.manifest_hash(), allow_known_leakage=True)[0]


def test_audit_detects_misaligned_sizes_and_missing(synthetic):
    dcfg, ms, _ = synthetic
    from pathlib import Path
    root = Path(dcfg["root"])
    Image.fromarray(np.zeros((20, 20), np.uint8)).save(root / "val" / "label" / "0001.png")
    (root / "val" / "B" / "0002.png").unlink()
    rep = audit_manifest(ms, "0_255")
    assert rep["status"] == "FAIL"
    assert any("val" in p for p in rep["problems"])


def test_stale_audit_rejected(synthetic):
    _, ms, _ = synthetic
    rep = audit_manifest(ms, "0_255")
    assert not training_allowed(rep, "deadbeef")[0]
    assert not training_allowed(None, ms.manifest_hash())[0]
