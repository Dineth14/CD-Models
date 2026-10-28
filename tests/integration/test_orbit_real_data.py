"""orbit_v1 facts about the REAL datasets (skipped when the manifests / data are not available on this machine).

Prepare + audit first:  cdbench datasets prepare --protocol orbit_v1 --all && cdbench datasets audit --protocol orbit_v1 --all
"""
import json
from collections import Counter, defaultdict

import numpy as np
import pytest
from PIL import Image

from cdbench.configuration.loader import DatasetBlockedError, load_dataset_config, resolve_run_config
from cdbench.data.dataset import ChangeDetectionDataset, read_mask
from cdbench.data.manifest import ManifestSet
from cdbench.engine.pipeline import manifest_dir_for


def _ms(name):
    d = load_dataset_config(name, protocol_set="orbit_v1")
    md = manifest_dir_for({"dataset": d})
    if not (md / "split_manifest.json").exists() or not (md / "audit.json").exists():
        pytest.skip(f"orbit_v1/{name} manifest or audit not prepared on this machine")
    ms = ManifestSet.load(md)
    if not ms.root.exists():
        pytest.skip(f"{ms.root} not mounted")
    return d, ms, json.loads((md / "audit.json").read_text())


def test_dsifn_orbit_counts_and_direct_resize_no_tiling():
    d, ms, au = _ms("dsifn")
    assert ms.meta["counts"] == {"train": 3600, "val": 340, "test": 48} and au["manifest_hash"] == ms.manifest_hash()
    rows = ms.rows("test")
    assert len(rows) == 48 and {(r["native_h"], r["native_w"]) for r in rows} == {("512", "512")}
    ds = ChangeDetectionDataset(ms, "test", input_size=(256, 256), train=False)
    assert len(ds) == 48                                                    # one dataset item (and later one prediction) per pair
    for i, r in enumerate(rows):
        it = ds[i]
        assert it["image_t1"].shape == (3, 256, 256) and it["mask"].shape == (1, 256, 256) and it["metadata"]["native_size"] == [512, 512]
        want = np.asarray(Image.fromarray(read_mask(ms.root / r["mask"], r["mask_encoding"])).resize((256, 256), Image.NEAREST))
        assert np.array_equal(it["mask"][0].numpy().astype(np.uint8), want)
    assert au["status"] in ("PASS", "WARN") and all(c["ok"] for c in au["expected_check"]["checks"].values() if c["ok"] is not None)


def test_levir_orbit_637_348_no_test_16_patches_per_source():
    d, ms, au = _ms("levir_plus")
    assert ms.meta["counts"] == {"train": 10192, "val": 5568, "test": 0}
    assert not ms.has_test and ms.reported_split == "val" and ms.rows("test") == []
    per = {s: defaultdict(list) for s in ("train", "val")}
    for s in per:
        for r in ms.rows(s):
            per[s][r["source_id"]].append((int(r["origin_y"]), int(r["origin_x"])))
    assert len(per["train"]) == 637 and len(per["val"]) == 348
    assert not set(per["train"]) & set(per["val"])                           # no source-pair overlap
    for s in per:
        assert all(len(v) == 16 for v in per[s].values())
        assert all(sorted(v) == [(y, x) for y in (0, 256, 512, 768) for x in (0, 256, 512, 768)] for v in per[s].values())   # nonoverlapping 256-grid
    assert au["status"] in ("PASS", "WARN") and not au["leakage"]
    with pytest.raises(ValueError, match="no independent test partition"):
        ChangeDetectionDataset(ms, "test")


def test_sysu_orbit_counts():
    d, ms, au = _ms("sysu")
    assert ms.meta["counts"] == {"train": 12000, "val": 4000, "test": 4000} and ms.has_test
    assert all(Counter((r["native_h"], r["native_w"]) for r in ms.rows(s)) == {("256", "256"): len(ms.rows(s))} for s in ("train", "val", "test"))
    assert au["status"] in ("PASS", "WARN") and not au["leakage"]


def test_whu_orbit_is_blocked_while_the_original_folder_is_unreadable():
    d = load_dataset_config("whu", protocol_set="orbit_v1")
    import os
    try:
        os.listdir(d["blocked_unless_readable"])
        pytest.skip("WHU-CD is readable here; blocked behaviour not applicable")
    except OSError:
        pass
    with pytest.raises(DatasetBlockedError):
        resolve_run_config("fc_siam_diff", "whu", protocol="orbit_v1")


def test_every_registered_model_gets_the_same_dataset_protocol():
    from cdbench.registry import load_specs
    seen = {}
    for name, sp in load_specs().items():
        if sp.status in ("SOURCE_UNVERIFIED", "ENV_BLOCKED", "NOT_IMPLEMENTED", "TEST_ONLY"):
            continue
        for ds in ("dsifn", "levir_plus", "sysu"):
            try:
                cfg = resolve_run_config(name, ds, protocol="orbit_v1")
            except FileNotFoundError:
                continue                                                      # model config lacks something unrelated to datasets
            seen.setdefault(ds, set()).add((cfg["dataset"]["protocol_id"], tuple(cfg["dataset"]["input_size"]), cfg["training"]["epochs"] if "epochs" in cfg["training"] else None))
    assert seen and all(len(v) == 1 for v in seen.values()), seen
