"""orbit_v1 protocol machinery on tiny synthetic data (CPU): protocol-set resolution, blocked datasets, protocols without an
independent test partition (validation-only reporting), protocol-specification checks in the audit, and the direct-resize
(no tiling) evaluation path.  Facts about the real datasets are asserted in tests/integration/test_orbit_real_data.py."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from cdbench.adapters.reference import TinySiameseAdapter
from cdbench.configuration.loader import DatasetBlockedError, protocol_set_members, resolve_run_config
from cdbench.data.audit import audit_manifest, check_expected
from cdbench.data.dataset import ChangeDetectionDataset
from cdbench.data.manifest import ManifestSet, write_manifest_set
from cdbench.data.prepare import prepare_dataset
from cdbench.engine.pipeline import execute_run
from tests.conftest import make_cfg

PATCH, SOURCE = 8, 32       # 16 nonoverlapping patches per source image


def _write(root: Path, split: str, name: str, rng, size=PATCH):
    for d in ("A", "B", "label"):
        (root / split / d).mkdir(parents=True, exist_ok=True)
    a = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
    m = np.zeros((size, size), np.uint8)
    m[2:5, 2:5] = 255
    Image.fromarray(a).save(root / split / "A" / name)
    Image.fromarray(255 - a).save(root / split / "B" / name)
    Image.fromarray(m).save(root / split / "label" / name)


def _levir_like(tmp_path, monkeypatch, *, train_sources=3, val_sources=2, drop_patch=False):
    rng = np.random.default_rng(0)
    root = tmp_path / "lv"
    (root / "list").mkdir(parents=True)
    for split, prefix, n in (("train", "tr", train_sources), ("val", "va", val_sources)):
        names = []
        for s in range(n):
            for y in range(0, SOURCE, PATCH):
                for x in range(0, SOURCE, PATCH):
                    names.append(f"{prefix}_{s}_y{y:04d}_x{x:04d}.png")
        if drop_patch and split == "train":
            names = names[1:]
        for nm in names:
            _write(root, split, nm, rng)
        (root / "list" / f"{split}.txt").write_text("\n".join(names) + "\n")
    monkeypatch.setenv("CDBENCH_DATASETS", str(tmp_path / "datasets"))
    monkeypatch.setenv("CDBENCH_EXPERIMENTS", str(tmp_path / "experiments"))
    d = {"name": "lv", "protocol_id": "lv_orbit_like", "root": str(root), "input_size": [32, 32], "mask_encoding": "0_255",
         "known_leakage": False,
         "expected": {"counts": {"train": train_sources * 16, "val": val_sources * 16, "test": 0},
                      "native_size_WxH": {"train": [PATCH, PATCH], "val": [PATCH, PATCH]},
                      "source_pairs": {"train": train_sources, "val": val_sources}, "patches_per_source": 16},
         "patch_extraction": {"size": PATCH, "stride": PATCH, "source_size": SOURCE, "overlap": False},
         "builder": {"kind": "list_files", "has_test": False, "split_dirs": {"train": "train", "val": "val", "test": "test"},
                     "t1_dir": "A", "t2_dir": "B", "mask_dir": "label", "mask_exts": ["png"],
                     "source_regex": r"^(?P<source>.+)_y(?P<y>\d+)_x(?P<x>\d+)\."}}
    return d


# ---------------------------------------------------------------- protocol-set resolution
def test_orbit_protocol_set_members_and_resolution(monkeypatch, tmp_path):
    assert protocol_set_members("orbit_v1") == ["dsifn", "levir_plus", "sysu", "whu"]
    cfg = resolve_run_config("fc_siam_diff", "dsifn", protocol="orbit_v1")
    assert cfg["protocol"]["training_protocol"] == "standardized" and cfg["protocol"]["dataset_protocol_set"] == "orbit_v1"
    assert cfg["training"]["epochs"] == 200 and cfg["dataset"]["protocol_id"].startswith("orbit_v1_dsifn")
    cfg = resolve_run_config("fc_siam_diff", "levir_plus", protocol="orbit_v1")
    assert cfg["dataset"]["protocol_id"] == "orbit_v1_levir_plus_637_348_val_only"
    # other protocols keep their dataset configs untouched
    assert resolve_run_config("fc_siam_diff", "levir_plus")["dataset"]["protocol_id"] == "levir_plus_legacy_test_as_val"
    with pytest.raises(FileNotFoundError, match="not part of protocol set"):
        resolve_run_config("fc_siam_diff", "levir_plus_v2", protocol="orbit_v1")   # the 80/20 re-split is not orbit_v1


def test_unreadable_whu_is_blocked_not_worked_around(monkeypatch, tmp_path):
    monkeypatch.setenv("CDBENCH_DATA_WHU", str(tmp_path / "does_not_exist"))
    with pytest.raises(DatasetBlockedError, match="BLOCKED"):
        resolve_run_config("fc_siam_diff", "whu", protocol="orbit_v1")
    (tmp_path / "readable" / "train" / "A").mkdir(parents=True)
    monkeypatch.setenv("CDBENCH_DATA_WHU", str(tmp_path / "readable"))
    cfg = resolve_run_config("fc_siam_diff", "whu", protocol="orbit_v1")       # unblocks itself once readable
    assert cfg["dataset"]["expected"]["counts"] == {"train": 6096, "val": 762, "test": 762}


# ---------------------------------------------------------------- protocols without an independent test partition
def test_manifest_without_test_partition(tmp_path, monkeypatch):
    d = _levir_like(tmp_path, monkeypatch)
    ms = prepare_dataset({"dataset": d}, out_root=tmp_path / "m")
    assert not ms.has_test and ms.reported_split == "val" and ms.meta["counts"] == {"train": 48, "val": 32, "test": 0}
    assert ms.rows("test") == []
    with pytest.raises(ValueError, match="no independent test partition"):
        ChangeDetectionDataset(ms, "test", input_size=(32, 32))
    with pytest.raises(ValueError, match="must not carry test rows"):
        write_manifest_set(tmp_path / "x", tmp_path, "p", {"train": [], "val": [], "test": [{"sample_id": "a"}]},
                           split_source="x", seed=None, has_independent_test=False)
    rows = ms.rows("train")
    assert {(r["origin_y"], r["origin_x"]) for r in rows} >= {("0", "0"), ("24", "24")}      # patch coordinates recorded
    assert len({r["source_id"] for r in rows}) == 3                                               # source ids preserved


def test_audit_enforces_protocol_specification(tmp_path, monkeypatch):
    d = _levir_like(tmp_path, monkeypatch)
    ms = prepare_dataset({"dataset": d}, out_root=tmp_path / "m")
    rep = audit_manifest(ms, "0_255")
    assert rep["status"] == "PASS" and rep["has_independent_test"] is False
    assert all(c["ok"] for c in rep["expected_check"]["checks"].values()), rep["expected_check"]
    # a patch missing from one source: counts AND patches-per-source both fail, the dataset is FAIL (not merely counted)
    d2 = _levir_like(tmp_path / "b", monkeypatch, drop_patch=True)
    ms2 = prepare_dataset({"dataset": d2}, out_root=tmp_path / "m2")
    bad = audit_manifest(ms2, "0_255")
    assert bad["status"] == "FAIL"
    names = [m.split(":")[0] for m in bad["expected_check"]["mismatches"]]
    assert "counts" in names and "patches_per_source[train]" in names
    # wrong source-pair count is reported even though the patch totals are right
    d3 = _levir_like(tmp_path / "c", monkeypatch)
    d3["expected"]["source_pairs"] = {"train": 4, "val": 2}
    ms3 = prepare_dataset({"dataset": d3}, out_root=tmp_path / "m3")
    assert any(m.startswith("source_pairs[train]") for m in check_expected(ms3, audit_manifest(ms3, "0_255"))["mismatches"])


def test_overlapping_or_misaligned_patch_grid_is_detected(tmp_path, monkeypatch):
    d = _levir_like(tmp_path, monkeypatch)
    ms = prepare_dataset({"dataset": d}, out_root=tmp_path / "m")
    p = ms.directory / "train.csv"
    rows = list(csv.DictReader(open(p)))
    rows[0]["origin_x"] = "4"                    # 4 px offset with stride 8: overlapping patches
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    ms = ManifestSet.load(ms.directory)
    rep = audit_manifest(ms, "0_255")
    assert any("nonoverlapping_grid[train]" in m for m in rep["expected_check"]["mismatches"])


class _Recorder(TinySiameseAdapter):
    """Records every tensor the model is called with, to prove whole-image inference."""
    shapes: list = []

    def forward(self, model, a, b):
        _Recorder.shapes.append((tuple(a.shape), tuple(b.shape)))
        return super().forward(model, a, b)


def test_validation_only_run_reports_validation_never_test(tmp_path, monkeypatch):
    d = _levir_like(tmp_path, monkeypatch)
    ms = prepare_dataset({"dataset": d}, out_root=tmp_path / "datasets" / "manifests")
    audit_manifest(ms, "0_255", out_path=ms.directory / "audit.json")
    cfg = make_cfg(d, epochs=2)
    summary = execute_run(cfg, TinySiameseAdapter(), family="test", device="cpu", experiments=tmp_path / "experiments")
    (rd,) = sorted((tmp_path / "experiments").glob("*/*/*/run_*"))
    m = rd / "metrics"
    assert (m / "final_validation.json").exists() and (m / "per_image_val.csv").exists()
    assert not (m / "final_test.json").exists() and not (m / "per_image_test.csv").exists()
    fv = json.loads((m / "final_validation.json").read_text())
    assert fv["split"] == "val" and fv["result_split"] == "validation" and fv["independent_test"] is False
    assert fv["n_samples"] == 32 and "NOT an independent held-out test" in fv["note"]
    assert summary["test"] is None and summary["validation"]["f1"] == fv["f1"]
    assert summary["result_split"] == "validation" and summary["independent_test"] is False
    man = json.loads((rd / "run_manifest.json").read_text())
    assert man["status"] == "completed" and man["reported_split"] == "val" and man["independent_test"] is False
    assert man["retention"]["finalized"] and not (rd / "checkpoints" / "latest.pth").exists() and (rd / "checkpoints" / "best.pth").exists()
    # reported number == best checkpoint on validation at the validation-selected threshold == the best-epoch history row
    hist = list(csv.DictReader(open(m / "history.csv")))
    best = max(hist, key=lambda r: (float(r["val_f1"]), -int(r["epoch"])))
    assert fv["checkpoint_epoch"] == int(best["epoch"]) and fv["f1"] == pytest.approx(float(best["val_f1"]), abs=1e-6)


def test_leaderboard_separates_validation_from_test(synthetic, tmp_path, monkeypatch):
    from cdbench.reporting.leaderboard import build_leaderboard, collect_runs, render_text
    dcfg, ms, exp = synthetic
    execute_run(make_cfg(dcfg, epochs=1), TinySiameseAdapter(), family="test", device="cpu", experiments=exp)   # has a test split
    d = _levir_like(tmp_path, monkeypatch)
    ms2 = prepare_dataset({"dataset": d}, out_root=tmp_path / "datasets" / "manifests")
    audit_manifest(ms2, "0_255", out_path=ms2.directory / "audit.json")
    execute_run(make_cfg(d, epochs=1), TinySiameseAdapter(), family="test", device="cpu", experiments=exp)
    rows = collect_runs(exp)
    assert sorted(r["result_split"] for r in rows) == ["test", "validation"]
    tables = build_leaderboard(rows)
    assert len(tables) == 2 and sorted(k[-1] for k in tables) == ["test", "validation"]      # never ranked together
    txt = render_text(tables)
    assert "results: VALIDATION" in txt and "not an independent test" in txt and "results: TEST" in txt


# ---------------------------------------------------------------- direct-resize evaluation (DSIFN-style): no tiling
def test_whole_image_direct_resize_evaluation_has_one_prediction_per_pair(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    root, N, NATIVE = tmp_path / "ds", 5, 64
    for split, n in (("train", 8), ("val", 4), ("test", N)):
        (root / "list").mkdir(parents=True, exist_ok=True)
        with open(root / "list" / f"{split}.txt", "a") as fh:
            for i in range(n):
                _write(root, split, f"{i}.png", rng, size=NATIVE)
                fh.write(f"{i}.png\n")
    monkeypatch.setenv("CDBENCH_DATASETS", str(tmp_path / "datasets"))
    monkeypatch.setenv("CDBENCH_EXPERIMENTS", str(tmp_path / "experiments"))
    d = {"name": "ds", "protocol_id": "direct", "root": str(root), "input_size": [32, 32], "mask_encoding": "0_255", "known_leakage": False,
         "builder": {"kind": "list_files", "split_dirs": {"train": "train", "val": "val", "test": "test"}, "t1_dir": "A", "t2_dir": "B",
                     "mask_dir": "label", "mask_exts": ["png"]}}
    ms = prepare_dataset({"dataset": d}, out_root=tmp_path / "datasets" / "manifests")
    audit_manifest(ms, "0_255", out_path=ms.directory / "audit.json")
    # 1) the loader resizes the whole native image; masks with NEAREST, images with bilinear; independent recomputation via PIL
    ds = ChangeDetectionDataset(ms, "test", input_size=(32, 32))
    assert len(ds) == N
    for i, r in enumerate(ms.rows("test")):
        it = ds[i]
        raw_m = np.asarray(Image.open(root / r["mask"]))
        want = np.asarray(Image.fromarray((raw_m > 0).astype(np.uint8)).resize((32, 32), Image.NEAREST))
        assert it["mask"].shape == (1, 32, 32) and np.array_equal(it["mask"][0].numpy(), want)
        assert it["metadata"]["native_size"] == [NATIVE, NATIVE] and it["image_t1"].shape == (3, 32, 32)
    # 2) end-to-end: the model only ever sees whole resized images; N pairs in -> N predictions out; no reconstruction
    _Recorder.shapes = []
    execute_run(make_cfg(d, epochs=1, eval_batch_size=2), _Recorder(), family="test", device="cpu",
                experiments=tmp_path / "experiments", save_predictions=True)
    (rd,) = sorted((tmp_path / "experiments").glob("*/*/*/run_*"))
    preds = sorted((rd / "predictions").rglob("*.png"))
    assert len(preds) == N and all(Image.open(p).size == (32, 32) for p in preds)
    assert json.loads((rd / "metrics" / "final_test.json").read_text())["n_samples"] == N
    test_batches = _Recorder.shapes[-3:]                                    # ceil(5/2) = 3 test batches ran last
    assert [s[0][0] for s in test_batches] == [2, 2, 1] and all(s[0][1:] == (3, 32, 32) for s in test_batches)
    assert not any(s[0][-1] != 32 or s[0][-2] != 32 for s in _Recorder.shapes)   # never a 64px image or a 4-tile of it


# ---------------------------------------------------------------- patch coordinate recovery (used to unblock WHU-CD later)
def test_locate_patches_exact_grid_and_spatial_separation():
    from cdbench.data.locate import locate_patches
    rng = np.random.default_rng(5)
    whole = {"A": rng.integers(0, 255, (24, 40, 3), dtype=np.uint8)}        # 3 x 5 grid of 8px cells
    cut = lambda gy, gx: whole["A"][gy * 8:gy * 8 + 8, gx * 8:gx * 8 + 8]
    patches = [("train", "0.png", cut(0, 0)), ("train", "1.png", cut(0, 1)), ("val", "0.png", cut(0, 2)),
               ("test", "0.png", cut(2, 4)), ("test", "1.png", rng.integers(0, 255, (8, 8, 3), dtype=np.uint8))]
    res = locate_patches(whole, patches, 8)
    got = {(r["split"], r["name"]): (r["origin_y"], r["origin_x"]) for r in res["rows"]}
    assert got[("train", "1.png")] == (0, 8) and got[("test", "0.png")] == (16, 32) and got[("val", "0.png")] == (0, 16)
    assert res["unmatched"] == [("test", "1.png")] and res["nonoverlapping"]            # a random patch is never "placed"
    assert res["adjacent_to_train"]["val"] == {"touching_train": 1, "total": 1}          # val cell (0,2) touches train cell (0,1)
    assert res["adjacent_to_train"]["test"] == {"touching_train": 0, "total": 1}
    res2 = locate_patches(whole, patches + [("val", "dup.png", cut(0, 0))], 8)           # two patches on one cell -> overlap flagged
    assert not res2["nonoverlapping"]


def test_accepted_leakage_requires_exact_pair_kind_and_count(tmp_path, monkeypatch):
    import shutil
    d = _levir_like(tmp_path, monkeypatch)
    root = Path(d["root"])
    # make one validation T2 image byte-identical to a train T2 image (exact duplicate leakage)
    shutil.copy(root / "train" / "B" / "tr_0_y0000_x0000.png", root / "val" / "B" / "va_0_y0000_x0000.png")
    ms = prepare_dataset({"dataset": d}, out_root=tmp_path / "m")
    assert audit_manifest(ms, "0_255")["status"] == "FAIL"                       # unaccepted leakage blocks training
    d["accepted_leakage"] = [{"pair": "train/val", "kind": "exact_duplicate_t2_sha", "count": 1}]
    ms2 = prepare_dataset({"dataset": d}, out_root=tmp_path / "m2")
    rep = audit_manifest(ms2, "0_255")
    assert rep["status"] == "WARN" and rep["leakage"] == [] and len(rep["accepted_leakage"]) == 1
    assert any("ACCEPTED known leakage" in w for w in rep["warnings"])
    d["accepted_leakage"][0]["count"] = 2                                         # wrong count: acceptance does not apply
    ms3 = prepare_dataset({"dataset": d}, out_root=tmp_path / "m3")
    assert audit_manifest(ms3, "0_255")["status"] == "FAIL"


# ---------------------------------------------------------------- benchmark planning under orbit_v1
def test_benchmark_plan_orbit_v1_skips_blocked_and_unimplemented(tmp_path, monkeypatch):
    from cdbench.engine.benchmark import plan_benchmark
    monkeypatch.setenv("CDBENCH_EXPERIMENTS", str(tmp_path / "exp"))
    monkeypatch.setenv("CDBENCH_DATA_WHU", str(tmp_path / "unreadable"))
    run, skip = plan_benchmark({"protocol": "orbit_v1", "datasets": ["whu", "levir_plus"], "models": ["fc_siam_diff", "egctnet", "lrnet"], "seeds": [42]})
    assert [(e["model"], e["dataset"], e["epochs"]) for e in run] == [("fc_siam_diff", "levir_plus", 200)]
    assert run[0]["cfg"]["protocol"]["dataset_protocol_set"] == "orbit_v1"
    reasons = {(e["model"], e["dataset"]): e["reason"] for e in skip}
    assert "BLOCKED" in reasons[("fc_siam_diff", "whu")]
    assert "NOT_IMPLEMENTED" in reasons[("egctnet", "levir_plus")] and "NOT_IMPLEMENTED" in reasons[("lrnet", "whu")]


def test_data_root_env_override(tmp_path, monkeypatch):
    d = tmp_path / "manifests" / "levir_plus" / "p"
    d.mkdir(parents=True)
    (d / "split_manifest.json").write_text(json.dumps({"protocol_id": "p", "root": "/slow/nfs/levir"}))
    ms = ManifestSet.load(d)
    monkeypatch.delenv("CDBENCH_DATA_LEVIR_PLUS", raising=False)
    assert ms.root == Path("/slow/nfs/levir")
    monkeypatch.setenv("CDBENCH_DATA_LEVIR_PLUS", "/local/nvme/levir")
    assert ms.root == Path("/local/nvme/levir")
