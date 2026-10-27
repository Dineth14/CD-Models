"""End-to-end engine tests on a tiny synthetic dataset (CPU).  Covers checkpoint retention scenarios."""
import csv
import json
from pathlib import Path

import pytest
import torch

from cdbench.adapters.reference import TinySiameseAdapter
from cdbench.data.manifest import ManifestSet
from cdbench.engine import pipeline
from cdbench.engine.checkpoint import MARKER, finalize_run, verify_best_checkpoint
from cdbench.engine.pipeline import execute_run
from cdbench.engine.run import RunDir, find_run
from tests.conftest import make_cfg


def run_dirs(exp: Path):
    return sorted(exp.glob("*/*/*/run_*"))


def test_full_run_standardized_files_and_latest_removed(synthetic):
    dcfg, ms, exp = synthetic
    cfg = make_cfg(dcfg, epochs=3)
    summary = execute_run(cfg, TinySiameseAdapter(), family="test", device="cpu", experiments=exp)
    (rd,) = run_dirs(exp)
    # retention: best kept, this run's latest removed, everything else present
    assert (rd / "checkpoints" / "best.pth").exists() and not (rd / "checkpoints" / "latest.pth").exists()
    for rel in ("config.yaml", "run_manifest.json", "summary.json", "environment.json", "model_info.json",
                "metrics/history.csv", "metrics/final_test.json", "metrics/confusion_matrix.json",
                "metrics/per_image_test.csv", "metrics/best_validation.json", "logs/train.log"):
        assert (rd / rel).exists(), rel
    man = json.loads((rd / "run_manifest.json").read_text())
    assert man["status"] == "completed" and man["retention"]["finalized"] and man["epochs_completed"] == 3
    assert man["effective_batch_size"] == 4 and man["dataset_manifest_hash"] == ms.manifest_hash()
    rows = list(csv.DictReader(open(rd / "metrics" / "history.csv")))
    assert [int(r["epoch"]) for r in rows] == [1, 2, 3]  # validation every epoch, full 3 epochs, no early stop
    for col in ("global_step", "train_loss", "val_loss", "lr", "val_precision", "val_recall", "val_f1", "val_iou",
                "val_oa", "val_bf1", "val_threshold", "epoch_seconds", "peak_gpu_mem_mb"):
        assert col in rows[0]
    assert int(rows[-1]["global_step"]) == 3 * 3  # 12 train / bs4 = 3 steps per epoch
    # test result == reload of best.pth with its stored validation threshold
    meta = verify_best_checkpoint(rd / "checkpoints" / "best.pth")
    ft = json.loads((rd / "metrics" / "final_test.json").read_text())
    assert ft["threshold"] == meta["threshold"] and ft["n_samples"] == 6 and ft["checkpoint_epoch"] == meta["epoch"]
    assert summary["test"]["f1"] == ft["f1"]


def test_best_checkpoint_is_selected_by_validation_not_test(synthetic):
    dcfg, ms, exp = synthetic
    execute_run(make_cfg(dcfg, epochs=4), TinySiameseAdapter(), family="test", device="cpu", experiments=exp)
    (rd,) = run_dirs(exp)
    rows = list(csv.DictReader(open(rd / "metrics" / "history.csv")))
    best_row = max(rows, key=lambda r: (float(r["val_f1"]), -int(r["epoch"])))  # ties -> earlier epoch (bf1 tiebreak aside)
    meta = verify_best_checkpoint(rd / "checkpoints" / "best.pth")
    assert float(meta["val_f1"]) == pytest.approx(max(float(r["val_f1"]) for r in rows))
    assert "test" not in json.dumps(meta)


class Boom(TinySiameseAdapter):
    """Raises in the training loss after N calls: simulates a crash mid-training."""
    def __init__(self, after):
        super().__init__(); self.after = after; self.n = 0

    def compute_loss(self, outputs, target, config):
        if outputs.requires_grad:
            self.n += 1
            if self.n > self.after:
                raise RuntimeError("simulated crash")
        return super().compute_loss(outputs, target, config)


def test_interrupted_training_keeps_latest_and_resume_completes(synthetic):
    dcfg, ms, exp = synthetic
    cfg = make_cfg(dcfg, epochs=4)
    with pytest.raises(RuntimeError, match="simulated"):
        execute_run(cfg, Boom(after=7), family="test", device="cpu", experiments=exp)  # 3 steps/epoch -> dies in epoch 3
    (rd,) = run_dirs(exp)
    assert (rd / "checkpoints" / "latest.pth").exists() and (rd / "checkpoints" / "best.pth").exists()
    assert json.loads((rd / "run_manifest.json").read_text())["status"] == "failed"
    ck = torch.load(rd / "checkpoints" / "latest.pth", weights_only=False)
    assert ck["meta"]["epoch"] == 2
    # resume with a healthy adapter: same config -> completes remaining epochs, then finalises
    from cdbench.engine.trainer import train_run
    run = find_run(str(rd))
    train_run(cfg, TinySiameseAdapter(), run, ms, resume=True, device="cpu")
    rows = list(csv.DictReader(open(rd / "metrics" / "history.csv")))
    assert [int(r["epoch"]) for r in rows] == [1, 2, 3, 4]
    pipeline.finish_run(cfg, TinySiameseAdapter(), run, ms, device="cpu")
    assert not (rd / "checkpoints" / "latest.pth").exists() and (rd / "checkpoints" / "best.pth").exists()


def test_resume_refuses_changed_config(synthetic):
    dcfg, ms, exp = synthetic
    cfg = make_cfg(dcfg, epochs=4)
    with pytest.raises(RuntimeError):
        execute_run(cfg, Boom(after=4), family="test", device="cpu", experiments=exp)
    (rd,) = run_dirs(exp)
    from cdbench.engine.trainer import train_run
    changed = make_cfg(dcfg, epochs=4, optimizer={"name": "adamw", "lr": 5e-2, "weight_decay": 0.0})
    with pytest.raises(RuntimeError, match="config differs"):
        train_run(changed, TinySiameseAdapter(), find_run(str(rd)), ms, resume=True, device="cpu")


def test_failed_final_test_preserves_best_and_latest(synthetic, monkeypatch):
    dcfg, ms, exp = synthetic
    import cdbench.engine.tester as tester

    def broken(*a, **k):
        raise RuntimeError("test split exploded")
    monkeypatch.setattr(tester, "run_test", broken)
    with pytest.raises(RuntimeError, match="exploded"):
        execute_run(make_cfg(dcfg, epochs=2), TinySiameseAdapter(), family="test", device="cpu", experiments=exp)
    (rd,) = run_dirs(exp)
    assert (rd / "checkpoints" / "best.pth").exists() and (rd / "checkpoints" / "latest.pth").exists()
    assert json.loads((rd / "run_manifest.json").read_text())["status"] == "test_failed"


def test_finalize_refuses_without_final_test(synthetic):
    dcfg, ms, exp = synthetic
    execute_run(make_cfg(dcfg, epochs=2), TinySiameseAdapter(), family="test", device="cpu", experiments=exp)
    (rd,) = run_dirs(exp)
    torch.save(torch.load(rd / "checkpoints" / "best.pth", weights_only=False), rd / "checkpoints" / "latest.pth")
    (rd / "metrics" / "final_test.json").unlink()
    res = finalize_run(rd)
    assert not res["finalized"] and (rd / "checkpoints" / "latest.pth").exists()


def test_historical_checkpoints_are_never_touched(tmp_path):
    legacy = tmp_path / "results" / "bit_cd" / "sysu_cd" / "checkpoints"
    legacy.mkdir(parents=True)
    for n in ("best_model.pth", "latest.pth"):
        (legacy / n).write_bytes(b"legacy-weights")
    res = finalize_run(legacy.parent)   # no marker -> refuse
    assert not res["finalized"] and "not a cdbench run" in res["problems"][0]
    assert (legacy / "latest.pth").read_bytes() == b"legacy-weights" and (legacy / "best_model.pth").exists()
    # even a marker-less directory shaped like a new run is protected
    fake = tmp_path / "fake_run"; (fake / "checkpoints").mkdir(parents=True); (fake / "checkpoints" / "latest.pth").write_bytes(b"x")
    assert not finalize_run(fake)["finalized"] and (fake / "checkpoints" / "latest.pth").exists()


def test_run_dirs_never_collide(tmp_path):
    import datetime as dt
    now = dt.datetime(2026, 1, 1, 12, 0, 0)
    a = RunDir.create("test", "m", "d", root=tmp_path, now=now)
    b = RunDir.create("test", "m", "d", root=tmp_path, now=now)
    assert a.path != b.path and (a.path / MARKER).exists()


def test_training_refused_when_audit_missing_or_failed(synthetic):
    dcfg, ms, exp = synthetic
    (ms.directory / "audit.json").unlink()
    with pytest.raises(RuntimeError, match="not cleared"):
        execute_run(make_cfg(dcfg, epochs=1), TinySiameseAdapter(), family="test", device="cpu", experiments=exp)
    assert not list(exp.glob("*/*/*/run_*"))  # nothing created


def test_leaderboard_groups_and_excludes_smoke(synthetic):
    dcfg, ms, exp = synthetic
    from cdbench.reporting.leaderboard import build_leaderboard, collect_runs, render_text
    execute_run(make_cfg(dcfg, epochs=1), TinySiameseAdapter(), family="test", device="cpu", experiments=exp)
    smoke = make_cfg(dcfg, epochs=1); smoke["smoke"] = True
    execute_run(smoke, TinySiameseAdapter(), family="test", device="cpu", experiments=exp)
    execute_run(make_cfg(dcfg, epochs=1, seed=2), TinySiameseAdapter(), family="test", device="cpu", experiments=exp)
    rows = collect_runs(exp)
    assert len(rows) == 2 and all(not r["known_leakage"] for r in rows)   # smoke run excluded
    tables = build_leaderboard(rows)
    assert len(tables) == 1
    (t,) = tables.values()
    assert t[0]["n_seeds"] == 2 and isinstance(t[0]["f1_std"], float)       # same model, two seeds -> mean/std
    assert t[0]["gflops"] == "N/A" and t[0]["fps"] == "N/A"                  # unmeasured stays N/A
    assert "BF1_EUCLID_TOL2_GLOBAL_V1" in render_text(tables)


def test_different_dataset_protocols_never_share_a_table(synthetic):
    dcfg, ms, exp = synthetic
    from cdbench.reporting.leaderboard import build_leaderboard
    rows = [dict(model="a", family="x", dataset="d", dataset_protocol=p, training_protocol="standardized",
                 bf1_protocol="B", seed=1, epochs=1, best_epoch=1, precision=.5, recall=.5, f1=.5, iou=.3, oa=.9, bf1=.4,
                 params=1, gflops="N/A", fps="N/A", peak_mem_mb="N/A", train_seconds="N/A", known_leakage=False,
                 checkpoint="", path="", run_id=p) for p in ("p1", "p2")]
    assert len(build_leaderboard(rows)) == 2
