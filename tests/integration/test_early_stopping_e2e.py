"""Early stopping through the real trainer on a tiny CPU dataset: stop, no counter reset on resume, cooperative stop, interrupts."""
import csv
import json
from pathlib import Path

import pytest
import torch

from cdbench.adapters.reference import TinySiameseAdapter
from cdbench.engine import pipeline
from cdbench.engine.checkpoint import verify_best_checkpoint
from cdbench.engine.pipeline import execute_run, train_guarded
from cdbench.engine.run import find_run
from tests.conftest import make_cfg

ES = lambda patience: {"enabled": True, "patience": patience, "min_delta": 0.0, "monitor": "val_f1", "mode": "max"}
FROZEN = {"optimizer": {"name": "sgd", "lr": 0.0, "weight_decay": 0.0, "momentum": 0.0}}    # lr 0 -> the validation F1 can never improve


def run_dirs(exp: Path):
    return sorted(exp.glob("*/*/*/run_*"))


def history(rd):
    return [int(r["epoch"]) for r in csv.DictReader(open(rd / "metrics" / "history.csv"))]


def manifest(rd):
    return json.loads((rd / "run_manifest.json").read_text())


def test_stops_after_patience_and_keeps_the_best_checkpoint(synthetic):
    dcfg, ms, exp = synthetic
    cfg = make_cfg(dcfg, epochs=10, early_stopping=ES(2), **FROZEN)
    execute_run(cfg, TinySiameseAdapter(), family="test", device="cpu", experiments=exp)
    (rd,) = run_dirs(exp)
    assert history(rd) == [1, 2, 3]                                         # best at epoch 1, then 2 epochs without improvement -> stop
    m = manifest(rd)
    assert m["stopping_reason"] == "EARLY_STOPPING_PATIENCE" and m["best_epoch"] == 1 and m["epochs_completed"] == 3
    st = m["early_stopping"]
    assert st["epochs_without_improvement"] == 2 and st["best_epoch"] == 1 and st["last_completed_epoch"] == 3 and st["monitor_metric"] == "val_f1"
    assert verify_best_checkpoint(rd / "checkpoints" / "best.pth")["epoch"] == 1       # the exact best checkpoint, not the last
    assert m["status"] == "completed"                                       # the final test still ran on best.pth


def test_runs_to_the_epoch_cap_are_labelled_max_epochs_completed(synthetic):
    dcfg, ms, exp = synthetic
    execute_run(make_cfg(dcfg, epochs=2, early_stopping=ES(10)), TinySiameseAdapter(), family="test", device="cpu", experiments=exp)
    (rd,) = run_dirs(exp)
    assert history(rd) == [1, 2] and manifest(rd)["stopping_reason"] == "MAX_EPOCHS_COMPLETED"


class Boom(TinySiameseAdapter):
    def __init__(self, after):
        super().__init__(); self.after = after; self.n = 0

    def compute_loss(self, outputs, target, config):
        if outputs.requires_grad:
            self.n += 1
            if self.n > self.after:
                raise RuntimeError("simulated crash")
        return super().compute_loss(outputs, target, config)


def test_resume_does_not_reset_the_patience_counter(synthetic):
    dcfg, ms, exp = synthetic
    cfg = make_cfg(dcfg, epochs=10, early_stopping=ES(3), **FROZEN)
    with pytest.raises(RuntimeError, match="simulated"):
        execute_run(cfg, Boom(after=7), family="test", device="cpu", experiments=exp)       # 3 steps/epoch: dies in epoch 3, epochs 1-2 saved
    (rd,) = run_dirs(exp)
    ck = torch.load(rd / "checkpoints" / "latest.pth", weights_only=False)
    assert ck["meta"]["epoch"] == 2 and ck["meta"]["early_stopping"]["epochs_without_improvement"] == 1
    from cdbench.engine.trainer import train_run
    train_run(cfg, TinySiameseAdapter(), find_run(str(rd)), ms, resume=True, device="cpu")
    # counter 1 at the end of epoch 2 -> 2 at epoch 3 -> 3 at epoch 4 -> stop.  A reset on resume would have run to epoch 5.
    assert history(rd) == [1, 2, 3, 4] and manifest(rd)["stopping_reason"] == "EARLY_STOPPING_PATIENCE"


def test_resume_from_a_checkpoint_without_early_stopping_state_rebuilds_it_from_history(synthetic):
    dcfg, ms, exp = synthetic
    cfg = make_cfg(dcfg, epochs=10, early_stopping=ES(3), **FROZEN)
    with pytest.raises(RuntimeError):
        execute_run(cfg, Boom(after=7), family="test", device="cpu", experiments=exp)
    (rd,) = run_dirs(exp)
    p = rd / "checkpoints" / "latest.pth"
    ck = torch.load(p, weights_only=False)
    del ck["meta"]["early_stopping"]                                         # a checkpoint written before this feature existed
    torch.save(ck, p)
    from cdbench.engine.trainer import train_run
    train_run(cfg, TinySiameseAdapter(), find_run(str(rd)), ms, resume=True, device="cpu")
    assert history(rd) == [1, 2, 3, 4]


class RequestStop(TinySiameseAdapter):
    """Asks for a cooperative stop during epoch 1, the way an operator would (by creating the file in the run directory)."""
    def __init__(self, exp):
        super().__init__(); self.exp = exp

    def compute_loss(self, outputs, target, config):
        for rd in self.exp.glob("*/*/*/run_*"):
            (rd / "STOP_REQUEST").write_text("")
        return super().compute_loss(outputs, target, config)


def test_cooperative_stop_request_is_honoured_after_the_checkpoint_is_saved(synthetic):
    dcfg, ms, exp = synthetic
    execute_run(make_cfg(dcfg, epochs=10, early_stopping=ES(10)), RequestStop(exp), family="test", device="cpu", experiments=exp)
    (rd,) = run_dirs(exp)
    assert history(rd) == [1] and manifest(rd)["stopping_reason"] == "STOP_REQUESTED"
    assert (rd / "checkpoints" / "best.pth").exists()
    assert (rd / "STOP_REQUEST.honored_epoch001").exists() and not (rd / "STOP_REQUEST").exists()


class Interrupt(TinySiameseAdapter):
    def compute_loss(self, outputs, target, config):
        if outputs.requires_grad:
            raise KeyboardInterrupt
        return super().compute_loss(outputs, target, config)


def test_resume_path_records_interruption_and_keeps_checkpoints(synthetic):
    dcfg, ms, exp = synthetic
    cfg = make_cfg(dcfg, epochs=10, early_stopping=ES(10))
    with pytest.raises(RuntimeError):
        execute_run(cfg, Boom(after=4), family="test", device="cpu", experiments=exp)     # epoch 1 saved
    (rd,) = run_dirs(exp)
    before = {p.name: p.stat().st_size for p in (rd / "checkpoints").iterdir()}
    with pytest.raises(KeyboardInterrupt):
        train_guarded(cfg, Interrupt(), find_run(str(rd)), ms, resume=True, device="cpu")
    assert manifest(rd)["status"] == "interrupted"
    assert {p.name: p.stat().st_size for p in (rd / "checkpoints").iterdir()} == before   # nothing deleted or rewritten
