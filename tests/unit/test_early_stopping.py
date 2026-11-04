"""The patience rule: strict improvement of validation F1, counter persistence, cooperative stop-request bookkeeping."""
import math

import pytest

from cdbench.engine.early_stopping import (REASON_PATIENCE, EarlyStopping, honour_stop_request, read_history, stop_requested)


def _feed(es, values, start=1):
    for i, v in enumerate(values, start):
        es.update(i, v)
        if es.should_stop():
            return i                                              # a trainer stops here: no further epochs are validated
    return None


def test_spec_example_best_at_24_stops_after_validating_epoch_34():
    values = [0.5 + 0.01 * e for e in range(1, 25)]            # improves every epoch up to 24
    values += [0.70 - 0.001 * k for k in range(1, 20)]          # never improves afterwards
    es = EarlyStopping()                                         # defaults: patience 10, min_delta 0, val_f1, max
    assert _feed(es, values) == 34
    assert es.best_epoch == 24 and es.epochs_without_improvement == 10


def test_equal_value_is_not_an_improvement_and_does_not_reset_the_counter():
    es = EarlyStopping(patience=3)
    es.update(1, 0.80); es.update(2, 0.79)
    assert es.epochs_without_improvement == 1
    assert es.update(3, 0.80) is False                          # ties the best: no reset
    assert es.epochs_without_improvement == 2 and es.best_epoch == 1
    assert es.update(4, 0.8000001) is True                      # a strictly larger value resets
    assert es.epochs_without_improvement == 0 and es.best_epoch == 4


def test_min_delta_requires_a_margin():
    es = EarlyStopping(patience=5, min_delta=0.01)
    es.update(1, 0.800)
    assert es.update(2, 0.805) is False                          # +0.005 < min_delta
    assert es.update(3, 0.811) is True                           # > 0.800 + 0.01
    assert es.best_epoch == 3


def test_nan_never_improves():
    es = EarlyStopping(patience=2)
    es.update(1, 0.5)
    assert es.update(2, math.nan) is False and es.update(3, math.nan) is False
    assert es.should_stop() and es.best_epoch == 1


def test_mode_min():
    es = EarlyStopping(patience=2, mode="min", monitor="val_loss")
    es.update(1, 1.0); assert es.update(2, 0.9) is True; assert es.update(3, 0.95) is False


def test_disabled_tracks_but_never_stops():
    es = EarlyStopping(enabled=False, patience=1)
    _feed(es, [0.9, 0.1, 0.1, 0.1])
    assert es.epochs_without_improvement == 3 and not es.should_stop()


def test_state_roundtrip_continues_the_count():
    a = EarlyStopping(patience=4)
    _feed(a, [0.5, 0.6, 0.55, 0.55])
    s = a.state_dict()
    assert set(s) >= {"best_epoch", "best_validation_f1", "epochs_without_improvement", "last_completed_epoch", "early_stopping_patience",
                      "early_stopping_min_delta", "monitor_metric", "stopping_reason"}
    b = EarlyStopping(patience=4)
    b.load_state_dict(s)                                         # what resume does: NOT a fresh counter
    assert (b.best_epoch, b.best_value, b.epochs_without_improvement, b.last_completed_epoch) == (2, 0.6, 2, 4)
    b.update(5, 0.5); b.update(6, 0.5)
    assert b.should_stop() and b.last_completed_epoch == 6


def test_replay_from_history_equals_incremental():
    vals = [0.4, 0.5, 0.5, 0.45, 0.6, 0.59, 0.58]
    inc = EarlyStopping(); _feed(inc, vals)
    rows = [{"epoch": str(i), "val_f1": str(v)} for i, v in enumerate(vals, 1)]
    rep = EarlyStopping().replay(rows)
    assert rep.state_dict() == inc.state_dict()


def test_from_config_defaults_and_validation():
    es = EarlyStopping.from_config(None)
    assert (es.enabled, es.patience, es.min_delta, es.monitor, es.mode) == (False, 10, 0.0, "val_f1", "max")     # opt-in: off unless configured
    assert EarlyStopping.from_config({"enabled": True}).patience == 10
    assert EarlyStopping.from_config({"enabled": False}).enabled is False
    with pytest.raises(ValueError):
        EarlyStopping.from_config({"patience": 0})
    with pytest.raises(ValueError):
        EarlyStopping.from_config({"mode": "sideways"})


def test_stop_request_is_renamed_never_deleted(tmp_path):
    assert not stop_requested(tmp_path)
    (tmp_path / "STOP_REQUEST").write_text("")
    assert stop_requested(tmp_path)
    honour_stop_request(tmp_path, 7)
    assert not stop_requested(tmp_path) and (tmp_path / "STOP_REQUEST.honored_epoch007").exists()


def test_read_history_filters_by_epoch(tmp_path):
    p = tmp_path / "h.csv"
    p.write_text("epoch,val_f1\n1,0.1\n2,0.2\n3,0.3\n")
    assert [r["epoch"] for r in read_history(p, 2)] == ["1", "2"] and read_history(tmp_path / "missing.csv") == []


def test_default_training_config_keeps_early_stopping_off_but_configured():
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load(open(Path(__file__).resolve().parents[2] / "configs/training/default_200epochs.yaml"))
    assert cfg["epochs"] == 200 and cfg["early_stopping"] == {"enabled": False, "patience": 10, "min_delta": 0.0, "monitor": "val_f1", "mode": "max"}
    assert cfg["checkpoint_metric"] == "val_f1" and cfg["checkpoint_mode"] == "max" and cfg["validation_interval"] == 1
    assert REASON_PATIENCE == "EARLY_STOPPING_PATIENCE"


def test_old_run_configs_still_load_and_stay_disabled():
    # configs snapshotted before this feature (resume uses the run's own config.yaml) carry only {enabled, patience}
    for legacy in ({"enabled": False, "patience": 20}, {"enabled": False}, {}, None):
        es = EarlyStopping.from_config(legacy)
        assert es.enabled is False and es.monitor == "val_f1" and es.min_delta == 0.0
    assert EarlyStopping.from_config({"enabled": False, "patience": 20}).patience == 20
