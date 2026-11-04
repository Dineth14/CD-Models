"""Patience-based early stopping on the validation changed-class F1, with state that survives checkpoint/resume.

Opt-in (``training.early_stopping.enabled``); OFF by default in the main benchmark, which trains the full 200-epoch budget and keeps the best
validation-F1 checkpoint.  Recorded runs showed patience 10 can cost several F1 points (docs/EARLY_STOPPING_IMPLEMENTATION.md).
Rule when enabled (``max_epochs=200, patience=10, monitor=val_f1, mode=max, min_delta=0.0`` are the defaults):

* an epoch is a *new best* only when ``value > best + min_delta`` (``<`` for mode ``min``); a value that merely equals the best is
  not an improvement and does not reset the counter; NaN never improves;
* every completed validation epoch without a new best increments ``epochs_without_improvement``;
* training stops once ``epochs_without_improvement >= patience`` (e.g. best at epoch 24 -> stop after validating epoch 34).

The counter is saved in every checkpoint (``meta["early_stopping"]``) so a resumed run continues the count instead of resetting it.
It is independent of the *checkpoint selection* rule in ``trainer.is_better`` (which keeps its deterministic F1 -> BF1 -> earlier-epoch
tie-breaks): the two only differ when two epochs have exactly the same F1.  ``best.pth`` always follows ``is_better``.
"""
from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path

REASON_PATIENCE = "EARLY_STOPPING_PATIENCE"
REASON_MAX_EPOCHS = "MAX_EPOCHS_COMPLETED"
REASON_STOP_REQUEST = "STOP_REQUESTED"
REASON_EXTERNAL = "EARLY_STOPPING_PATIENCE_EXTERNAL_INTERRUPT"     # run was stopped from outside once patience was already exhausted
STOP_REQUEST_FILE = "STOP_REQUEST"                                    # cooperative stop: create this file in the run directory

DEFAULTS = {"enabled": False, "patience": 10, "min_delta": 0.0, "monitor": "val_f1", "mode": "max"}


@dataclass
class EarlyStopping:
    enabled: bool = True
    patience: int = 10
    min_delta: float = 0.0
    monitor: str = "val_f1"
    mode: str = "max"
    best_epoch: int = 0
    best_value: float | None = None
    epochs_without_improvement: int = 0
    last_completed_epoch: int = 0
    stopping_reason: str | None = None

    def __post_init__(self):
        if self.mode not in ("max", "min"):
            raise ValueError(f"early_stopping.mode must be max|min, got {self.mode!r}")
        if int(self.patience) < 1:
            raise ValueError("early_stopping.patience must be >= 1")

    @classmethod
    def from_config(cls, cfg: dict | None) -> "EarlyStopping":
        c = {**DEFAULTS, **(cfg or {})}
        return cls(enabled=bool(c["enabled"]), patience=int(c["patience"]), min_delta=float(c["min_delta"]),
                   monitor=str(c["monitor"]), mode=str(c["mode"]))

    def is_improvement(self, value: float) -> bool:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return False
        if self.best_value is None:
            return True
        return value > self.best_value + self.min_delta if self.mode == "max" else value < self.best_value - self.min_delta

    def update(self, epoch: int, value: float) -> bool:
        """Record one completed validation epoch.  Returns True when it is a new best."""
        self.last_completed_epoch = int(epoch)
        if self.is_improvement(value):
            self.best_value, self.best_epoch, self.epochs_without_improvement = float(value), int(epoch), 0
            return True
        self.epochs_without_improvement += 1
        return False

    def should_stop(self) -> bool:
        return self.enabled and self.epochs_without_improvement >= self.patience

    # -- persistence ---------------------------------------------------------------------------------------------------------
    def state_dict(self) -> dict:
        d = asdict(self)
        return {"best_epoch": d["best_epoch"], "best_validation_f1": d["best_value"], "epochs_without_improvement": d["epochs_without_improvement"],
                "last_completed_epoch": d["last_completed_epoch"], "early_stopping_patience": d["patience"],
                "early_stopping_min_delta": d["min_delta"], "monitor_metric": d["monitor"], "mode": d["mode"],
                "early_stopping_enabled": d["enabled"], "stopping_reason": d["stopping_reason"]}

    def load_state_dict(self, s: dict) -> None:
        """Restore the counters.  The *configuration* (patience, min_delta, enabled) stays as configured for this session."""
        self.best_epoch = int(s["best_epoch"])
        self.best_value = None if s.get("best_validation_f1") is None else float(s["best_validation_f1"])
        self.epochs_without_improvement = int(s["epochs_without_improvement"])
        self.last_completed_epoch = int(s["last_completed_epoch"])
        self.stopping_reason = s.get("stopping_reason")

    def replay(self, rows: list[dict]) -> "EarlyStopping":
        """Rebuild the counters from a validation history (for checkpoints written before this feature existed)."""
        for r in rows:
            self.update(int(r["epoch"]), float(r[self.monitor]))
        return self


def read_history(path: Path, upto_epoch: int | None = None) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = list(csv.DictReader(open(path)))
    return [r for r in rows if upto_epoch is None or int(r["epoch"]) <= upto_epoch]


def stop_requested(run_dir: Path) -> bool:
    return (Path(run_dir) / STOP_REQUEST_FILE).exists()


def honour_stop_request(run_dir: Path, epoch: int) -> None:
    """Rename (never delete) the request file so a later resume is not stopped by the same request again."""
    p = Path(run_dir) / STOP_REQUEST_FILE
    if p.exists():
        p.rename(p.with_name(f"{STOP_REQUEST_FILE}.honored_epoch{int(epoch):03d}"))
