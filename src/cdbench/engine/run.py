"""Run directory layout and manifest bookkeeping."""
from __future__ import annotations

import csv
import datetime as dt
import logging
from pathlib import Path

import yaml

from cdbench.utils.io import read_json, write_json
from cdbench.utils.paths import experiments_root

from .checkpoint import MARKER

STATUSES = ("created", "training", "trained", "testing", "completed", "failed", "interrupted", "test_failed", "early_stopped")

HISTORY_BASE = ["epoch", "global_step", "train_loss", "val_loss", "lr", "val_precision", "val_recall",
                "val_f1", "val_iou", "val_oa", "val_bf1", "val_threshold", "epoch_seconds", "peak_gpu_mem_mb"]


class RunDir:
    def __init__(self, path: Path):
        self.path = Path(path)

    # -- paths
    @property
    def checkpoints(self): return self.path / "checkpoints"
    @property
    def best(self): return self.checkpoints / "best.pth"
    @property
    def latest(self): return self.checkpoints / "latest.pth"
    @property
    def metrics(self): return self.path / "metrics"
    @property
    def logs(self): return self.path / "logs"
    @property
    def history_csv(self): return self.metrics / "history.csv"
    @property
    def manifest_path(self): return self.path / "run_manifest.json"

    @classmethod
    def create(cls, family: str, model: str, dataset: str, *, root: Path | None = None, now: dt.datetime | None = None) -> "RunDir":
        now = now or dt.datetime.now()
        base = Path(root or experiments_root()) / family / model / dataset
        name = f"run_{now:%Y%m%d_%H%M%S}"
        path = base / name
        n = 1
        while path.exists():  # never collide / overwrite
            path = base / f"{name}_{n}"
            n += 1
        rd = cls(path)
        for d in (rd.checkpoints, rd.metrics, rd.logs, rd.path / "predictions", rd.path / "figures"):
            d.mkdir(parents=True, exist_ok=True)
        (path / MARKER).write_text("cdbench run directory; checkpoint cleanup is only permitted inside directories with this marker\n")
        return rd

    @property
    def run_id(self) -> str:
        p = self.path
        return f"{p.parents[1].name}__{p.parents[0].name}__{p.name}"

    # -- manifest
    def read_manifest(self) -> dict:
        return read_json(self.manifest_path) if self.manifest_path.exists() else {}

    def update_manifest(self, **fields) -> dict:
        m = self.read_manifest()
        m.update(fields)
        write_json(self.manifest_path, m)
        return m

    def set_status(self, status: str, **extra) -> None:
        assert status in STATUSES, status
        self.update_manifest(status=status, status_updated=dt.datetime.now().isoformat(timespec="seconds"), **extra)

    def write_config(self, cfg: dict) -> None:
        with open(self.path / "config.yaml", "w") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False)

    def read_config(self) -> dict:
        with open(self.path / "config.yaml") as fh:
            return yaml.safe_load(fh)

    # -- history
    def append_history(self, row: dict, columns: list[str]) -> None:
        new = not self.history_csv.exists()
        with open(self.history_csv, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({c: row.get(c, "") for c in columns})

    def truncate_history(self, last_epoch: int) -> None:
        """On resume, drop rows beyond the epoch of the restored checkpoint."""
        if not self.history_csv.exists():
            return
        with open(self.history_csv, newline="") as fh:
            rows = list(csv.DictReader(fh))
            cols = rows and list(rows[0]) or None
        if not rows:
            return
        keep = [r for r in rows if int(r["epoch"]) <= last_epoch]
        with open(self.history_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(keep)

    def logger(self) -> logging.Logger:
        lg = logging.getLogger(f"cdbench.{self.path}")
        if not lg.handlers:
            lg.setLevel(logging.INFO)
            fh = logging.FileHandler(self.logs / "train.log")
            sh = logging.StreamHandler()
            fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
            for h in (fh, sh):
                h.setFormatter(fmt)
                lg.addHandler(h)
            lg.propagate = False
        return lg


def find_run(run_id_or_path: str, root: Path | None = None) -> RunDir:
    p = Path(run_id_or_path)
    if p.exists() and (p / MARKER).exists():
        return RunDir(p)
    base = Path(root or experiments_root())
    hits = [d for d in base.glob("*/*/*/run_*") if (d / MARKER).exists() and RunDir(d).run_id == run_id_or_path]
    if not hits:
        raise FileNotFoundError(f"no run '{run_id_or_path}' under {base} (use 'cdbench runs list')")
    return RunDir(hits[0])
