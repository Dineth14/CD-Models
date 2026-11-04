#!/usr/bin/env python
"""Record that a run was stopped from outside (SIGINT) after its patience was already exhausted.

Refuses unless: the run is in status training/interrupted, no live process still has its train.log open, the validation history shows
``epochs_without_improvement >= patience``, and best.pth's metadata matches the best epoch of that history.  Writes the ``early_stopped``
status and the early-stopping state into run_manifest.json and a note next to the logs; never deletes or rewrites a checkpoint or log.

    python scripts/mark_early_stopped.py RUN_DIR [RUN_DIR ...] [--patience 10]
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cdbench.engine.checkpoint import verify_best_checkpoint  # noqa: E402
from cdbench.engine.early_stopping import REASON_EXTERNAL, EarlyStopping, read_history  # noqa: E402
from cdbench.engine.run import RunDir  # noqa: E402


def holders(path: Path) -> list[int]:
    out = []
    for p in filter(str.isdigit, os.listdir("/proc")):
        try:
            for fd in os.listdir(f"/proc/{p}/fd"):
                if os.path.realpath(f"/proc/{p}/fd/{fd}") == str(path.resolve()):
                    out.append(int(p)); break
        except OSError:
            continue
    return out


def mark(run_dir: Path, patience: int) -> str:
    run = RunDir(run_dir)
    m = run.read_manifest()
    if m.get("status") not in ("training", "interrupted"):
        return f"REFUSED {run_dir.name}: status is {m.get('status')!r}"
    live = holders(run.logs / "train.log")
    if live:
        return f"REFUSED {run_dir.name}: train.log still open by pid {live}"
    rows = read_history(run.history_csv)
    es = EarlyStopping(patience=patience).replay(rows)
    if not es.should_stop():
        return f"REFUSED {run_dir.name}: only {es.epochs_without_improvement} epochs without improvement (< {patience})"
    meta = verify_best_checkpoint(run.best)
    if int(meta["epoch"]) != es.best_epoch or abs(float(meta["val_f1"]) - es.best_value) > 1e-9:
        return f"REFUSED {run_dir.name}: best.pth (epoch {meta['epoch']}, F1 {meta['val_f1']}) != history best (epoch {es.best_epoch}, F1 {es.best_value})"
    es.stopping_reason = REASON_EXTERNAL
    run.set_status("early_stopped", stopping_reason=REASON_EXTERNAL, early_stopping=es.state_dict(), best_epoch=es.best_epoch,
                   epochs_completed=es.last_completed_epoch, stopped_by="SIGINT to the training process (graceful interrupt path)")
    (run.logs / "early_stop_note.txt").write_text(
        f"{dt.datetime.now().isoformat(timespec='seconds')} stopped from outside after epoch {es.last_completed_epoch}: no validation F1 improvement "
        f"for {es.epochs_without_improvement} epochs (patience {patience}); best {es.best_value:.4f} at epoch {es.best_epoch}. best.pth and latest.pth kept.\n")
    return (f"MARKED  {run_dir.parent.parent.name}/{run_dir.parent.name}/{run_dir.name}: early_stopped, best epoch {es.best_epoch} "
            f"(val F1 {es.best_value:.4f}), stopped after epoch {es.last_completed_epoch}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+"); ap.add_argument("--patience", type=int, default=10)
    a = ap.parse_args()
    for r in a.runs:
        print(mark(Path(r).resolve(), a.patience))
