"""End-to-end run orchestration: train -> automatic final test -> safe finalisation."""
from __future__ import annotations

import datetime as dt
import traceback
from pathlib import Path

from cdbench.data.audit import training_allowed
from cdbench.data.manifest import ManifestSet
from cdbench.utils.env import environment_info, git_info
from cdbench.utils.io import read_json, write_json
from cdbench.utils.paths import datasets_root, repo_root

from .checkpoint import finalize_run
from .run import RunDir, find_run


def manifest_dir_for(cfg: dict) -> Path:
    d = cfg["dataset"]
    return datasets_root() / "manifests" / d["name"] / d["protocol_id"]


def load_audit(ms: ManifestSet) -> dict | None:
    p = ms.directory / "audit.json"
    return read_json(p) if p.exists() else None


def write_summary(run: RunDir, cfg: dict, test: dict | None) -> dict:
    """``test`` is the final-evaluation result of the reported split.  It is stored under ``test`` only when that split IS an
    independent test; otherwise under ``validation`` (never relabelled)."""
    m = run.read_manifest()
    keys = ("precision", "recall", "f1", "iou", "oa", "bf1", "threshold")
    is_test = test is None or test.get("split", "test") == "test"
    summary = {"run_id": run.run_id, "status": m.get("status"), "model": cfg["model"]["name"],
               "dataset": cfg["dataset"]["name"], "dataset_protocol": cfg["dataset"]["protocol_id"],
               "training_protocol": cfg["protocol"]["training_protocol"], "seed": cfg["training"]["seed"],
               "epochs": cfg["training"]["epochs"], "best_epoch": m.get("best_epoch"),
               "params": m.get("params"), "smoke": bool(cfg.get("smoke")),
               "known_leakage": bool(cfg["dataset"].get("known_leakage")),
               "result_split": "test" if is_test else "validation", "independent_test": is_test,
               "test": None if (test is None or not is_test) else {k: test[k] for k in keys},
               "validation": None if (test is None or is_test) else {k: test[k] for k in keys}}
    write_json(run.path / "summary.json", summary)
    return summary


def execute_run(cfg: dict, adapter, *, family: str, device: str = "cuda:0", resume_run: RunDir | None = None,
                allow_known_leakage: bool = False, max_train_batches: int | None = None,
                max_val_batches: int | None = None, max_test_batches: int | None = None,
                experiments: Path | None = None, save_predictions: bool = False) -> dict:
    """Run (or resume) one experiment.  Returns the summary dict.  Never deletes anything but the run's own latest.pth."""
    from .tester import run_test

    ms = ManifestSet.load(manifest_dir_for(cfg))
    ok, why = training_allowed(load_audit(ms), ms.manifest_hash(), allow_known_leakage=allow_known_leakage)
    if not ok:
        raise RuntimeError(f"dataset '{cfg['dataset']['name']}' not cleared for training: {why}")
    resuming = resume_run is not None
    run = resume_run or RunDir.create(family, cfg["model"]["name"], cfg["dataset"]["name"], root=experiments)
    if not resuming:
        run.write_config(cfg)
        run.update_manifest(
            framework="cdbench", run_id=run.run_id, created=dt.datetime.now().isoformat(timespec="seconds"),
            model=cfg["model"]["name"], model_info=adapter.get_model_metadata(), dataset=cfg["dataset"]["name"],
            dataset_protocol=cfg["dataset"]["protocol_id"], dataset_manifest_hash=ms.manifest_hash(),
            audit_status=why, training_protocol=cfg["protocol"], seed=cfg["training"]["seed"],
            epochs=cfg["training"]["epochs"], git=git_info(repo_root()), environment=environment_info(),
            smoke=bool(cfg.get("smoke")), threshold_policy=cfg["training"].get("threshold_source"),
            dataset_known_leakage=bool(cfg["dataset"].get("known_leakage")),
            reported_split=ms.reported_split, independent_test=ms.has_test)
        write_json(run.path / "environment.json", environment_info())
        write_json(run.path / "model_info.json", adapter.get_model_metadata())
    train_guarded(cfg, adapter, run, ms, resume=resuming, device=device,
                  max_train_batches=max_train_batches, max_val_batches=max_val_batches)
    return finish_run(cfg, adapter, run, ms, device=device, max_test_batches=max_test_batches,
                      save_predictions=save_predictions)


def train_guarded(cfg, adapter, run: RunDir, ms: ManifestSet, *, resume: bool, device, max_train_batches=None, max_val_batches=None) -> dict:
    """``train_run`` with the run-status bookkeeping for interruption and failure (used by both ``train`` and ``resume``)."""
    from .trainer import train_run
    log = run.logger()
    try:
        return train_run(cfg, adapter, run, ms, resume=resume, device=device,
                         max_train_batches=max_train_batches, max_val_batches=max_val_batches)
    except KeyboardInterrupt:
        run.set_status("interrupted")
        log.error("interrupted; latest.pth preserved for 'cdbench resume'")
        raise
    except BaseException as e:
        run.set_status("failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        log.error("training failed: %s; latest.pth preserved", e)
        raise


def finish_run(cfg, adapter, run: RunDir, ms: ManifestSet, *, device="cuda:0", max_test_batches=None,
               save_predictions=False) -> dict:
    """Final test + finalisation.  A failed test keeps best.pth AND latest.pth."""
    from .tester import run_test
    log = run.logger()
    run.set_status("testing")      # for protocols without an independent test this evaluates the (labelled) validation split
    try:
        test = run_test(cfg, adapter, run, ms, device=device, max_batches=max_test_batches,
                        save_predictions=save_predictions)
    except BaseException as e:
        run.set_status("test_failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        log.error("final test failed: %s; best.pth and latest.pth preserved ('cdbench test --run %s' to retry)", e, run.run_id)
        raise
    run.set_status("completed", final_f1=test["f1"], final_result_split=test.get("result_split", "test"),
                   **({"final_test_f1": test["f1"]} if test.get("split", "test") == "test" else {"final_validation_f1": test["f1"]}))
    summary = write_summary(run, cfg, test)
    fin = finalize_run(run.path)
    run.update_manifest(retention=fin)
    if not fin["finalized"]:
        log.warning("run finished but not finalised (latest.pth kept): %s", fin["problems"])
    else:
        log.info("run finalised; removed %s", fin["removed"] or "nothing")
    return summary


def retest_run(run_ref: str, adapter_factory, *, device="cuda:0", checkpoint: Path | None = None, save_predictions=False) -> dict:
    """'cdbench test --run ID': reload config from the run and re-evaluate (does not touch checkpoints)."""
    from .tester import run_test
    run = find_run(run_ref)
    cfg = run.read_config()
    ms = ManifestSet.load(manifest_dir_for(cfg))
    adapter = adapter_factory(cfg)
    if run.read_manifest().get("status") in ("training", "interrupted", "failed") and not checkpoint and not run.best.exists():
        raise RuntimeError("run has no best.pth yet")
    res = run_test(cfg, adapter, run, ms, device=device, checkpoint=checkpoint, save_predictions=save_predictions)
    return res
