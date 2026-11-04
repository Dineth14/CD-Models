#!/usr/bin/env python
"""Per-run convergence audit and the final benchmark table, built only from experiments/*/*/*/run_*.

* results/reports/training_convergence_audit.csv : validation history diagnostics for every run (plateau / overfitting evidence).
* results/reports/final_benchmark_results.csv    : one row per run that has a final evaluation file; test and validation results are
  never mixed (``evaluation_split`` says which).  bf1_tau3..5 stay EMPTY unless a tolerance sweep was run on frozen predictions.
Nothing is estimated: a missing value is an empty cell.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "reports"
CACHE = OUT / ".checkpoint_sha256_cache.json"
PATIENCE = 10
sys.path.insert(0, str(REPO / "src"))
from cdbench.engine.early_stopping import EarlyStopping  # noqa: E402


def replay_patience(f1: list[float], patience: int = PATIENCE):
    """What the benchmark rule would have done on this recorded curve: (stop epoch or None, best F1 at that point)."""
    es = EarlyStopping(patience=patience)
    for i, v in enumerate(f1, 1):
        es.update(i, v)
        if es.should_stop():
            return i, es.best_value
    return None, es.best_value


def sha256(path: Path, cache: dict) -> str:
    st = path.stat(); key = f"{path}|{st.st_size}|{int(st.st_mtime)}"
    if key not in cache:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        cache[key] = h.hexdigest()
    return cache[key]


def load(p: Path):
    return json.load(open(p)) if p.exists() else {}


def history(run: Path):
    p = run / "metrics" / "history.csv"
    return list(csv.DictReader(open(p))) if p.exists() else []


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache = load(CACHE)
    audit, final = [], []
    for run in sorted((REPO / "experiments").glob("*/*/*/run_*")):
        model, ds = run.parent.parent.name, run.parent.name
        man, env = load(run / "run_manifest.json"), load(run / "environment.json")
        H = history(run)
        if not H:
            continue
        f1 = [float(h["val_f1"]) for h in H]; vl = [float(h["val_loss"]) for h in H]; tl = [float(h["train_loss"]) for h in H]
        be = max(range(len(f1)), key=lambda i: f1[i])
        wo = len(f1) - 1 - be
        sec = sum(float(h.get("epoch_seconds") or 0) for h in H)
        stop_ep, f_at_stop = replay_patience(f1)
        reason = man.get("stopping_reason") or ("MAX_EPOCHS_COMPLETED" if man.get("status") == "completed" and len(H) >= int(man.get("epochs") or 200) else "")
        early_cfg = man.get("early_stopping") or {}
        audit.append(dict(model=model, dataset=ds, run=run.name, status=man.get("status"), epochs_done=len(H), max_epochs=man.get("epochs"),
                          best_epoch=be + 1, best_val_f1=round(f1[be], 5), last_val_f1=round(f1[-1], 5), epochs_without_improvement=wo,
                          patience10_reached=wo >= PATIENCE, min_val_loss_epoch=min(range(len(vl)), key=lambda i: vl[i]) + 1,
                          val_loss_min=round(min(vl), 4), val_loss_last=round(vl[-1], 4), train_loss_first=round(tl[0], 4), train_loss_last=round(tl[-1], 4),
                          lr_last=float(H[-1]["lr"]), mean_val_f1_last10=round(sum(f1[-10:]) / len(f1[-10:]), 5), val_f1_constant_last10=len(set(f1[-10:])) == 1 and len(f1) >= 10,
                          early_stopping_state_recorded=bool(early_cfg), stopping_reason=reason,
                          replay_patience10_stop_epoch=stop_ep if stop_ep else "", replay_f1_at_patience10_stop=round(f_at_stop, 5),
                          replay_f1_cost_vs_final_best=round(f1[be] - f_at_stop, 5) if stop_ep else "",
                          replay_epochs_saved=(len(H) - stop_ep) if stop_ep else ""))
        ev = next((run / "metrics" / n for n in ("final_test.json", "final_validation.json") if (run / "metrics" / n).exists()), None)
        if ev is None:
            continue
        e = json.load(open(ev)); ck = run / "checkpoints" / "best.pth"
        gpus = env.get("gpus") or []
        final.append(dict(model=model, dataset=ds, dataset_protocol=man.get("dataset_protocol"), evaluation_split=e.get("result_split"),
                          independent_test=e.get("independent_test"), training_status=man.get("status"), best_epoch=e.get("checkpoint_epoch"),
                          stopping_epoch=len(H), stopping_reason=reason, best_validation_f1=round(f1[be], 5), checkpoint_path=str(ck),
                          checkpoint_sha256=sha256(ck, cache) if ck.exists() else "", threshold=e.get("threshold"), precision=e.get("precision"),
                          recall=e.get("recall"), f1=e.get("f1"), iou=e.get("iou"), oa=e.get("oa"), bf1_tau2=e.get("bf1"), bf1_tau3="", bf1_tau4="", bf1_tau5="",
                          bf1_protocol=(e.get("protocol") or {}).get("bf1_protocol", "BF1_EUCLID_TOL2_GLOBAL_V1"),
                          training_gpu_hours=round(sec / 3600, 2), gpu_model=(gpus[0].get("name") if gpus and isinstance(gpus[0], dict) else ""),
                          environment=env.get("conda_env", ""), random_seed=man.get("seed", ""), run=run.name))
    json.dump(cache, open(CACHE, "w"))
    for name, rows in (("training_convergence_audit.csv", audit), ("final_benchmark_results.csv", final)):
        if rows:
            with open(OUT / name, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"audit rows {len(audit)}, final rows {len(final)}")


if __name__ == "__main__":
    sys.exit(main())
