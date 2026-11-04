# Early stopping

**Opt-in; OFF by default in the main benchmark.** The main benchmark trains the full 200-epoch budget and keeps the best checkpoint by validation
changed-class F1. Recorded runs showed that patience 10 can cost several F1 points (table at the end), so it is available for exploratory
experiments only: set `training.early_stopping.enabled: true` (defaults when enabled: `patience 10`, `min_delta 0.0`, monitor `val_f1`, mode `max`).
Command line: `cdbench train ... --set training.early_stopping.enabled=true [--set training.early_stopping.patience=15]`.
Code: `src/cdbench/engine/early_stopping.py`, wired into `engine/trainer.py`; configuration block in `configs/training/default_200epochs.yaml`.

## Rule

* An epoch is a **new best** only when `val_f1 > best + min_delta`. A value that merely **equals** the best is not an improvement and
  does not reset the counter. NaN never improves.
* After every completed validation epoch without a new best, `epochs_without_improvement += 1`.
* Training stops when `epochs_without_improvement >= patience`, after that epoch's validation and checkpoint writes are done.
  Example: best at epoch 24, no improvement in 25-34, training ends after validating epoch 34; `best.pth` stays the epoch-24 weights.
* Only validation F1 is used (never training loss/F1, never test results).
* If the loop runs to epoch 200 without triggering, the stopping reason is `MAX_EPOCHS_COMPLETED`.

`best.pth` is still chosen by the existing deterministic `is_better` rule (F1, then BF1, then earlier epoch). The two rules differ only
when two epochs have *exactly* equal F1; the early-stopping counter is strict, the checkpoint tie-break is not.

## What is persisted

Every checkpoint (`best.pth`, `latest.pth`) carries `meta["early_stopping"]`:

```text
best_epoch, best_validation_f1, epochs_without_improvement, last_completed_epoch,
early_stopping_patience, early_stopping_min_delta, monitor_metric, mode, early_stopping_enabled, stopping_reason
```

`cdbench resume` restores the counters (it does **not** restart the count). For a `latest.pth` written before this feature existed, the
counter is rebuilt from `metrics/history.csv` up to the checkpoint epoch. The run manifest records `stopping_reason` and the final
`early_stopping` state when training ends.

Stopping reasons: `EARLY_STOPPING_PATIENCE`, `MAX_EPOCHS_COMPLETED`, `STOP_REQUESTED`, and (for runs stopped from outside after patience
was already exhausted) `EARLY_STOPPING_PATIENCE_EXTERNAL_INTERRUPT`.

## Cooperative stop

Creating a file named `STOP_REQUEST` in a run directory makes a **new-code** process stop after the current epoch's validation and
checkpoint writes (reason `STOP_REQUESTED`). The file is then renamed to `STOP_REQUEST.honored_epochNNN`, never deleted. Processes that
were already running when this was added hold the old trainer in memory and ignore it.

## Interruptions

`train` and `resume` both go through `pipeline.train_guarded`: Ctrl-C / `SIGINT` sets status `interrupted` and keeps `best.pth` and
`latest.pth` (checkpoint writes are atomic: temp file + rename). Before this change `resume` did not do this and left the manifest at
`training`. A run stopped from outside after its patience is exhausted is recorded with `scripts/mark_early_stopped.py`, which refuses
unless patience >= 10 is shown by the history, `best.pth` matches the history's best epoch, and no process still holds the log open.
Status `early_stopped` means "stopped by the rule, not yet finalised"; it has no final evaluation until one is run.

## What is not covered

* Two runs started on 2026-11-04 (EGAFNet/LEVIR+ `run_20261104_080357`, EGENet/SYSU `run_20261104_080729`) were created while the default was still
  *enabled*; their own `config.yaml` snapshots keep it (changing a run's snapshot would break `resume`'s config-hash check). They will stop by the rule;
  nothing was changed for them. Runs terminated earlier keep their recorded status and history untouched.

* Runs that already existed keep the configuration they were created with (`config.yaml` is the run's own snapshot and `resume`
  checks its hash), so older runs are **not** auto-stopped; use `STOP_REQUEST` (new-code processes) or the manual procedure.
* The native-protocol recipes (`configs/training/original_protocols/*.yaml`) keep early stopping **disabled** on purpose: they
  reproduce each model's own recipe.
* Distributed runs: rank 0 decides and broadcasts the flag; this path has no automated test.

## Patience 10 costs accuracy for slow convergers (measured)

Replaying the rule on the recorded validation curves of the runs in `experiments/` (`results/reports/training_convergence_audit.csv`,
columns `replay_*`):

| run | patience-10 stop epoch | F1 at that stop | eventual best F1 (epoch) | F1 lost |
|---|---:|---:|---:|---:|
| EdgeRefNet / DSIFN (val) | 51 | 0.7762 | 0.8207 (158) | 0.0445 |
| EdgeRefNet / LEVIR+ | 39 | 0.7934 | 0.8210 (109) | 0.0276 |
| EgPNet / LEVIR+ | 37 | 0.7769 | 0.7992 (92) | 0.0223 |
| EGENet / LEVIR+ | 47 | 0.7808 | 0.7972 (63) | 0.0164 |
| SAM-Mamba / LEVIR+ | 24 | 0.8457 | 0.8539 (30) | 0.0081 |
| EGAFNet / DSIFN (val) | 103 | 0.9326 | 0.9351 (146) | 0.0025 |
| EGAFNet / SYSU | 31 | 0.8116 | 0.8132 (87) | 0.0016 |
| SAM-Mamba / DSIFN (val) | 92 | 0.9547 | 0.9556 (134) | 0.0008 |

These are *validation* F1 differences within runs that used cosine schedules; a run stopped at epoch 51 would also have had a
different learning-rate history than one run to 158, so the "cost" is indicative, not exact. Models with slow late gains
(EdgeRefNet, EgPNet) are disadvantaged by patience 10; keep the full curves (they are) and report the policy with any comparison.
The four runs that were stopped by hand were beyond patience when stopped (22, 70, 91 and 92 epochs without improvement), and their
best checkpoint is the best of every epoch they trained; whether a later epoch of a longer run would have beaten it is unknown.
