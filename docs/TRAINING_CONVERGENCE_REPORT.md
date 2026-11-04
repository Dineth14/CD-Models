# Training convergence audit (2026-11-04)

Data: `results/reports/training_convergence_audit.csv` (every run in `experiments/` with a validation history),
`results/reports/early_stopping_actions.csv` (what was done to which process). Server `ada`; the tmux sessions are `MV-0`, `MV-1`, `MV_6-2`
(windows of the `MV` group), `3` and the new `CDQ`. Log timestamps are in IST; `date` on the server is UTC (5.5 h apart).

## Live inventory at the time of the audit

| Model | Dataset | Epoch | Best epoch | Best val F1 | Epochs w/o improvement | Action taken |
|---|---|---:|---:|---:|---:|---|
| SAM-Mamba (resume) | LEVIR+ | 121 | 30 | 0.8539 | 91 | EARLY_STOP_ELIGIBLE: SIGINT to PID 3170634, marked `early_stopped`, evaluated |
| SAM-Mamba | SYSU | 46 | 24 | 0.8127 | 22 | same (PID 1814604) |
| EGENet | LEVIR+ | 155 | 63 | 0.7972 | 92 | same (PID 2027172) |
| EdgeRefNet (resume) | LEVIR+ | 179 | 109 | 0.8210 | 70 | same (PID 1930917) |
| EgPNet | LEVIR+ | 199 | 92 | 0.7992 | 107 | eligible but 1 epoch from 200: left to finish; it completed normally and ran its own final evaluation |
| EdgeRefNet | DSIFN | 191 | 158 | 0.8207 | 33 | eligible but 9 epochs from 200: left running (finishing at the time of writing) |
| EGAFNet | SYSU | 87 | 87 | 0.8132 | 0 | CONTINUE |
| EGENet | DSIFN | 139 | 72 | 0.8139 | 66 | **not controllable from `ada`**: the run's `environment.json` says host `ampere` (shared `/marc-projects`), and no process on `ada` has its log open. Eligible; stop it on `ampere`, then `scripts/mark_early_stopped.py` |
| CD-Lamba | DSIFN | 7 | 7 | 0.9258 | 0 | not running (`interrupted`); resumable |

New runs started during the audit by you: EGAFNet/LEVIR+ and EGENet/SYSU. Their `config.yaml` snapshots have patience 10 enabled (the default at that moment); the
default was afterwards set back to **off** for the main benchmark, and these two runs were left unchanged.

Also complete (not live): EGAFNet/DSIFN (200 epochs, best 146), SAM-Mamba/DSIFN (200 epochs, best 134).

Since the audit: EdgeRefNet/DSIFN finished its 200 epochs (best 158) and its final test F1 is 0.5622 (validation 0.8207); EgPNet/LEVIR+ completed normally.

## Is the plateau real? (technical-fault checks)

Checked from the histories and code, not assumed:

* **Validation F1 / mask encoding / split**: values vary epoch to epoch and across runs; the final evaluation uses the same evaluator and
  the protocol's split sizes (DSIFN test 48, SYSU test 4,000, LEVIR+ validation 5,568; recorded in the evaluation files). No sign of a
  constant or saturated metric. (The CD-Lamba bf16 collapse showed the signature of a fault: F1 identical to four digits for 32 epochs.
  None of the runs above show it.)
* **Learning-rate schedule**: `lr` at the last epoch matches cosine decay for the epoch (e.g. 5e-7 at 191/200, 6e-9 at 199/200, 3.4e-5 at
  121/200 for a run configured for 200). Not decaying prematurely.
* **Training progress**: train loss falls steadily in all runs (e.g. 0.68 to 0.07 for EdgeRefNet/DSIFN), so weights are updating.
* **Validation loss vs F1**: validation loss reaches its minimum well before the best F1 in most runs and then rises 2-6x while F1 at the
  re-tuned threshold keeps moving (EgPNet/LEVIR+: val loss min at epoch 20, best F1 at 92; EGENet/DSIFN: 0.435 at epoch 11 to 1.47). This
  is over-confidence, not a broken pipeline; F1 (threshold-tuned) and loss disagree, so F1 is the monitored metric as specified.
* **Thresholds**: validation-selected thresholds are mostly 0.3-0.45 on LEVIR+ (SAM-Mamba/SYSU 0.19-0.33) but at the extremes elsewhere:
  DSIFN 0.04-0.06 for EdgeRefNet, 0.89-0.93 for EGAFNet, about 0.00 for EGENet, and 0.07 for EGAFNet/SYSU. Such extreme thresholds mean
  the model's probabilities are poorly calibrated on those validation sets; this was noted, not diagnosed as a defect.
* **Not independently checked**: duplicated/leaked samples beyond the dataset audit already enforced by the `orbit_v1` protocol, frozen-parameter
  correctness for each adapter (SAM-Mamba's frozen encoder was verified earlier in this project), and cached-prediction reuse.

Conclusion: for the runs above the plateau after the best epoch is consistent with over-fitting of the training data (training loss falls, validation loss
rises). The very large **DSIFN validation-to-test** gap (SAM-Mamba 0.956 to 0.687, EGAFNet 0.935 to 0.668) was investigated separately in
`DSIFN_VALIDATION_TEST_GAP_REPORT.md`: it is **not** an evaluation inconsistency; it is mostly a distribution shift between the validation and test images, so DSIFN
validation F1 should not be read as test quality.

## Cost of the patience-10 rule

See `docs/EARLY_STOPPING_IMPLEMENTATION.md`: replaying the rule on recorded curves would have cost up to 4.5 F1 points (EdgeRefNet/DSIFN) for
models with slow late gains, and almost nothing for others.
