# DSIFN-CD: why validation F1 is far above test F1 (SAM-Mamba, EGAFNet)

Question: SAM-Mamba and EGAFNet reach 0.956 / 0.935 validation F1 on DSIFN-CD but only 0.687 / 0.668 on the 48-image test split. Is that a
benchmark inconsistency, or a property of the data and the models? The established `orbit_v1` protocol (3,600 / 340 / 48, whole 512x512
images resized directly to 256x256) was **not** changed. Evidence files: `results/reports/dsifn_gap/` (`data_checks.json`,
`model_checks_egafnet_cpu.json`, `stored_artifact_summary.json`); code: `scripts/dsifn_gap_data_checks.py`, `scripts/dsifn_gap_model_checks.py`.

## Verdict

**Not an evaluation inconsistency.** Every consistency check passed (below). The gap comes mostly from a **distribution shift between the
validation and test splits** plus, to small degrees, documented validation leakage and threshold carry-over. Whether the remainder should be
called "overfitting" cannot be decided from these data: a model fitted to train-like data would lose the same way on a shifted test set.

## Checklist

| item | result |
|---|---|
| dataset identity, split sizes | manifest hash `020c6897...` (protocol `orbit_v1_dsifn_3600_340_48_direct256`); 3,600 / 340 / 48 exactly, as specified |
| native size | all 3,988 images (3,600 + 340 + 48) are natively 512x512 RGB JPEG, so train, val and test are all downsampled by the same factor (no scale mismatch between splits) |
| resize | one function for every split (`resize_pair`: images PIL bilinear, masks nearest). Three val and three test samples were rebuilt by hand and equal the loader's tensors (EGAFNet check) |
| mask encoding | train/val masks are 8-bit PNG, test masks are float TIFF; per-file encoding is recorded and validated (train 3,430 `0_1` + 170 `0_255`; val 323 + 17; test 48 `0_1`); no value outside the declared encoding exists. Test change fraction 0.16992 native / 0.16995 after resize; the pooled counts of both models give 0.169945 exactly |
| normalisation | one path (ImageNet mean/std on [0,1]) for all splits |
| probability processing | sigmoid of the final logits for validation and test; validation F1 is computed at the F1-maximising threshold swept on validation, test at that **stored** threshold |
| threshold selection | reproduced independently: EGAFNet val F1 0.935137 at threshold 0.89, history says 0.935138 at 0.89 |
| metric aggregation | pooled over pixels (micro). The mean of per-image F1 is lower for both splits (val-clean 0.884, test 0.596), so aggregation is not what creates the drop |
| reproduction of the reported test number | EGAFNet on CPU, independent numpy recomputation: F1 0.668307 vs reported 0.668355 (diff 4.8e-5; pixel counts differ by about 0.05%, consistent with GPU vs CPU numerics) |
| same test set as the ORBIT release | test change fraction 0.169945 here vs 0.169879 in the ORBIT-Mamba release's `source_test_metrics.json` for DSIFN-CD (difference 6.6e-5, about 200 of 3.1 M pixels): consistent with the same 48-image set, with a tiny difference (mask resize or counting) that cannot be traced without their code |

## What differs between validation and test

* **Change prevalence**: train 0.353, val 0.325, **test 0.170** (after the protocol's resize). The test split has about half the change.
* **Image statistics** (normalised inputs, per channel): std 0.76-0.81 for train and val, **0.50-0.55 for test**; the means also differ
  (test mean [-0.27, -0.16, -0.02] vs [-0.40, -0.25, -0.12] for train). Test images are lower-contrast and brighter: they look like a different source
  than the train/val pairs. This is a property of the files, not of the preprocessing code (same code, three splits).
* **Empty masks**: train 169 (4.7%), val 17 (5.0%), test 0.
* **Leakage in validation (documented, accepted by the protocol)**: 65 of 340 validation samples have a T2 image and mask byte-identical to a training sample;
  137 validation masks are byte-identical to some training mask. The test split has no overlap with train or validation.

## Where the EGAFNet gap goes (0.9351 validation to 0.6684 test: 0.2668)

| component | size | how it was measured |
|---|---:|---|
| validation leakage | 0.0024 | val F1 on all 340 (0.9351) vs on the 275 non-duplicates (0.9328); the 65 duplicates alone score 0.9464 |
| threshold carried from validation | at most 0.0164 | test F1 at the stored 0.89 threshold 0.6683 vs the best possible threshold on test 0.6847 (0.995). *Diagnostic only: test labels were used; never for selection* |
| remainder: val-to-test difficulty/shift | about 0.248 | what is left; supported by the next rows |

Supporting evidence for the remainder: on test the model's probabilities separate the classes less (mean probability on changed pixels 0.79 vs 0.94 on
validation; on unchanged pixels 0.13 vs 0.04), precision falls from 0.93 to 0.59 and recall from 0.94 to 0.77, and it predicts 22.4% of pixels as
change against a true 17.0% (false-positive heavy). Five of the 48 test images score F1 below 0.3.

## SAM-Mamba (from its stored artifacts; its model was not re-run)

It shows the same pattern: precision 0.960 -> 0.639, recall 0.951 -> 0.742, predicted change 19.7% vs true 17.0%, validation threshold 0.431 carried
over. Per-image test F1 quartiles are nearly the same for the two very different models (SAM-Mamba 0.51 / 0.66 / 0.75; EGAFNet 0.47 / 0.63 / 0.75;
min 0.13 and 0.03), which points to the test images, not the architecture. The leakage and threshold components were **not** measured for SAM-Mamba:
its model needs a GPU and none passed the one-job-per-GPU rule during this task. To run it when a GPU is free (cdbench-mamba environment):

```bash
python scripts/dsifn_gap_model_checks.py --run experiments/foundation/sam_mamba_hiera_base/dsifn/run_20261029_033138 \
    --device cuda:N --duplicate-ids results/reports/dsifn_gap/data_checks.json --out sam_mamba_dsifn_gap.json
```

## A third model finished during the work: EdgeRefNet

EdgeRefNet/DSIFN completed its 200 epochs (best epoch 158, validation F1 0.8207, threshold 0.064) and its final evaluation gives test F1 **0.5622**, a gap of 0.26. Its
errors differ from the other two: precision 0.828 to 0.585 **and** recall 0.814 to 0.541, with 15.7% of pixels predicted as change against a true 17.0% (it
under-predicts instead of over-predicting). So the gap is not specific to one error type or architecture; "false-positive heavy" above applies to SAM-Mamba and EGAFNet
only. Its validation-selected threshold (0.064) is extreme, like EGAFNet's (0.89). Its leakage and threshold components were not measured (model not re-run).

## External consistency

The ORBIT-Mamba release (a different code base and architecture, VMamba-small) records `best_f1 0.9330` (validation, saved in the checkpoint) and a DSIFN-CD
test F1 of **0.7127** (`metrics.json`). That is the same kind of gap, 0.22, on the same 48-image test set. Three independent code bases show it,
which argues against a bug in this repository.

## What this means for use of the numbers

* DSIFN **validation** F1 is not a usable estimate of DSIFN test performance (it is optimistic by 0.2-0.3 here); report DSIFN results on the test split and label validation
  numbers as validation.
* The 48-image test set is small and unusual (lower contrast, half the prevalence): rankings on it can be unstable; keep the per-image F1 and the confusion counts.
* Checkpoint and threshold selection on this validation set are weakly informative for the test set (e.g. a 0.89 threshold on validation does not transfer).
  This was not changed: the protocol forbids changing the dataset protocol, and selecting on test would be wrong.

## Limits of this investigation

One checkpoint was re-run (EGAFNet, on CPU); SAM-Mamba only from stored artifacts. The remainder of the gap is attributed to shift by elimination and by the
supporting statistics, not decomposed further. The cause of the 6.6e-5 difference in test change fraction against the ORBIT release is unknown. Probabilities
used here are kept in scratch (`/var/tmp/hsi/diag`), not in the repository.
