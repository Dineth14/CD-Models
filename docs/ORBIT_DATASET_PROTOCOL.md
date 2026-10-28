# `orbit_v1` dataset protocol

`orbit_v1` is a versioned dataset protocol of the shared `cdbench` infrastructure. It fixes, per dataset, the partitions, the
patch geometry, the evaluation resolution and the reporting split, and is selected with

```
cdbench train --model MODEL --dataset DATASET --protocol orbit_v1 --epochs 200
```

`--protocol orbit_v1` means: *dataset side* = the `configs/datasets/orbit_v1/<dataset>.yaml` protocol, *training side* = the
standardized recipe `configs/training/default_200epochs.yaml` (training protocol label `standardized`, dataset protocol set
`orbit_v1`). Every registered model therefore sees identical data, splits and preprocessing. Other protocols (`standardized`,
`native`) and every historical manifest are untouched.

The reference specification below was supplied by the project owner and is authoritative; it supersedes earlier counts and
split decisions (the 2758/394/789 DSIFN partition, the 3156-tile evaluation, the 80/20 LEVIR re-split and the WHU official-tile
derivation are **not** part of `orbit_v1`).

## 1. Reference specification

| dataset | train | val | test | resolution | notes |
|---|---|---|---|---|---|
| DSIFN-CD | 3,600 pairs | 340 pairs | 48 pairs | network 256x256, native evaluation 512x512 | each of the 48 native 512x512 pairs is resized **directly** to 256x256 (masks nearest). No four-patch tiling, no reconstruction. |
| SYSU-CD | 12,000 pairs | 4,000 pairs | 4,000 pairs | 256x256 | existing standard split; pairing and binary labels preserved; partitions never regenerated |
| WHU-CD | 6,096 patches | 762 patches | 762 patches | 256x256 nonoverlapping | Christchurch (NZ) aerial imagery; original train/val/test assignment preserved; no random re-partition |
| LEVIR-CD+ | 637 source pairs = 10,192 patches | 348 source pairs = 5,568 patches | **none** | 256x256 nonoverlapping, 16 patches / source pair | the 348 pairs are **validation** (checkpoint selection, threshold selection, reporting); no 80/20 re-split, nothing moved, no artificial test set |

## 2. What the protocol implements

| protocol element | implementation |
|---|---|
| versioned manifests | `datasets/manifests/<dataset>/orbit_v1_<...>/{train,val,test}.csv + split_manifest.json + audit.json`. New protocol ids; existing manifests are kept untouched. Raw datasets are never copied or modified (manifests reference files by relative path). |
| deterministic preparation | split membership comes from the dataset's own list files / directories (no RNG anywhere); `scripts/verify_orbit_datasets.py` rebuilds every manifest into a scratch directory and compares the CSV hashes. |
| source identifiers and coordinates | `source_id` (LEVIR-CD+: `train_NNN` from the file name) and `origin_y`, `origin_x` per patch (from the `_yYYYY_xXXXX` suffix; the audit checks distinct multiples of the 256 stride inside the 1024 px source, i.e. nonoverlapping, 16 per source). |
| patch extraction | LEVIR-CD+ and WHU-CD are distributed as 256x256 patches; no re-extraction is performed. The extraction geometry is *verified*, not re-done. |
| masks | nearest-neighbour resizing only; per-row `mask_encoding` (DSIFN-CD mixes uint8 {0,1} PNG and float32 {0,1} TIFF; LEVIR/SYSU use {0,255}); a value outside the declared encoding raises. |
| synchronized transforms | flips / 90-degree rotations are applied identically to T1, T2 and mask (training only). |
| validation / test determinism | no stochastic augmentation outside the training split; the training augmentation is seeded per (seed, epoch, sample index). |
| no independent test | protocols with `has_independent_test: false` (LEVIR-CD+) have a header-only `test.csv`; `ChangeDetectionDataset(…, "test")` raises; the engine skips the test stage and reports the best-checkpoint **validation** result. |
| expected-value enforcement | the audit compares the manifest with the `expected:` block of the config (counts, native sizes, source-pair counts, patches per source, nonoverlapping grid) and fails on any deviation. Matching counts alone never clear a dataset. |

## 3. Preprocessing and normalization (documented, explicitly named)

The reference specification does not fix interpolation, normalization or augmentation parameters. Nothing was invented as "the
published recipe"; the shared loader uses one **standardized configuration**, recorded in `cdbench.data.dataset.PREPROCESSING`:

| setting | value | provenance |
|---|---|---|
| resize | direct whole-image resize to 256x256 when the native size differs (DSIFN-CD 512 -> 256); identity for 256 px patches | required by the specification for DSIFN-CD |
| image interpolation | PIL `BILINEAR` | standardized choice |
| mask interpolation | PIL `NEAREST` | required |
| normalization | ImageNet mean/std (0.485, 0.456, 0.406) / (0.229, 0.224, 0.225) on [0,1] pixels | standardized choice (not specified) |
| training augmentation | horizontal flip p=0.5, vertical flip p=0.5, rot90 k~U{0,1,2,3}, identical on T1/T2/mask | standardized choice; the probabilities are **not** taken from any published recipe |
| validation / test | none | required |

## 4. Training and evaluation flow

* **DSIFN-CD, SYSU-CD, WHU-CD**: train on `train`; validate every epoch; best checkpoint by validation F1; threshold from validation; one final evaluation on the independent `test` partition (`metrics/final_test.json`).
* **LEVIR-CD+**: train on the 10,192 training patches; validate every epoch on the 5,568 validation patches; best checkpoint and threshold selected on that split; the selected checkpoint is re-evaluated once and reported as **validation** (`metrics/final_validation.json`, `summary.json: result_split = "validation"`, `independent_test = false`). No test stage is executed and nothing is written under a test name.
* Metrics (shared evaluator, identical for every model): changed-class precision, recall, F1, IoU, overall accuracy and boundary F1 (`BF1_EUCLID_TOL2_GLOBAL_V1`: 2 px Euclidean tolerance, global aggregation, computed from the final binary semantic mask, never from auxiliary boundary heads). No claim is made that this BF1 equals any historical ORBIT-Mamba BF1; that equivalence has not been verified.
* **Leaderboard**: groups additionally by `result_split`; validation results and independent-test results are never ranked together, and validation tables are headed *"VALIDATION RESULTS: this split also selected checkpoint and threshold; not an independent test"*.

## 5. Dataset-specific rules

* **DSIFN-CD**: partition 3600/340/48 from the dataset's list files. 65 of the 340 validation pairs share T2 and mask bytes with a train pair (documented; the established partition is preserved). The config lists this overlap in `accepted_leakage` with its exact pair, kind and count; a different or larger overlap still fails the audit. Runs on this dataset carry `known_leakage: true`.
* **SYSU-CD**: 12000/4000/4000 from list files; source: see `docs/ORBIT_DATASET_AUDIT.md` (mirror equivalence evidence).
* **LEVIR-CD+**: `train` and `val` of `LEVIR-CD-plus-256-test-as-val` (its own list files); the on-disk `test/` copy is intentionally unused; `levir_plus_v2` (80/20) is *not* an `orbit_v1` member.
* **WHU-CD**: `BLOCKED` (the original folder is unreadable to this account). The config unblocks itself when `…/WHU-CD/train/A` becomes listable; the audit then enforces 6096/762/762 and 256x256, and `scripts/locate_whu_patches.py` recovers the source coordinates (nonoverlap and spatial-separation evidence). Nothing is reconstructed from other sources.

## 6. Commands

```
cdbench datasets list    --protocol orbit_v1
cdbench datasets prepare --protocol orbit_v1 --all          # new manifests only
cdbench datasets audit   --protocol orbit_v1 --all          # full scan, bound to the manifest hash
python scripts/verify_orbit_datasets.py                     # full verification suite -> results/reports/
cdbench train --model <MODEL> --dataset <dsifn|sysu|levir_plus|whu> --protocol orbit_v1 --epochs 200
```
