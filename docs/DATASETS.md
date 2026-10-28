# Datasets

All datasets are read in place; nothing is copied or re-split. `cdbench datasets prepare` writes immutable
manifest sets to `datasets/manifests/<dataset>/<protocol_id>/` (`train.csv`, `val.csv`, `test.csv`,
`split_manifest.json`); `cdbench datasets audit` writes `audit.json` bound to the manifest hash.

Sample contract (identical for every dataset): `image_t1 [3,H,W]` float32 (ImageNet mean/std), `image_t2`,
`mask [1,H,W]` in {0,1}, `sample_id`, `metadata`. Masks on disk (0/255 or 0/1, PNG or float TIFF) are converted
explicitly; a value outside the encoding declared per split raises. Masks use nearest-neighbour resizing; both
dates and the mask get the same flips / 90-degree rotations (train only; val/test are never augmented).

## Protocols (`dataset protocol id`) and known differences

| dataset | protocol id | train / val / test | notes |
|---|---|---|---|
| DSIFN-CD | `dsifn_3600_340_48_resize256` | 3600 / 340 / 48 (list files) | native 512x512 images; train/val masks 0/255 PNG, **test masks float32 0/1 TIFF**; whole images resized to 256. Other DSIFN distributions (256 patches, other counts) are different protocols. |
| SYSU-CD | `sysu_hf_mirror_12000_4000_4000` | 12000 / 4000 / 4000 (list files written for the mirror) | Hugging Face mirror (ericyu), extracted to `Datasets/SYSU-CD-hf` (A/B/label counts match the lists). It is NOT the original distribution: provenance of the mirror's split is not independently verified. Audit WARN, 0 problems. No source ids in file names -> only exact-duplicate leakage can be checked. The older `sysu_12000_4000_4000` config pointed at the unreadable original folder. |
| WHU-CD (official, derived val) | `whu_official_1260_val20_690_512to256` | 1008 / 252 / 690 | Built from the official zip (identical to the Kaggle upload) by `scripts/prepare_whu_official.py`: 512 px tiles (resized to 256), 2012 = T1, 2016 = T2; change labels cropped from the official whole-area rasters. Tile grid proven by exact pixel equality (row-major, edge tiles end-aligned; 108/108 train and 90/90 test checked tiles). Val = seeded 20% of the 1260 train tiles (no official val; spatially correlated with train; audit WARN, 0 problems). |
| WHU-CD (legacy) | `whu_legacy` (`whu_6096_762_762`) | 6096 / 762 / 762 (**unverified**) | Original folder is `drwxrwx--- buddhiw:postgraduate`, unreadable to this account; counts come from the task specification. Not comparable with the official-tile protocol. |
| LEVIR-CD+ (legacy) | `levir_plus_legacy_test_as_val` | 10192 / 5568 / 5568 | **val == test** (all 5568 patches identical; recorded in the dataset's own `split_protocol_report.json`). Checkpoint and threshold selection see the test set. Literature comparability only; flagged `known_leakage`. |
| LEVIR-CD+ (derived) | `levir_plus_source_split_v1_val20_dedup` | derived | official-train source pairs are partitioned **by source id** (seed 42, 20% val, chosen by the user), then val patches whose T1 or T2 bytes duplicate a train patch are moved to train (user decision) *before* patches are assigned; official test stays held out. Not an official split; not comparable to legacy numbers. |

Historical CD-Models results use the legacy protocols above (and also `levir_val_as_test`, a swapped variant).
They are never merged with results from other protocols.

## `orbit_v1` (versioned protocol; use `--protocol orbit_v1`)

`orbit_v1` fixes the dataset side of a benchmark run (partitions, patch geometry, evaluation resolution, reporting split) for all
four datasets; training uses the standardized 200-epoch recipe. Full specification: [ORBIT_DATASET_PROTOCOL.md](ORBIT_DATASET_PROTOCOL.md);
audit and verification evidence: [ORBIT_DATASET_AUDIT.md](ORBIT_DATASET_AUDIT.md), [ORBIT_DATASET_VERIFICATION.md](ORBIT_DATASET_VERIFICATION.md).

| dataset | orbit_v1 protocol id | train / val / test | reported on |
|---|---|---|---|
| DSIFN-CD | `orbit_v1_dsifn_3600_340_48_direct256` | 3600 / 340 / 48 (native 512 -> direct 256, no tiling) | test |
| SYSU-CD | `orbit_v1_sysu_12000_4000_4000` | 12000 / 4000 / 4000 | test |
| WHU-CD | `orbit_v1_whu_6096_762_762` | 6096 / 762 / 762 (**BLOCKED**: original folder unreadable) | test |
| LEVIR-CD+ | `orbit_v1_levir_plus_637_348_val_only` | 10192 / 5568 / **none** | **validation** (never labelled test) |

The protocols listed above in the table (`dsifn_3600_340_48_resize256`, `sysu_hf_mirror_...`, `whu_official_1260_val20_...`,
`levir_plus_*`) remain available and unchanged for historical comparison; they are not `orbit_v1` and their results are never
ranked together with `orbit_v1` results.

## Integrity checks (`cdbench datasets audit`)

Missing files; repeated sample ids; T1/T2/mask size alignment; mask value validity; exact-duplicate image content
across splits (SHA-256 of both dates); source-level leakage via `source_id`. Status `PASS`/`WARN` allow training;
`FAIL` (leakage/corruption) and `BLOCKED` (unreadable files) refuse unless explicitly overridden for documented
leakage. Partial audits (`--sample N`) cannot clear a dataset for training.

## Pointing at data

Defaults are under `/marc-projects/hsi/Datasets/`; override with `CDBENCH_DATA_DSIFN`, `CDBENCH_DATA_WHU`,
`CDBENCH_DATA_SYSU`, `CDBENCH_DATA_LEVIR`.
