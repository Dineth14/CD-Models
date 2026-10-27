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
| SYSU-CD | `sysu_12000_4000_4000` | 12000 / 4000 / 4000 (list files) | no source provenance in file names -> only exact-duplicate leakage can be checked. |
| WHU-CD | `whu_6096_762_762` | 6096 / 762 / 762 (**unverified**) | The WHU-CD folder is `drwxrwx--- buddhiw:postgraduate`; the account that built this framework is not in that group, so counts/layout could not be inspected. Counts come from the task specification. |
| LEVIR-CD+ (legacy) | `levir_plus_legacy_test_as_val` | 10192 / 5568 / 5568 | **val == test** (all 5568 patches identical; recorded in the dataset's own `split_protocol_report.json`). Checkpoint and threshold selection see the test set. Literature comparability only; flagged `known_leakage`. |
| LEVIR-CD+ (derived) | `levir_plus_source_split_v1` | derived | official-train source pairs are partitioned **by source id** (seed 42, 10% val) *before* patches are assigned; official test stays held out. Not an official split; not comparable to legacy numbers. The 10% fraction is a free choice. |

Historical CD-Models results use the legacy protocols above (and also `levir_val_as_test`, a swapped variant).
They are never merged with results from other protocols.

## Integrity checks (`cdbench datasets audit`)

Missing files; repeated sample ids; T1/T2/mask size alignment; mask value validity; exact-duplicate image content
across splits (SHA-256 of both dates); source-level leakage via `source_id`. Status `PASS`/`WARN` allow training;
`FAIL` (leakage/corruption) and `BLOCKED` (unreadable files) refuse unless explicitly overridden for documented
leakage. Partial audits (`--sample N`) cannot clear a dataset for training.

## Pointing at data

Defaults are under `/marc-projects/hsi/Datasets/`; override with `CDBENCH_DATA_DSIFN`, `CDBENCH_DATA_WHU`,
`CDBENCH_DATA_SYSU`, `CDBENCH_DATA_LEVIR`.
