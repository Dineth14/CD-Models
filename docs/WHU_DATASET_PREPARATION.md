# WHU-CD preparation (2026-11-07)

**Verdict: `DATA_PREPARED_SPLIT_UNVERIFIED`.** The official WHU building change-detection imagery was prepared into a 7,620-patch pool of
non-overlapping 256x256 candidates with coordinates and pixel hashes, but the `orbit_v1` 6096/762/762 *assignment* cannot be established, so
WHU stays blocked under `orbit_v1`. No split was invented.

## Source and download
* Official: https://gpcv.whu.edu.cn/data/building_dataset.html -> `Building change detection dataset_add.zip` (not the building *extraction* archives on that page).
  URL `https://gpcv.whu.edu.cn/data/Building%20change%20detection%20dataset_add.zip`, 5,838,920,506 bytes, last modified 2020-12-02, 7,860 files.
* Kaggle mirror `mdrifaturrahman33/whu-cd-datasetunmodified-from-website`, 5,836,493,628 bytes. Its 7,860 files have the **same names, sizes and CRCs** as the official archive
  (the mirror adds no split metadata). The anonymous Kaggle API URL now returns 404 (login needed); the copy on disk is from an earlier session.
* Both archives were downloaded earlier and are kept unmodified in `/marc-projects/hsi/Datasets/_downloads/{whu_official,whu_kaggle}/`. They were **not** downloaded again.
  SHA256: recorded in `/var/tmp/hsi/whu_archives.sha256` (hash of 11.7 GB over NFS; see `results/reports/whu_dataset_verification.json` once present).
* `scripts/datasets/download_whu_cd.sh` re-checks them (central-directory layout check, free space, resumable `curl -C -` with retries, Kaggle fallback, never deletes a partial file).

## Raw structure (official archive)
`1. The two-period image data/{2012,2016}/{splited_images,whole_image}/{train,test}/{image,label}`, `change_label/{train,test}`, shape files.
* Whole images (RGB uint8, LZW GeoTIFF): train 21243x15354, test 11265x15354 (WxH), 2012 and 2016. `change_label`: bool {0,1} (0 unchanged, 1 changed), same size.
* Pre-split tiles: 1260 train + 690 test tiles of **512x512** (a different protocol, see `docs/ORBIT_DATASET_AUDIT.md`).

## Pool construction (`scripts/datasets/extract_whu_cd_whole.py`, `prepare_whu_cd.py`)
Safe extraction of only the whole-image GeoTIFFs and change labels (no absolute paths, no `..`, no symlinks, no overwrite) to host-local `/var/tmp/hsi/whu_raw`
(not copied to shared storage). The 2012 (T1) and 2016 (T2) images and the change label are concatenated horizontally (train|test, 32508x15354), zero-padded to
127x256 by 60x256 and cropped without overlap into **127 columns x 60 rows = 7,620 patches**. 186 patches are padded at the right/bottom edge; 60 straddle the train/test seam.
`results/reports/whu_patch_pool_manifest.csv` lists patch id, row, col, x, y, size, source region, padded flag, change fraction, pixel SHA256 of T1/T2/label. Every
patch has `split = unassigned`. Contact sheet: `results/reports/whu_pool_contact_sheet.png` (T1 | T2 | label; alignment plausible by eye, not a proof).

## What the 7,620 means (hypothesis, not proof)
7620 = ceil(32508/256) x ceil(15354/256), and 6096/762/762 is exactly an 80/10/10 division of it. This strongly suggests the widely used 256-patch version is this grid followed by
a patch-level split, but **which patch went where is not in the archive**.

## Why orbit_v1 is not ready
* The original folder `/marc-projects/hsi/Datasets/WHU-CD` (owner buddhiw, group postgraduate, mode 770) is not readable (account group is `marc` only). Not bypassed.
* The group-readable legacy view `/marc-projects/hsi/CD-Models/generated_dataset_views/whu_cd/legacy_list` lists only names: `{train,val,test}__{index}.png` with consecutive per-split
  indices 0..N-1 (6096/762/762; A, B and label sets identical). Names confirm the counts but encode **no** coordinates, so they cannot map patches to the pool.

## Unblocking (needs no data sharing)
1. The folder owner runs `python scripts/datasets/hash_legacy_whu.py --root /marc-projects/hsi/Datasets/WHU-CD --out whu_legacy_hashes.csv` (writes names and pixel hashes only).
2. `python scripts/datasets/verify_whu_cd.py --pool /var/tmp/hsi/whu_pool --legacy-names /var/tmp/hsi/whu_names --legacy-hashes whu_legacy_hashes.csv`
   matches each legacy patch to exactly one pool patch by hash. A full unique match writes the `orbit_v1` train/val/test manifests with coordinates and yields `READY_ORBIT_V1`;
   partial matches yield `PARTITION_MISMATCH` (the crop/padding/order rule would then need to be investigated, not guessed).
3. Alternatively, grant group read access (see `docs/ACCESS_REQUIREMENTS.md`).
Until then `cdbench` keeps WHU blocked under `orbit_v1`, and no WHU training should be launched.
