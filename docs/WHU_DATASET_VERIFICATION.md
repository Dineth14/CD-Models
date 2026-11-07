# WHU-CD verification (2026-11-07)

Machine-readable: `results/reports/whu_dataset_verification.json`, `whu_dataset_inventory.csv`, `whu_training_readiness.csv`. Run: `python scripts/datasets/verify_whu_cd.py --pool /var/tmp/hsi/whu_pool --legacy-names /var/tmp/hsi/whu_names`.

| Item | Result |
|---|---|
| Official and Kaggle archives | both present; identical 7,860 files (names, sizes, CRCs) |
| Archive SHA256 | being computed (11.7 GB over NFS); stored in `/var/tmp/hsi/whu_archives.sha256` |
| Whole images | RGB uint8, train 21243x15354, test 11265x15354, 2012/2016; labels bool {0,1} |
| Pool | 7620 patches, 256x256, non-overlapping, coordinates + pixel hashes |
| Contact sheet | T1/T2/label plausible (large new roofs with all-changed labels; small building polygons align); visual only |
| Legacy names | 6096/762/762, consistent across A/B/label, no coordinates |
| Original folder | not readable; not bypassed |
| DataLoader pass over orbit_v1 | **not run**: no orbit_v1 sample set exists (no verified assignment) |
| `cdbench datasets audit --dataset whu` | still blocked (unchanged config); this is intended |

**Verdict: `DATA_PREPARED_SPLIT_UNVERIFIED`.** Training readiness for every model on WHU `orbit_v1`: not ready (`whu_training_readiness.csv`); no WHU checkpoints exist for any model.
See `docs/WHU_DATASET_PREPARATION.md` for the hash-matching route that would turn this into `READY_ORBIT_V1` without sharing any pixels.
