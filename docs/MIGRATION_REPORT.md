# Migration report

Executed 2026-10-27/28 by `scripts/migrate_legacy.py --execute --workers 8` (log: `audit/logs/migrate_execute_20261027_162927.log`).
Plan and rules: `docs/MIGRATION_PLAN.md`. Inventory: `docs/REPOSITORY_INVENTORY.md`, `docs/HISTORICAL_RESULTS_INVENTORY.md`.

## Principle

The migration is **additive**. The legacy checkout `/marc-projects/hsi/CD-Models` is read-only input: nothing in it was moved,
renamed, overwritten or deleted by this work (the tool contains no delete/overwrite path; destinations that already exist abort the
step as a collision). Large artifacts (checkpoints, prediction images, TensorBoard logs) stay where they are and are *indexed*;
`results/historical/` contains directory aliases (symlinks) to them. Symlinks in the legacy tree were recorded, never followed.

## Result

| item | value |
|---|---|
| entries scanned | 709,445 (75.4 GB), 27 nested git repositories, 0 unreadable directories |
| `migration_manifest.csv` rows | 709,445 (columns exactly: `original_path,new_path,file_type,size_bytes,sha256,migration_method,verification_status,original_run_id,notes`) |
| manifest sha256 | `3da2889e905a6987b3edae7a80dce8b2c925e7aa19966bc4e78659c7766c49a3` (235 MB; generated artifact, not committed to git) |
| `verified_in_place` | 406,584 (indexed where they are; size verified) |
| `verified_alias_size` | 302,632 (reachable through directory aliases under `results/historical/`; size verified) |
| `verified_sha256` | 229 (small files copied into `legacy_archive/snapshot/`; sha256 equal to source) |
| **collisions** | **0** |
| **verification failures** | **0** |
| git history | `legacy_archive/CD-Models_20261027_162928.bundle` (1.0 GB), sha256 `65e69782d54e325790d3fc0980290990126eff4f36e6bd4afda943c6cfa527df`, `git bundle verify` OK |
| duplicates | 139 groups / 322 files (reported in `audit/reports/legacy_duplicates_*.json`; nothing de-duplicated or removed) |

| file type | count | bytes |
|---|---|---|
| checkpoint | 439 | 69.2 GB |
| image (predictions, figures, dataset samples) | 377,654 | 5.5 GB |
| symlink (recorded) | 318,344 | 0 |
| result_metric | 9,650 | 103 MB |
| source_or_config | 2,614 | 26 MB |
| log | 234 | 64 MB |
| other / doc / tensorboard | 357 / 134 / 19 | 0.47 GB / 1 MB / 2 MB |

## What went where

* `legacy_archive/git_tracked/` — legacy *tracked* files moved with rename tracking in the cdbench branch (history preserved).
* `legacy_archive/snapshot/` — 229 small untracked but important files (docs, reports) copied and hash-verified.
* `legacy_archive/upstream_local_changes/*.diff` — **21** uncommitted local edits found inside nested upstream clones, saved as diffs so
  they survive a re-clone (e.g. `model_repos__ChangeMamba_*.diff`, `CDMamba_*.diff`, `EGRCNN_*.diff`). They have **not been reviewed**; any that
  an adapter depends on must be turned into a reviewed patch in `third_party/patches/` before the model is called reproducible.
* `results/historical/index.csv` — 79 legacy `(model, dataset)` result directories (45 TEST, 13 VAL, 1 CKPT, 20 LOG/OTHER), values copied verbatim
  from the legacy `metrics_*.json`, each labelled with the legacy protocol it came from. These are **not comparable** with standardized runs and
  never appear in the new leaderboard.

## Retention rule (unchanged)

Checkpoint cleanup applies only to `<run>/checkpoints/latest.pth` of a **new** run (`.cdbench_run` marker present) after best checkpoint, final test and
manifest were verified; it never touches historical runs (test `test_historical_checkpoints_are_never_touched`).

## Not verified / open

* The migration verified sizes (aliases/in-place) and sha256 only for the 229 copied files; it did not re-hash the 69 GB of checkpoints (they were not
  copied, so there is nothing to compare).
* The scan reported 0 unreadable directories inside the legacy tree. Datasets live outside it (`/marc-projects/hsi/Datasets`) and are not migrated; several of their
  directories are unreadable to this account (WHU-CD original, SYSU-CD `val/`, some label folders) — see `docs/DATASETS.md`.

The GitHub branch stores the migration inventory as `migration_manifest.csv.gz`. To produce the original CSV for local inspection, run `gzip -dc migration_manifest.csv.gz > migration_manifest.csv`.
