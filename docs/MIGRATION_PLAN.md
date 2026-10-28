# Migration plan

Principle: **nothing historical moves, changes or disappears.** The legacy checkout is left byte-for-byte in place; the new framework lives in a separate git worktree/branch (`cdbench-restructure`) and references history by verified alias.

| step | action | reversible |
|---|---|---|
| 1 | `migrate_legacy.py --dry-run`: scan (symlinks not followed), classify, SHA-256 every checkpoint / metric / log / source / doc, find duplicates, record git state of all 27 repos | yes (reports only) |
| 2 | `--execute`: directory-level symlinks `results/historical/<model>/<dataset>` -> original dirs (never overwriting) | delete symlink |
| 3 | `--execute`: `git bundle` of legacy history (verified) + SHA-verified snapshot copy of small working-tree sources/configs/docs (<= 2 MiB) in `legacy_archive/` | yes |
| 4 | `--execute`: `git diff` of every dirty upstream clone saved to `legacy_archive/upstream_local_changes/` | yes |
| 5 | `migration_manifest.csv`: one row per entry (original_path, new_path, file_type, size_bytes, sha256, migration_method, verification_status, original_run_id, notes) | - |
| 6 | In the new branch only: tracked legacy files `git mv`-ed to `legacy_archive/git_tracked/` (rename history kept) | `git revert` |
| 7 | `cdbench results index-historical` -> `results/historical/index.csv` | regenerate |

Methods used per file: `directory_alias` (bulk results/predictions/checkpoints, hashed in place), `copy_to_snapshot` (small sources, hash-verified), `indexed_in_place` (everything else, verified present), `symlink_recorded` (318k legacy symlinks, targets recorded; external targets listed).

Safety rules enforced in code: exclusive-create copies (a collision aborts that file, never overwrites), no deletion code path exists in the script, checkpoint cleanup in the engine is limited to `<new run>/checkpoints/latest.pth` under a `.cdbench_run` marker.
