# third_party

* `sources.lock.yaml` - pinned upstream repositories (URL, exact commit, license, paper, status). Setup clones
  **exactly** these revisions into `sources/` (git-ignored): `python scripts/setup_models.py` (`--offline` seeds from the
  local legacy clones).
* `patches/` - local changes to upstream code, as `git diff` patches listed per source in the lock file. Upstream
  architectures are never silently edited; prefer an adapter.
* The legacy clones carry many uncommitted edits (see `docs/REPOSITORY_INVENTORY.md`); their diffs are archived in
  `legacy_archive/upstream_local_changes/` and must be reviewed before being promoted to patches.
* Licenses: only sources with a LICENSE file are recorded; the rest are `UNVERIFIED` - check before redistributing.
