#!/usr/bin/env bash
# cdbench setup.  Idempotent and restartable; needs no sudo; never trains, never deletes results.
#   bash scripts/setup.sh [--core] [--models] [--datasets] [--verify] [--all] [--offline] [--dry-run] [--yes]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_BIN="${CONDA_EXE:-}"
for c in "$CONDA_BIN" "$(command -v conda 2>/dev/null || true)" "$HOME/miniforge3/bin/conda" "$HOME/miniconda3/bin/conda" /opt/conda/bin/conda; do
  if [ -n "$c" ] && [ -x "$c" ]; then CONDA_BIN="$c"; break; fi
done
if [ -z "$CONDA_BIN" ] || [ ! -x "$CONDA_BIN" ]; then
  cat >&2 <<MSG
No conda found.  Install Miniforge into your home directory (no sudo):
  curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash Miniforge3-Linux-x86_64.sh -b -p "\$HOME/miniforge3"
then re-run: bash scripts/setup.sh $*
MSG
  exit 1
fi
export CDBENCH_ROOT="$ROOT" CONDA_EXE="$CONDA_BIN"
exec python3 "$ROOT/scripts/_setup.py" "$@"
