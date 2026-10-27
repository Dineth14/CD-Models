#!/usr/bin/env bash
set -euo pipefail
CONDA=${CONDA_EXE:-$HOME/miniforge3/bin/conda}
"$CONDA" env create -y -f "$(dirname "$0")/../environments/cdbench.yaml"
