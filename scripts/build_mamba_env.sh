#!/usr/bin/env bash
# Build the `cdbench-mamba` env: CUDA-12.4 nvcc (conda) + torch 2.6.0+cu124 + selective-scan kernel + mamba_ssm.
# Restartable (each step skips if already satisfied).  No sudo.  Log: audit/logs/build_mamba_env.log
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT=$PWD
CONDA=${CONDA_EXE:-/marc-home/dinethp/miniforge3/bin/conda}
ENV=cdbench-mamba
PREFIX=$($CONDA info --base)/envs/$ENV
PY=$PREFIX/bin/python
log() { echo "[$(date +%H:%M:%S)] $*"; }

if [ ! -x "$PY" ]; then
  log "creating env $ENV (nvcc 12.4 from nvidia channel)"
  $CONDA env create -y -n $ENV -f environments/cdbench-mamba.yaml
fi
export PATH=$PREFIX/bin:$PATH CUDA_HOME=$PREFIX
log "nvcc: $(nvcc --version | tail -1)"

log "base python deps"
$PY -m pip install -q "numpy<2" scipy pillow pyyaml pandas opencv-python-headless scikit-image tensorboard tqdm einops timm fvcore pytest packaging ninja psutil
$PY -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'avail',torch.cuda.is_available())"

# --- selective_scan (oflex) kernel: built from a COPY of the pinned ChangeMamba sources, legacy tree untouched
SRC=$ROOT/third_party/build/selective_scan_oflex
if ! $PY -c "import torch, selective_scan_cuda_oflex" 2>/dev/null; then
  LEG=${CDBENCH_LEGACY_ROOT:-$ROOT/../CD-Models}/model_repos/ChangeMamba/kernels/selective_scan
  rm -rf "$SRC"; mkdir -p "$SRC"; cp -r "$LEG"/. "$SRC"/; rm -rf "$SRC"/build
  log "building selective_scan_cuda_oflex (sm_70/80/90 gencode; sm_80 cubin runs on sm_89)"
  ( cd "$SRC" && MODE=oflex MAX_JOBS=8 TORCH_CUDA_ARCH_LIST="8.0;8.9" $PY -m pip install --no-build-isolation -v . )
fi
$PY -c "import torch, selective_scan_cuda_oflex; print('selective_scan_cuda_oflex OK')"

# --- mamba_ssm / causal_conv1d (CDMamba): prefer prebuilt wheels, else source build
$PY -m pip install -q --no-build-isolation causal-conv1d==1.5.0.post8 mamba-ssm==2.2.4 || log "mamba_ssm install FAILED (recorded; CDMamba stays ENV_BLOCKED)"
$PY -c "import mamba_ssm;print('mamba_ssm',mamba_ssm.__version__)" || true

$PY -m pip install -q -e "$ROOT" --no-deps
$PY -m pip freeze > environments/locks/cdbench-mamba.freeze.txt
log "DONE"
