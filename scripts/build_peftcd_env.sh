#!/usr/bin/env bash
# Build the isolated environment for PeftCD (SAM2CD / DINO3CD).  Never touches the cdbench / cdbench-mamba environments.
#
#   bash scripts/build_peftcd_env.sh            # creates $CDBENCH_PEFTCD_PREFIX (default /var/tmp/hsi/envs/cdbench-peftcd) and links it as <conda>/envs/cdbench-peftcd
#
# Upstream recommendation (PeftCD/install_env.sh): torch 2.4.0 + torchvision 0.19.0 + torchaudio 2.4.0 built for CUDA 11.8.  The host driver (580.x, sm_89 GPUs) runs
# cu118 wheels.  Python 3.10 is used instead of upstream's 3.9: the vendored SAM2 code uses PEP 604 annotations.
# The environment is built on LOCAL disk (the conda envs directory is an NFS mount where installs and imports are very slow) and exposed through a symlink, so the
# standard `<conda>/envs/<name>/bin/python` lookup used by cdbench still works.  Local disk = this host only; rebuild on another host with this script.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
CONDA="${CONDA_EXE:-/marc-home/dinethp/miniforge3/bin/conda}"
CONDA_ROOT="$("$CONDA" info --base)"
PREFIX="${CDBENCH_PEFTCD_PREFIX:-/var/tmp/hsi/envs/cdbench-peftcd}"
export CONDA_PKGS_DIRS="${CDBENCH_CONDA_PKGS:-/var/tmp/hsi/conda_pkgs}" PIP_CACHE_DIR="${CDBENCH_PIP_CACHE:-/var/tmp/hsi/pip_cache}"
mkdir -p "$(dirname "$PREFIX")" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR"
[ -e "$PREFIX/bin/python" ] || "$CONDA" create -y -p "$PREFIX" python=3.10 pip
PY="$PREFIX/bin/python"
"$PY" -m pip install --no-input torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu118
"$PY" -m pip install --no-input -r "$HERE/environments/requirements-peftcd.txt"
# mmcv 2.1.0 from source with CPU-only ops.  mmsegmentation 1.2.2 asserts mmcv < 2.2.0 (upstream installs 2.2.0 and edits the assertion), mmcv-lite lacks
# mmcv._ext (mmseg imports mmcv.ops at package import) and OpenMMLab publishes no mmcv 2.1.0 wheel for torch 2.4.  A CPU-ops build satisfies both without
# touching any installed code.  SAM2CD uses only mmseg's FPN neck, so CUDA ops are not needed.
if ! "$PY" -c "import mmcv.ops" 2>/dev/null; then
  "$PY" -m pip install --no-input ninja "setuptools<70" wheel
  WHEELS="${CDBENCH_MMCV_WHEELS:-/var/tmp/hsi/mmcv_build/wheels}"; mkdir -p "$WHEELS"
  CUDA_VISIBLE_DEVICES="" FORCE_CUDA=0 MMCV_WITH_OPS=1 MAX_JOBS="${MAX_JOBS:-16}" PATH="$PREFIX/bin:$PATH" \
    "$PY" -m pip wheel mmcv==2.1.0 --no-deps --no-build-isolation -w "$WHEELS"
  "$PY" -m pip uninstall -y mmcv-lite || true
  "$PY" -m pip install --no-input --no-deps "$WHEELS"/mmcv-2.1.0-*.whl
fi
LINK="$CONDA_ROOT/envs/cdbench-peftcd"
[ -e "$LINK" ] || ln -s "$PREFIX" "$LINK"
"$PY" -m pip freeze > "$HERE/environments/locks/cdbench-peftcd.freeze.txt"
echo "cdbench-peftcd ready: $PREFIX (linked at $LINK)"
