#!/usr/bin/env bash
# Launcher for scripts/benchmark_gpu2_all_models.py: uses the cdbench environment, never touches other users' processes, bounded wait for an idle GPU.
#   bash scripts/run_gpu2_benchmark.sh [STAGE=all] [MAX_WAIT_MIN=60]
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-all}"; WAIT="${2:-60}"
PY="${CDBENCH_PY:-/marc-home/dinethp/miniforge3/envs/cdbench/bin/python}"
export PYTHONPATH="$PWD/src" CDBENCH_NO_DISPATCH=1
exec "$PY" scripts/benchmark_gpu2_all_models.py --stage "$STAGE" --gpu 2 --wait-for-idle --max-wait-minutes "$WAIT"
