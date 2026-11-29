#!/usr/bin/env bash
# Train ChangeFormer on WHU-CD (orbit_v1 protocol, 200-epoch standardized recipe), WARM-STARTED from the legacy epoch-5 weights.
#   scripts/train_changeformer_whu_warmstart.sh GPU_ID        (run inside tmux on a host that has /var/tmp/hsi/datasets/whu staged)
# Warm start = model weights only (strict load).  Optimizer, LR schedule and the epoch counter start fresh (the legacy file has no
# cdbench run metadata); the run's train.log records "warm start: loaded model weights from ...".
set -u
GPU="${1:?usage: $0 GPU_ID}"
LEGACY=/marc-projects/hsi/CD-Models/results/changeformer/whu_cd/checkpoints/best_model.pth
export CDBENCH_DATA_WHU="${CDBENCH_DATA_WHU:-/var/tmp/hsi/datasets/whu}"
[ -r "$CDBENCH_DATA_WHU/train/A" ] || { echo "WHU not staged at $CDBENCH_DATA_WHU on $(hostname)"; exit 2; }
[ -r "$LEGACY" ] || { echo "legacy checkpoint not readable: $LEGACY"; exit 2; }
if pgrep -af "cdbench train --model changeformer --dataset whu" >/dev/null; then echo "a ChangeFormer WHU run is already running on this host"; exit 3; fi
FREE=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)
echo "host=$(hostname) gpu=$GPU free=${FREE}MiB (need ~14000 + margin)"
[ "$FREE" -ge 18000 ] || { echo "not enough free GPU memory"; exit 4; }
cd /marc-projects/hsi/cd-models
exec /marc-home/dinethp/miniforge3/envs/cdbench/bin/cdbench train --model changeformer --dataset whu --protocol orbit_v1 \
  --device "cuda:$GPU" --set "training.init_checkpoint=$LEGACY"
