#!/usr/bin/env bash
set -euo pipefail

GPUS=${1:-1}
WORK_DIR=${2:-work_dirs/mono}
PORT=${PORT:-29500}

PYTHONPATH="$(pwd)/src:$(pwd)/src/gpocc/Depth-Anything-V2/metric_depth:${PYTHONPATH:-}" \
torchrun --standalone --nproc_per_node="$GPUS" --master_port="$PORT" \
  scripts/train_mono.py \
  --py-config config/mono.py \
  --work-dir "$WORK_DIR"
