#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/eval_embodied.sh CHECKPOINT [GPUS] [WORK_DIR]"
  exit 1
fi

CHECKPOINT=$1
GPUS=${2:-1}
WORK_DIR=${3:-work_dirs/embodied_eval}
PORT=${PORT:-29502}

PYTHONPATH="$(pwd)/src:$(pwd)/src/gpocc/Depth-Anything-V2/metric_depth:${PYTHONPATH:-}" \
torchrun --standalone --nproc_per_node="$GPUS" --master_port="$PORT" \
  scripts/train_embodied.py \
  --py-config config/embodied.py \
  --model_config config/mono.py \
  --checkpoint "$CHECKPOINT" \
  --work-dir "$WORK_DIR" \
  --evaluate
