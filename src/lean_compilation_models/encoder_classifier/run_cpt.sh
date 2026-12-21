#!/usr/bin/env bash
# Encoder stage 1: masked-token continued pretraining of ModernBERT-large on
# EPFL-LARA/lean-world-model-cpt (30% masking, 8,192 tokens, lr 3e-5, one
# epoch). Effective batch 32 = 8 per device x 4 accumulation steps in one
# process on one GPU.
#
#   bash src/lean_compilation_models/encoder_classifier/run_cpt.sh [train.py args]
#
# Env: OUTPUT_DIR (default outputs/cpt-modernbert-large), DATA_DIR (default
# data/), RESUME=1 to resume the newest checkpoint, LOGGER=wandb to log to
# Weights & Biases (entity and project from WANDB_ENTITY / WANDB_PROJECT).
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/cpt-modernbert-large}"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data}"

# The batch arithmetic assumes one process: with several visible GPUs the
# Trainer would use DataParallel and multiply the per-device batch.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ "${CUDA_VISIBLE_DEVICES}" == *,* ]]; then
  echo "run_cpt.sh trains on one GPU; set CUDA_VISIBLE_DEVICES to a single device (got ${CUDA_VISIBLE_DEVICES})." >&2
  exit 2
fi
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}

EXTRA_ARGS=()
if [[ ${RESUME:-0} == 1 ]]; then
  EXTRA_ARGS+=(--resume)
fi
case "${LOGGER:-none}" in
  none) ;;
  wandb) EXTRA_ARGS+=(--report-to wandb) ;;
  *)
    echo "LOGGER must be none or wandb, got: ${LOGGER}" >&2
    exit 2
    ;;
esac

python "$SCRIPT_DIR/train.py" cpt \
  --model-name answerdotai/ModernBERT-large \
  --output-dir "$OUTPUT_DIR" \
  --data-dir "$DATA_DIR/lean_compilation_models" \
  --max-length 8192 \
  --per-device-train-batch-size 8 \
  --gradient-accumulation-steps 4 \
  --learning-rate 3e-5 \
  --num-train-epochs 1 \
  --eval-steps 1000 \
  --save-steps 1000 \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
  "$@"
