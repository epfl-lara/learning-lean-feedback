#!/usr/bin/env bash
# Encoder stage 2: binary validity fine-tuning of the CPT checkpoint on
# source_code / isValid of EPFL-LARA/lean-compiler-training-corpus (lr 2e-5,
# 8,192-token window keeping the head and tail of long programs, one epoch).
# Effective batch 64 = 32 per device x 2 accumulation steps in one process on
# one GPU. The released result is EPFL-LARA/lean-encoder-modernbert-large.
#
#   bash src/lean_compilation_models/encoder_classifier/run_classifier.sh [train.py args]
#
# Env: CPT_MODEL (default outputs/cpt-modernbert-large, written by run_cpt.sh),
# OUTPUT_DIR (default outputs/lean-encoder-modernbert-large), DATA_DIR
# (default data/; caches the grouped split), RESUME=1 to resume the newest
# checkpoint, LOGGER=wandb to log to Weights & Biases.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CPT_MODEL=${CPT_MODEL:-$REPO_ROOT/outputs/cpt-modernbert-large}
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/lean-encoder-modernbert-large}"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data}"

# The batch arithmetic assumes one process: with several visible GPUs the
# Trainer would use DataParallel and multiply the per-device batch.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ "${CUDA_VISIBLE_DEVICES}" == *,* ]]; then
  echo "run_classifier.sh trains on one GPU; set CUDA_VISIBLE_DEVICES to a single device (got ${CUDA_VISIBLE_DEVICES})." >&2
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

python "$SCRIPT_DIR/train.py" classify \
  --model-name "$CPT_MODEL" \
  --output-dir "$OUTPUT_DIR" \
  --data-dir "$DATA_DIR/lean_compilation_models" \
  --max-length 8192 \
  --per-device-train-batch-size 32 \
  --gradient-accumulation-steps 2 \
  --learning-rate 2e-5 \
  --num-train-epochs 1 \
  --eval-steps 5000 \
  --save-steps 5000 \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
  "$@"
