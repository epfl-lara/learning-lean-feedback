#!/usr/bin/env bash
# Run one LLaMA-Factory stage (Qwen CPT or evaluator SFT) with torchrun over the visible GPUs:
#
#   bash src/training/train.sh <config.yaml> [key=value ...]
#
# Configs, in training order:
#   src/training/cpt/cpt_qwen3_8b.yaml                                           CPT, Qwen3-8B-Base
#   src/lean_compilation_models/qwen_one_token/train_one_token_qwen3_8b.yaml      one-token SFT
#   src/training/cpt/cpt_qwen3_4b.yaml                                           CPT, Qwen3-4B-Base
#   src/lean_compilation_models/feedback_generator/train_feedback_qwen3_4b.yaml   feedback SFT
# Each header lists its data and starting checkpoint. key=value pairs override config
# entries, e.g. max_samples=512 max_steps=1 for a smoke test.
#
# Needs the LLaMA-Factory fork (neat_packing on transformers 4.57.3) with the DeepSpeed and
# Liger Kernel versions it pins, and FlashAttention-2:
#   pip install "llamafactory @ git+https://github.com/epfl-lara/LlamaFactory@360b8f1c7aa883e2a83b5b85d5f55579502e8558" \
#     "deepspeed<=0.18.4" "liger-kernel==0.6.4"
#   pip install flash-attn --no-build-isolation
# src/training/ds_z2_config.json is examples/deepspeed/ds_z2_config.json from that commit
# (Apache-2.0).
#
# The script runs from the repository root, so the relative paths in the configs
# (dataset_dir, deepspeed, output_dir, earlier-stage checkpoints under outputs/, data/)
# resolve there.
#
# Environment:
#   NPROC_PER_NODE  processes per node; llamafactory-cli defaults it to the number of visible
#                   GPUs. The paper's effective batch of 8 is 8 GPUs x 1 sequence x 1
#                   accumulation step; on fewer GPUs raise gradient_accumulation_steps to match.
#   LOGGER          none (default: console and <output_dir>/trainer_log.jsonl) or wandb
#                   (reads your own WANDB_ENTITY and WANDB_PROJECT).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="${1:-}"

if [[ -z "${CONFIG}" ]]; then
  echo "Usage: bash src/training/train.sh <config.yaml> [key=value ...]" >&2
  exit 2
fi

if [[ ! -f "${CONFIG}" ]]; then
  echo "Config file not found: ${CONFIG}" >&2
  exit 2
fi

if ! command -v llamafactory-cli >/dev/null 2>&1; then
  echo "llamafactory-cli not found; install github.com/epfl-lara/LlamaFactory@360b8f1c" >&2
  exit 2
fi

shift
CONFIG="$(cd "$(dirname "${CONFIG}")" && pwd)/$(basename "${CONFIG}")"

case "${LOGGER:-none}" in
  none) ;;
  wandb) set -- report_to=wandb "$@" ;;
  *)
    echo "LOGGER must be none or wandb, got: ${LOGGER}" >&2
    exit 2
    ;;
esac

export FORCE_TORCHRUN="${FORCE_TORCHRUN:-1}"

cd "${REPO_ROOT}"
# llamafactory-cli splits its arguments on spaces when it starts torchrun, so pass configs
# inside the repository by their repository-relative path.
exec llamafactory-cli train "${CONFIG#"${REPO_ROOT}/"}" "$@"
