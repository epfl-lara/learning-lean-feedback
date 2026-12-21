#!/usr/bin/env bash
# Hybrid-reward GRPO with one verdict classifier as the evaluator (paper, Appendix F;
# Table 8, rows 2 and 3): the race of run_hybrid_grpo.sh, with HybridClassifierRewardManager
# (lean_reward_classifiers.py) and a single served classifier in place of the cascade.
#
#   CLASSIFIER=one-token   EPFL-LARA/lean-one-token-qwen3-8b at its calibrated threshold 0.86,
#                          32,768-token context (the default)
#   CLASSIFIER=modernbert  EPFL-LARA/lean-encoder-modernbert-large at threshold 0.5, with its
#                          trained 8,192-token head/tail window, served by vLLM's pooling runner
#
#   CLASSIFIER=one-token MODEL_PATH=<initial 8B prover> bash src/training/grpo/run_hybrid_classifier_grpo.sh [hydra.key=value ...]
#   CLASSIFIER=modernbert bash src/training/grpo/run_hybrid_classifier_grpo.sh --print-config
#
# Lean: 64 workers, 60 s per proof and one attempt during training; validation is Lean-only
# at 60 s with two attempts. Everything else comes from run_lean_grpo.sh, which this script
# execs. Continuation to step 250 (Appendix F): see run_lean_grpo.sh.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

CLASSIFIER=${CLASSIFIER:-one-token}
case "${CLASSIFIER}" in
    one-token)
        export HYBRID_CLASSIFIER_FAMILY=qwen
        EVALUATOR_MODEL_PATH=${EVALUATOR_MODEL_PATH:-EPFL-LARA/lean-one-token-qwen3-8b}
        export HYBRID_GATE_THRESHOLD=${HYBRID_GATE_THRESHOLD:-0.86}
        export HYBRID_EVAL_CONTEXT_TOKENS=${HYBRID_EVAL_CONTEXT_TOKENS:-32768}
        HYBRID_CLASSIFIER_GPU_UTIL=${HYBRID_CLASSIFIER_GPU_UTIL:-0.40}
        ;;
    modernbert)
        export HYBRID_CLASSIFIER_FAMILY=modernbert
        EVALUATOR_MODEL_PATH=${EVALUATOR_MODEL_PATH:-EPFL-LARA/lean-encoder-modernbert-large}
        export HYBRID_GATE_THRESHOLD=${HYBRID_GATE_THRESHOLD:-0.5}
        # The reward manager accepts only the model's trained window.
        export HYBRID_EVAL_CONTEXT_TOKENS=8192
        HYBRID_CLASSIFIER_GPU_UTIL=${HYBRID_CLASSIFIER_GPU_UTIL:-0.15}
        ;;
    *) echo "CLASSIFIER must be one-token or modernbert" >&2; exit 2 ;;
esac
if [[ "${EVALUATOR_MODEL_PATH}" == /* || "${EVALUATOR_MODEL_PATH}" == ./* || "${EVALUATOR_MODEL_PATH}" == ../* || -d "${EVALUATOR_MODEL_PATH}" ]]; then
    if [[ ! -f "${EVALUATOR_MODEL_PATH}/config.json" ]]; then
        echo "FATAL: evaluator checkpoint not found: ${EVALUATOR_MODEL_PATH}" >&2
        exit 1
    fi
fi

export EXPERIMENT_NAME=${EXPERIMENT_NAME:-hybrid-${CLASSIFIER}-grpo}
export REWARD_MANAGER_NAME=${REWARD_MANAGER_NAME:-HybridClassifierRewardManager}
export REWARD_MANAGER_PATH=${REWARD_MANAGER_PATH:-${SCRIPT_DIR}/lean_reward_classifiers.py}
# The cutoff is per reward-loop worker chunk; one worker means one cutoff for the batch.
export REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS:-1}
# The classifier is the primary served reward model and is read as the gate; the manager
# checks that HYBRID_GATE_MODEL_NAME is that model.
export HYBRID_EVAL_MODE=gate
export HYBRID_GATE_MODEL_NAME="${EVALUATOR_MODEL_PATH}"
export HYBRID_LEAN_CUTOFF=${HYBRID_LEAN_CUTOFF:-evaluator}
export HYBRID_LEAN_STOP=${HYBRID_LEAN_STOP:-cancel}
export HYBRID_LEAN_GRACE_S=${HYBRID_LEAN_GRACE_S:-0}
export HYBRID_EVAL_SOURCE=${HYBRID_EVAL_SOURCE:-clean}
export HYBRID_FILL_TIMEOUTS=${HYBRID_FILL_TIMEOUTS:-1}
export HYBRID_VAL_EVALUATE=${HYBRID_VAL_EVALUATE:-1}
export HYBRID_STATEMENT_GUARD=${HYBRID_STATEMENT_GUARD:-off}
export HYBRID_EVAL_MAX_INFLIGHT=${HYBRID_EVAL_MAX_INFLIGHT:-512}
export LEAN_TIMEOUT=${LEAN_TIMEOUT:-60}
export LEAN_RETRY_ATTEMPTS=${LEAN_RETRY_ATTEMPTS:-1}
export LEAN_TIMEOUT_VAL=${LEAN_TIMEOUT_VAL:-60}
export LEAN_RETRY_ATTEMPTS_VAL=${LEAN_RETRY_ATTEMPTS_VAL:-2}
export LEAN_NUM_WORKERS=${LEAN_NUM_WORKERS:-64}
# Policy engine on 8 x H100 80GB GPUs, which it shares with the classifier engine: memory
# fraction 0.56, an 8,192-token prefill budget and at most 128 sequences per engine.
export GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.56}
export MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-8192}
POLICY_MAX_NUM_SEQS=${POLICY_MAX_NUM_SEQS:-128}

RM_ARGS=(
    "actor_rollout_ref.rollout.max_num_seqs=${POLICY_MAX_NUM_SEQS}"
    reward.reward_model.enable=True
    reward.reward_model.enable_resource_pool=False
    reward.reward_model.extra_models={}
    reward.reward_model.routing_policy=round_robin
    reward.reward_model.model_path="${EVALUATOR_MODEL_PATH}"
    reward.reward_model.rollout.name=vllm
    reward.reward_model.rollout.dtype=bfloat16
    reward.reward_model.rollout.tensor_model_parallel_size=1
    reward.reward_model.rollout.gpu_memory_utilization="${HYBRID_CLASSIFIER_GPU_UTIL}"
    reward.reward_model.rollout.max_model_len="${HYBRID_EVAL_CONTEXT_TOKENS}"
    reward.reward_model.rollout.prompt_length="$((HYBRID_EVAL_CONTEXT_TOKENS-8))"
    reward.reward_model.rollout.response_length=8
    reward.reward_model.rollout.max_num_seqs=16
    reward.reward_model.rollout.max_num_batched_tokens=8192
    reward.reward_model.rollout.enforce_eager=True
    reward.reward_model.rollout.free_cache_engine=True
    reward.reward_model.rollout.skip_tokenizer_init=False
    +reward.reward_model.rollout.logprobs_mode=raw_logprobs
)
if [[ "${HYBRID_CLASSIFIER_FAMILY}" == modernbert ]]; then
    RM_ARGS+=(
        reward.reward_model.rollout.enable_prefix_caching=False
        reward.reward_model.rollout.enable_chunked_prefill=False
        +reward.reward_model.rollout.engine_kwargs.vllm.runner=pooling
        +reward.reward_model.rollout.engine_kwargs.vllm.hf_overrides.head_dtype=model
    )
else
    RM_ARGS+=(reward.reward_model.rollout.enable_prefix_caching=True)
fi

# Inspect this wrapper without entering grpo.sh, preparing data, starting Ray,
# touching Lean, or loading any model.
if [[ "${1:-}" == "--print-config" ]]; then
    shift
    printf '%s\n' "${RM_ARGS[@]}" "$@"
    exit 0
fi

echo "hybrid ${CLASSIFIER}: evaluator=${EVALUATOR_MODEL_PATH} threshold=${HYBRID_GATE_THRESHOLD}" \
     "lean=${LEAN_TIMEOUT}s x${LEAN_RETRY_ATTEMPTS} cutoff=${HYBRID_LEAN_CUTOFF}/${HYBRID_LEAN_STOP}; validation=Lean-only" >&2

exec "${SCRIPT_DIR}/run_lean_grpo.sh" "${RM_ARGS[@]}" "$@"
