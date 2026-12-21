#!/usr/bin/env bash
# Hybrid-reward GRPO with the cascade (paper, Section 6; Appendix E): the Lean-only run of
# run_lean_grpo.sh (same policy, data, shaping and schedule) with the reward phase replaced
# by the race implemented in lean_reward_hybrid.py:
#
#   1. generation ends and the rollout engine sleeps;
#   2. the cascade (EPFL-LARA/lean-one-token-qwen3-8b as the gate at threshold 0.5, then
#      EPFL-LARA/lean-feedback-qwen3-4b on gate positives; both served by vLLM on the same
#      GPUs) scores every candidate, 128 per GPU, while the 64-worker Lean pool checks the
#      same candidates with a 60 s per-proof timeout;
#   3. when the evaluator has scored its last candidate, queued Lean checks are dropped and
#      running ones are cancelled;
#   4. a candidate with a Lean verdict keeps it, a deterministic precheck failure stays
#      negative, and every other candidate takes the cascade's prediction.
#
# Validation batches are scored by Lean alone (LEAN_TIMEOUT_VAL). This script only sets the
# variables run_lean_grpo.sh and grpo.sh read, adds the Hydra overrides of the two served
# models, and execs run_lean_grpo.sh, so the conditions differ only in the reward.
#
#   MODEL_PATH=<initial 8B prover> bash src/training/grpo/run_hybrid_grpo.sh [hydra.key=value ...]
#   bash src/training/grpo/run_hybrid_grpo.sh --print-config [hydra.key=value ...]
#
# Second seed and the continuation to step 250 (Appendix F): see run_lean_grpo.sh.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

export EXPERIMENT_NAME=${EXPERIMENT_NAME:-hybrid-grpo}

# The reward manager class grpo.sh hands to verl.
export REWARD_MANAGER_NAME=${REWARD_MANAGER_NAME:-HybridCascadeRewardManager}
export REWARD_MANAGER_PATH=${REWARD_MANAGER_PATH:-${SCRIPT_DIR}/lean_reward_hybrid.py}

# --- Lean budget for the race ------------------------------------------------------------
# 60 s per proof, the timeout of the Lean-only run (Section 6), and one attempt: evaluator
# completion cancels the checks that are still running.
export LEAN_TIMEOUT=${LEAN_TIMEOUT:-60}
export LEAN_RETRY_ATTEMPTS=${LEAN_RETRY_ATTEMPTS:-1}
# Validation is Lean-only at the Lean-only run's budget, so held-out numbers compare across
# conditions.
export LEAN_TIMEOUT_VAL=${LEAN_TIMEOUT_VAL:-60}
export LEAN_RETRY_ATTEMPTS_VAL=${LEAN_RETRY_ATTEMPTS_VAL:-2}

# --- Evaluator ----------------------------------------------------------------------------
# cascade (gate, then feedback on gate positives), feedback (the 4B model alone) or gate
# (the one-token classifier alone).
export HYBRID_EVAL_MODE=${HYBRID_EVAL_MODE:-cascade}
export HYBRID_GATE_THRESHOLD=${HYBRID_GATE_THRESHOLD:-0.5}
# evaluator: cut the Lean queue when the evaluator finishes (the race). none: Lean runs its
# whole queue and the evaluator fills only timeouts and infrastructure failures (an
# ablation).
export HYBRID_LEAN_CUTOFF=${HYBRID_LEAN_CUTOFF:-evaluator}
# cancel: stop running Lean checks at the cutoff. drain: let them finish.
export HYBRID_LEAN_STOP=${HYBRID_LEAN_STOP:-cancel}
# Seconds the Lean queue keeps starting new work after the evaluator finished.
export HYBRID_LEAN_GRACE_S=${HYBRID_LEAN_GRACE_S:-0}
# clean = the model's Lean with its own feedback blocks stripped, comments kept, as in the
# paper's GRPO replay. execution = the same with maxHeartbeats applied.
export HYBRID_EVAL_SOURCE=${HYBRID_EVAL_SOURCE:-clean}
# A priced Lean timeout (-LEAN_TIMEOUT_PENALTY) is replaced by the evaluator's verdict.
export HYBRID_FILL_TIMEOUTS=${HYBRID_FILL_TIMEOUTS:-1}
# Also score validation rows with the evaluator, only to log its agreement with the Lean
# labels (hybrid/eval_accuracy on val). Never changes a validation reward.
export HYBRID_VAL_EVALUATE=${HYBRID_VAL_EVALUATE:-1}
# Textual theorem-statement check on evaluator-filled positives: off logs the mismatch
# rate only (hybrid_statement_text_match), reject scores a mismatch as invalid.
export HYBRID_STATEMENT_GUARD=${HYBRID_STATEMENT_GUARD:-off}
export HYBRID_EVAL_MAX_INFLIGHT=${HYBRID_EVAL_MAX_INFLIGHT:-512}
# The cutoff is per reward-loop worker chunk; one worker means one cutoff for the batch.
export REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS:-1}

GATE_MODEL_PATH=${GATE_MODEL_PATH:-EPFL-LARA/lean-one-token-qwen3-8b}
FEEDBACK_MODEL_PATH=${FEEDBACK_MODEL_PATH:-EPFL-LARA/lean-feedback-qwen3-4b}
for _model in "${GATE_MODEL_PATH}" "${FEEDBACK_MODEL_PATH}"; do
    # Hugging Face repo IDs are resolved by the serving engine at launch. Only
    # explicit local paths can be checked here without downloading anything.
    if [[ "${_model}" == /* || "${_model}" == ./* || "${_model}" == ../* || -d "${_model}" ]]; then
      if [[ ! -f "${_model}/config.json" ]]; then
        echo "FATAL: evaluator checkpoint not found: ${_model}" >&2
        exit 1
      fi
    fi
done

# --- Served-model memory -------------------------------------------------------------------
# Fractions of each GPU, checked by vLLM against the memory free when the engine starts. The
# fork builds these engines after the rollout engine has gone to sleep, so what is resident
# then is the FSDP actor, not the rollout KV cache. Both engines sleep (weights to host RAM,
# KV cache freed) outside the reward phase, so they take no GPU memory from generation or the
# update; host RAM holds their weights meanwhile (about 16 + 8 GiB per GPU).
# Each fraction must hold the model's bf16 weights, the KV cache of one 32,768-token sequence
# (4.5 GiB for either model) and vLLM's workspace. For the 8B gate that is over 20 GiB, more
# than 0.20 of an 80 GB GPU: raise HYBRID_GATE_GPU_UTIL on such GPUs.
HYBRID_GATE_GPU_UTIL=${HYBRID_GATE_GPU_UTIL:-0.20}
HYBRID_FEEDBACK_GPU_UTIL=${HYBRID_FEEDBACK_GPU_UTIL:-0.25}
# Concurrent sequences per engine. The gate is one forward pass per candidate and is
# prefill-bound.
HYBRID_FEEDBACK_MAX_NUM_SEQS=${HYBRID_FEEDBACK_MAX_NUM_SEQS:-96}
HYBRID_GATE_MAX_NUM_SEQS=${HYBRID_GATE_MAX_NUM_SEQS:-16}
# n-gram (prompt-lookup) speculative decoding for the feedback model, whose output mostly
# copies its input (Appendix E: greedy decoding with speculative acceleration). 0 disables.
HYBRID_NGRAM_SPEC=${HYBRID_NGRAM_SPEC:-8}
# CUDA graphs on the feedback engine stay off (enforce_eager=True, verl's reward-model
# default).
HYBRID_FEEDBACK_ENFORCE_EAGER=${HYBRID_FEEDBACK_ENFORCE_EAGER:-True}

RM_ARGS=(
    reward.reward_model.enable=True
    reward.reward_model.enable_resource_pool=False
    reward.reward_model.routing_policy=round_robin
    # PRIMARY = the feedback generator (the generation-heavy stage).
    reward.reward_model.model_path="${FEEDBACK_MODEL_PATH}"
    reward.reward_model.rollout.name=vllm
    reward.reward_model.rollout.dtype=bfloat16
    reward.reward_model.rollout.load_format=auto
    reward.reward_model.rollout.tensor_model_parallel_size=1
    reward.reward_model.rollout.gpu_memory_utilization="${HYBRID_FEEDBACK_GPU_UTIL}"
    reward.reward_model.rollout.max_model_len=32768
    reward.reward_model.rollout.prompt_length=16384
    reward.reward_model.rollout.response_length=16384
    reward.reward_model.rollout.max_num_seqs="${HYBRID_FEEDBACK_MAX_NUM_SEQS}"
    reward.reward_model.rollout.max_num_batched_tokens=32768
    reward.reward_model.rollout.enable_prefix_caching=True
    reward.reward_model.rollout.enforce_eager="${HYBRID_FEEDBACK_ENFORCE_EAGER}"
    reward.reward_model.rollout.free_cache_engine=True
    reward.reward_model.rollout.skip_tokenizer_init=False
    # EXTRA = the one-token gate. Its rollout block is merged over the primary's, so it
    # inherits everything above and only states what differs.
    +reward.reward_model.extra_models.gate.model_path="${GATE_MODEL_PATH}"
    +reward.reward_model.extra_models.gate.rollout.gpu_memory_utilization="${HYBRID_GATE_GPU_UTIL}"
    +reward.reward_model.extra_models.gate.rollout.max_num_seqs="${HYBRID_GATE_MAX_NUM_SEQS}"
    +reward.reward_model.extra_models.gate.rollout.prompt_length=32000
    +reward.reward_model.extra_models.gate.rollout.response_length=8
    +reward.reward_model.extra_models.gate.rollout.enforce_eager=True
    +reward.reward_model.extra_models.gate.rollout.logprobs_mode=raw_logprobs
)
if [[ "${HYBRID_NGRAM_SPEC}" != "0" ]]; then
    RM_ARGS+=(
        +reward.reward_model.rollout.engine_kwargs.vllm.speculative_config.method=ngram
        +reward.reward_model.rollout.engine_kwargs.vllm.speculative_config.num_speculative_tokens="${HYBRID_NGRAM_SPEC}"
        +reward.reward_model.rollout.engine_kwargs.vllm.speculative_config.prompt_lookup_max=8
        +reward.reward_model.rollout.engine_kwargs.vllm.speculative_config.prompt_lookup_min=2
        # The gate generates one token; speculation would be pure overhead there.
        +reward.reward_model.extra_models.gate.rollout.engine_kwargs.vllm.speculative_config=null
    )
fi

# Inspect this wrapper without entering grpo.sh, preparing data, starting Ray,
# touching Lean, or loading either model.
if [[ "${1:-}" == "--print-config" ]]; then
    shift
    printf '%s\n' "${RM_ARGS[@]}" "$@"
    exit 0
fi

echo "hybrid arm: mode=${HYBRID_EVAL_MODE} cutoff=${HYBRID_LEAN_CUTOFF} lean=${LEAN_TIMEOUT}s x${LEAN_RETRY_ATTEMPTS}" \
     "gate=${GATE_MODEL_PATH} feedback=${FEEDBACK_MODEL_PATH}" >&2

exec "${SCRIPT_DIR}/run_lean_grpo.sh" "${RM_ARGS[@]}" "$@"
