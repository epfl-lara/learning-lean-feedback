#!/usr/bin/env bash
# GRPO with cascade predictions as the only training reward, without Lean (paper, Appendix F;
# Table 8, last row). LLMOnlyFeedbackRewardManager (lean_reward_llm_only.py) in cascade mode
# scores every training candidate that passes the deterministic prechecks with the cascade
# of run_hybrid_grpo.sh: EPFL-LARA/lean-one-token-qwen3-8b at threshold 0.5, then
# EPFL-LARA/lean-feedback-qwen3-4b on gate positives. Training starts no Lean pool and
# masks a candidate whose evaluator response is unavailable; validation batches are still
# scored by Lean alone (LEAN_TIMEOUT_VAL).
#
#   MODEL_PATH=<initial 8B prover> bash src/training/grpo/run_cascade_only_grpo.sh [hydra.key=value ...]
#   bash src/training/grpo/run_cascade_only_grpo.sh --print-config [hydra.key=value ...]
#
# The paper's cascade-only run ends after one epoch, at step 170 (run_lean_grpo.sh's
# TOTAL_EPOCHS=1). This script selects the reward manager and execs run_hybrid_grpo.sh,
# which adds the two served evaluator models and execs run_lean_grpo.sh.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

export EXPERIMENT_NAME=${EXPERIMENT_NAME:-cascade-only-grpo}
export REWARD_MANAGER_NAME=${REWARD_MANAGER_NAME:-LLMOnlyFeedbackRewardManager}
export REWARD_MANAGER_PATH=${REWARD_MANAGER_PATH:-${SCRIPT_DIR}/lean_reward_llm_only.py}
export HYBRID_EVAL_MODE=${HYBRID_EVAL_MODE:-cascade}
# The manager refuses an eager Lean pool and the Lean feedback auxiliary: training never
# calls Lean.
export LEAN_EAGER_INIT=0
export LEAN_FEEDBACK_AUX=0

exec "${SCRIPT_DIR}/run_hybrid_grpo.sh" "$@"
