#!/usr/bin/env bash
# Lean-only GRPO of the 8B prover (paper, Section 6; Appendix E, Table 13): every
# candidate's reward comes from its Lean verdict, with a 60 s per-proof timeout.
# run_hybrid_grpo.sh, run_hybrid_classifier_grpo.sh and run_cascade_only_grpo.sh set their
# reward manager and evaluator servers and then exec this script, so all reward conditions
# share the settings below.
#
#   MODEL_PATH=<initial 8B prover> bash src/training/grpo/run_lean_grpo.sh [hydra.key=value ...]
#
# MODEL_PATH is required. The paper starts every run from its in-house 8B prover, supervised
# on correct proofs from the collected datasets (53.8% pass@1 on miniF2F, Table 7). That
# checkpoint is not released; pass your own supervised 8B prover.
#
# Data: split train_filtered_qwen3_8b of formalmathatepfl/rl_data (about 21.8K problems from
# Goedel-LM/RL_dataset_V2 with 0 < p <= 0.75, Appendix E) and its validation split, at the
# revision of the paper's runs. One epoch at 128 prompts per step is about 170 steps.
# grpo.sh runs the trainer from the veRL fork github.com/Lemmy00/verl (branch iclr2027).
#
# Every setting below can be overridden from the environment. Documented variants:
#   Lean-only control with a 13 s per-proof timeout (Table 7, last row):
#         LEAN_TIMEOUT=13 EXPERIMENT_NAME=lean-grpo-13s
#   (LeanRewardManager uses LEAN_TIMEOUT for the validation batches too.)
#   Second seed: DATA_SEED=<n>. The seed of the paper's second hybrid run is not recorded.
#   Continuation of a finished one-epoch run to step 250 (Section 6; Appendix F): relaunch
#   with the same EXPERIMENT_NAME, TOTAL_EPOCHS=2 and the override
#   trainer.total_training_steps=250. verl resumes from the latest checkpoint of the run
#   (trainer.resume_mode=auto), with its optimizer, scheduler and data-loader state. The
#   cosine schedule is rebuilt for 250 steps, so the learning rate resumes at about 35% of
#   its initial value; the paper does not state the schedule of the continued steps.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

: "${MODEL_PATH:?MODEL_PATH is required: the supervised 8B prover GRPO starts from (the in-house prover of the paper is not released)}"
export MODEL_PATH
export FEEDBACK_AUX=${FEEDBACK_AUX:-0}
export LEAN_FEEDBACK_AUX=${LEAN_FEEDBACK_AUX:-0}
export SFT_REPLAY_ENABLED=${SFT_REPLAY_ENABLED:-0}
export THEOREM_STATEMENT_CE_ENABLED=${THEOREM_STATEMENT_CE_ENABLED:-false}
export ACTOR_PACKING=${ACTOR_PACKING:-baseline}
# RL prompts: formalmathatepfl/rl_data at the revision of the paper's runs.
export HF_DATASET=${HF_DATASET:-formalmathatepfl/rl_data}
export HF_DATASET_REVISION=${HF_DATASET_REVISION:-bf88d7c94c37924ae52dc7dee1fd5791300ba29b}
export HF_TRAIN_SPLIT=${HF_TRAIN_SPLIT:-train_filtered_qwen3_8b}
export HF_VAL_SPLIT=${HF_VAL_SPLIT:-validation}
# At most 500 validation problems: the whole validation split (429).
export VAL_MAX_SAMPLES=${VAL_MAX_SAMPLES:-500}
export PREPARE_DATA=${PREPARE_DATA:-1}

export QUESTION_FIELD=${QUESTION_FIELD:-question}
# Split and prompt format are part of the prepared-data cache name.
export DATA_DIR=${DATA_DIR:-${REPO_ROOT}/data}
export TRAIN_FILES=${TRAIN_FILES:-${DATA_DIR}/rl_data/verl_${QUESTION_FIELD}_${HF_TRAIN_SPLIT}.parquet}
export VAL_FILES=${VAL_FILES:-${DATA_DIR}/rl_data/verl_${QUESTION_FIELD}_${HF_VAL_SPLIT}.parquet}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-lean-grpo}

# ---------------------------------------------------------------------------------------
# Reward penalties (Table 13): malformed output (construction) 0.1, improper termination
# 0.15, verification timeout 0.02, output filter (mixed script, the gibberish heuristic) 0.5.
# The repair shaping of lean_reward.py does not apply to a prover that answers once and is
# set explicitly off.
#
# Give-up off: it fires on an unverified response with exactly one closed block, which for
# a prover that answers once is every failure.
export LEAN_GIVE_UP_PENALTY=${LEAN_GIVE_UP_PENALTY:-0.0}
export LEAN_CONSTRUCTION_PENALTY=${LEAN_CONSTRUCTION_PENALTY:-0.1}
export LEAN_GIVE_UP_EXEMPT_ONLY_IF_NOT_EOS=${LEAN_GIVE_UP_EXEMPT_ONLY_IF_NOT_EOS:-true}

# Excess-attempt ramp off.
export LEAN_EXCESS_BLOCKS_PENALTY=${LEAN_EXCESS_BLOCKS_PENALTY:-0.0}

# Improper termination: the response does not stop right after its last ```lean4 block
# (grpo.sh describes the rule).
export LEAN_NO_TERMINATION_PENALTY=${LEAN_NO_TERMINATION_PENALTY:-0.15}
export LEAN_NO_CODE_PENALTY=${LEAN_NO_CODE_PENALTY:-0.0}
export LEAN_TIMEOUT_PENALTY=${LEAN_TIMEOUT_PENALTY:-0.02}
export LEAN_GIBBERISH_PENALTY=${LEAN_GIBBERISH_PENALTY:-0.5}

# Policy gradient on the whole response, the tail after the last closed block included.
export MASK_AFTER_LAST_LEAN_BLOCK=${MASK_AFTER_LAST_LEAN_BLOCK:-False}

# 2,048 prompt tokens, 30,720 response tokens, 32,768 in total (Table 13). MAX_PROMPT_LENGTH
# is a dataset filter, not a reservation.
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-30720}
# ---------------------------------------------------------------------------------------

export MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
export MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-32768}

# Optimisation (Table 13): 128 prompts x 8 rollouts per step, one epoch, learning rate 3e-6
# with 25 warmup updates, KL coefficient 0.01 (low-variance estimator, in the loss; grpo.sh).
export ROLLOUT_N=${ROLLOUT_N:-8}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-128}
export ACTOR_LR=${ACTOR_LR:-3e-6}
export TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
export LR_WARMUP_STEPS=${LR_WARMUP_STEPS:-25}
export KL_LOSS_COEF=${KL_LOSS_COEF:-0.01}
export FEEDBACK_LOSS_LAMBDA=${FEEDBACK_LOSS_LAMBDA:-0.0}
# Rollout sampling: temperature 1.0, top-p 1.0 (untruncated sampling so rollouts match the
# policy distribution used in GRPO updates; Table 13's initial runs used 0.95, selectable
# with ROLLOUT_TOP_P=0.95), tensor parallelism 1.
export ROLLOUT_TOP_P=${ROLLOUT_TOP_P:-1.0}
export TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-1}
export DATA_SEED=${DATA_SEED:-1234}
export NPROC_PER_NODE=${NPROC_PER_NODE:-8}
ROLLOUT_TEMPERATURE=${ROLLOUT_TEMPERATURE:-1.0}
# AdamW (0.9, 0.999), weight decay 0.01, gradient clipping at norm 1.0, cosine decay to 10%
# of the initial rate, PPO clip ratio 0.2, one update epoch per rollout batch (Table 13).
# These equal the fork's defaults; they are passed so the run does not depend on them.
ADAM_BETAS=${ADAM_BETAS:-[0.9,0.999]}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.01}
GRAD_CLIP=${GRAD_CLIP:-1.0}
LR_SCHEDULER_TYPE=${LR_SCHEDULER_TYPE:-cosine}
MIN_LR_RATIO=${MIN_LR_RATIO:-0.1}
CLIP_RATIO=${CLIP_RATIO:-0.2}
PPO_EPOCHS=${PPO_EPOCHS:-1}

export TEST_FREQ=${TEST_FREQ:-25}
export SAVE_FREQ=${SAVE_FREQ:-25}          # keep equal to TEST_FREQ
export MAX_CKPT_TO_KEEP=${MAX_CKPT_TO_KEEP:-4}
# Lean v4.15.0, 64 workers, 60 s per proof (Section 6).
export LEAN_VERSION=${LEAN_VERSION:-v4.15.0}
export LEAN_TIMEOUT=${LEAN_TIMEOUT:-60}
export LEAN_RETRY_ATTEMPTS=${LEAN_RETRY_ATTEMPTS:-2}
export LEAN_NUM_WORKERS=${LEAN_NUM_WORKERS:-64}
export LEAN_REWARD_DUMP_MAX=${LEAN_REWARD_DUMP_MAX:-2000}
export REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS:-1}

# Actor batching (Table 13): baseline is one sequence per GPU micro-batch with dynamic
# batching off. packed fills each micro-batch of the actor update and of the two
# log-probability passes (old policy, reference) by token count instead.
case "${ACTOR_PACKING}" in
    packed)   PACK_DYNAMIC=True;  PACK_TOKEN_BUDGET=32768 ;;
    baseline) PACK_DYNAMIC=False; PACK_TOKEN_BUDGET=16384 ;;
    *) echo "ACTOR_PACKING must be packed or baseline" >&2; exit 2 ;;
esac

exec "${SCRIPT_DIR}/grpo.sh" \
    "actor_rollout_ref.actor.use_dynamic_bsz=${PACK_DYNAMIC}" \
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PACK_TOKEN_BUDGET}" \
    "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${PACK_DYNAMIC}" \
    "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${PACK_DYNAMIC}" \
    "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${PACK_TOKEN_BUDGET}" \
    "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${PACK_TOKEN_BUDGET}" \
    critic.use_dynamic_bsz=False \
    "actor_rollout_ref.rollout.temperature=${ROLLOUT_TEMPERATURE}" \
    "actor_rollout_ref.actor.optim.betas=${ADAM_BETAS}" \
    "actor_rollout_ref.actor.optim.weight_decay=${WEIGHT_DECAY}" \
    "actor_rollout_ref.actor.optim.clip_grad=${GRAD_CLIP}" \
    "actor_rollout_ref.actor.grad_clip=${GRAD_CLIP}" \
    "actor_rollout_ref.actor.optim.lr_scheduler_type=${LR_SCHEDULER_TYPE}" \
    "actor_rollout_ref.actor.optim.min_lr_ratio=${MIN_LR_RATIO}" \
    actor_rollout_ref.actor.policy_loss.loss_mode=vanilla \
    "actor_rollout_ref.actor.clip_ratio=${CLIP_RATIO}" \
    "actor_rollout_ref.actor.clip_ratio_low=${CLIP_RATIO}" \
    "actor_rollout_ref.actor.clip_ratio_high=${CLIP_RATIO}" \
    "actor_rollout_ref.actor.ppo_epochs=${PPO_EPOCHS}" \
    "$@"
