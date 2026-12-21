#!/usr/bin/env bash
# GRPO training of a Lean prover with verl. run_feedback_grpo.sh (world-model provers) and
# run_classic_grpo.sh (standard prover) call this script; every setting is an environment
# variable, and the arguments are appended to the trainer's Hydra overrides.
#
#   bash src/training/grpo/grpo.sh [hydra.key=value ...]
#
# Defaults are the GRPO settings of "Formal Theorem Proving with Lean World Models"
# (ICLR 2027): Equation 1 and Appendix B, Tables 10 and 11. The launchers set the values
# that are specific to one run.
#
# Steps: prepare the RL prompts (prepare_rl_data.py), tokenise the SFT replay pool when
# replay is on (prepare_sft_replay.py), check the Lean headers of the prompts
# (check_lean_header_contract.py), then run `python3 -m verl.trainer.main_ppo` from the veRL
# fork github.com/Lemmy00/verl (branch iclr2027). VERL_ROOT, if set, is a checkout of the
# fork and goes first on PYTHONPATH; otherwise the installed verl package is used. src/ is
# always on PYTHONPATH, because the fork imports training.grpo.lean_construction.
#
# Outputs go to RUN_ROOT (default: runs/<EXPERIMENT_NAME> in the repository): checkpoints,
# rollouts, validation generations, reward samples and metrics.jsonl.
#
# LOGGER=none (default) logs to the console and to ${RUN_ROOT}/metrics.jsonl. LOGGER=wandb
# adds Weights & Biases, with your own WANDB_ENTITY and WANDB_PROJECT. Any other value is
# passed to trainer.logger unchanged (a Hydra list such as '["console","file"]').
#
# GRPO_DRY_RUN=1 prints the trainer's environment and command, then exits before data
# preparation, Ray or any GPU work.
set -euo pipefail
set -x

# ---------------------------------------------------------------------------
# Configurable via environment variables
# ---------------------------------------------------------------------------
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_SRC=$(realpath "${SCRIPT_DIR}/../..")
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
DATA_DIR=${DATA_DIR:-${REPO_ROOT}/data}
VERL_ROOT=${VERL_ROOT:-}
GRPO_DRY_RUN=${GRPO_DRY_RUN:-0}

if [[ -n "${VERL_ROOT}" && ! -f "${VERL_ROOT}/verl/__init__.py" ]]; then
    echo "verl source not found: ${VERL_ROOT}" >&2
    exit 2
fi

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
NNODES=${NNODES:-1}

FEEDBACK_AUX=${FEEDBACK_AUX:-0}
if [[ "${FEEDBACK_AUX}" == "1" || "${FEEDBACK_AUX}" == "true" || "${FEEDBACK_AUX}" == "True" ]]; then
    FEEDBACK_AUX_BOOL=true
    DEFAULT_ACTOR_LR=3e-6
    DEFAULT_KL_LOSS_COEF=0.1
    DEFAULT_FEEDBACK_LOSS_LAMBDA=0.1
    DEFAULT_TEST_FREQ=25
    DEFAULT_QUESTION_FIELD=question_feedback
    DEFAULT_TRAIN_FILES=${DATA_DIR}/rl_data/verl_feedback_train.parquet
    DEFAULT_VAL_FILES=${DATA_DIR}/rl_data/verl_feedback_val.parquet
    # data.truncation=error stops the run at the first prompt longer than
    # MAX_PROMPT_LENGTH, so such prompts are dropped when the dataset is loaded.
    DEFAULT_FILTER_OVERLONG_PROMPTS=True
    DEFAULT_THEOREM_STATEMENT_CE_ENABLED=false
    # SFT replay pool (used only when SFT_REPLAY_ENABLED=1): direct and repair examples with
    # world-model targets, i.e. proofs annotated with feedback blocks in the format this
    # policy writes at rollout time.
    DEFAULT_SFT_REPLAY_DATASET=formalmathatepfl/feedback_data_training
    DEFAULT_SFT_REPLAY_SPLIT=sft_replay_feedback
    # Self-distilled world-model SFT checkpoint (WM8). The Lean reward scores the proof with
    # its feedback stripped; Lean's own feedback is used only for the auxiliary loss.
    MODEL_PATH=${MODEL_PATH:-formalmathatepfl/qwen3-sft-feedback-with-proof-repair-rl}
else
    FEEDBACK_AUX_BOOL=false
    DEFAULT_ACTOR_LR=3e-6
    DEFAULT_KL_LOSS_COEF=0.1
    DEFAULT_FEEDBACK_LOSS_LAMBDA=1.0
    DEFAULT_TEST_FREQ=25
    DEFAULT_QUESTION_FIELD=question
    DEFAULT_TRAIN_FILES=${DATA_DIR}/rl_data/verl_train.parquet
    DEFAULT_VAL_FILES=${DATA_DIR}/rl_data/verl_val.parquet
    # data.truncation=error stops the run at the first prompt longer than
    # MAX_PROMPT_LENGTH, so such prompts are dropped when the dataset is loaded.
    DEFAULT_FILTER_OVERLONG_PROMPTS=True
    DEFAULT_THEOREM_STATEMENT_CE_ENABLED=false
    # SFT replay pool (used only when SFT_REPLAY_ENABLED=1). The standard prover's targets
    # carry no feedback blocks, so it replays its own SFT data, not the feedback pool.
    DEFAULT_SFT_REPLAY_DATASET=formalmathatepfl/sft_classic
    DEFAULT_SFT_REPLAY_SPLIT=sft_replay_classic
    # No default: the standard prover's self-distillation SFT checkpoint
    # (src/training/sft/self_distill_s8.yaml produces the one for S8).
    MODEL_PATH=${MODEL_PATH:-}
fi
if [[ -z "${MODEL_PATH}" ]]; then
    echo "MODEL_PATH is required: the self-distillation SFT checkpoint GRPO starts from." >&2
    exit 2
fi

# The launchers read the RL prompts from formalmathatepfl/rl_data (HF_DATASET, optionally
# pinned to a commit with HF_DATASET_REVISION); its held-out split is 'validation'.
# RAW_TRAIN_FILES/RAW_VAL_FILES are an offline fallback used only when HF_DATASET is empty:
# local parquet files with the same columns. A missing file stops the launch.
RAW_TRAIN_FILES=${RAW_TRAIN_FILES:-${DATA_DIR}/rl_data/train.parquet}
RAW_VAL_FILES=${RAW_VAL_FILES:-${DATA_DIR}/rl_data/test.parquet}
HF_DATASET=${HF_DATASET:-}
HF_TRAIN_SPLIT=${HF_TRAIN_SPLIT:-train}
HF_VAL_SPLIT=${HF_VAL_SPLIT:-validation}
TRAIN_FILES=${TRAIN_FILES:-${DEFAULT_TRAIN_FILES}}
VAL_FILES=${VAL_FILES:-${DEFAULT_VAL_FILES}}
QUESTION_FIELD=${QUESTION_FIELD:-${DEFAULT_QUESTION_FIELD}}

# Sequence lengths (Table 11): 2,048 prompt tokens, 30,720 response tokens, 32,768 in total.
# Generation ends on the model's own EOS token. vLLM allows each request
# min(MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH, MAX_MODEL_LEN) - actual_prompt new tokens,
# and verl keeps the first MAX_RESPONSE_LENGTH of them.
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-30720}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-32768}

# GRPO group size: how many responses to sample per prompt (Table 11: 8).
ROLLOUT_N=${ROLLOUT_N:-8}

# --- GPU capability probe -------------------------------------------------------------
# Queried once. The output is captured whole rather than piped to `head`: under
# `set -o pipefail` a SIGPIPE in nvidia-smi would stop the launcher. Empty when nvidia-smi
# is unavailable, and every consumer then falls back to a conservative value.
_smi_out=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null || true)
GPU_TOTAL_MIB=${_smi_out%%$'\n'*}
GPU_TOTAL_MIB=${GPU_TOTAL_MIB//[[:space:]]/}
[[ "${GPU_TOTAL_MIB}" =~ ^[0-9]+$ ]] || GPU_TOTAL_MIB=""
unset _smi_out

# Prompts per rollout batch and per PPO minibatch (Table 11: 128 prompts x 8 responses).
# On the feedback arm the auxiliary feedback rows are appended to the batch, so a rollout
# batch spans more than one minibatch and takes more than one optimizer step.
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-128}
# Validation problems per evaluation (Table 11: at most 500). Keep this well below
# LEAN_MAX_CONTEXT_CACHE_ENTRIES: the Lean context cache refuses new entries once full.
VAL_MAX_SAMPLES=${VAL_MAX_SAMPLES:-500}
FILTER_OVERLONG_PROMPTS=${FILTER_OVERLONG_PROMPTS:-${DEFAULT_FILTER_OVERLONG_PROMPTS}}

# vLLM tensor parallelism.
TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-1}
# Training sampling (Table 11): temperature 1.0 (verl's default, not overridden) and
# top-p 0.95.
ROLLOUT_TOP_P=${ROLLOUT_TOP_P:-0.95}

# Weight-sync bucket for the actor -> vLLM update. The default 2048 MB is smaller than
# Qwen3's fp32 embedding matrix (about 2.4 GB for its 152k vocabulary), and the first
# weight sync fails with it. The config key is
# rollout.checkpoint_engine.update_weights_bucket_megabytes.
WEIGHT_SYNC_BUCKET_MB=${WEIGHT_SYNC_BUCKET_MB:-8192}

# Validation sampling (Table 11): temperature 0.3, top-p 0.95, one response per problem.
# Set explicitly because verl's validation defaults are greedy.
VAL_TEMPERATURE=${VAL_TEMPERATURE:-0.3}
# Sampled validation; VAL_DO_SAMPLE=false gives greedy validation.
VAL_DO_SAMPLE=${VAL_DO_SAMPLE:-true}
VAL_TOP_P=${VAL_TOP_P:-0.95}
VAL_N=${VAL_N:-1}

# Fixed data seed so the shuffle and the val subsample are reproducible across relaunches
# (Table 11: 1234).
DATA_SEED=${DATA_SEED:-1234}
# Fraction of each GPU vLLM may claim for weights and KV cache. verl loads the FSDP actor
# before vLLM starts, so vLLM checks this fraction against the memory still free, not
# against the card size. It is therefore derived from a fixed reserve (the resident actor,
# the WEIGHT_SYNC_BUCKET_MB buffer and some slack) rather than set per card: a 35 GiB
# reserve gives 0.75 on an H200 (141 GB). The result is floored to two decimals and clamped
# to [0.50, 0.90]; without a readable nvidia-smi it is 0.75. An explicit
# GPU_MEMORY_UTILIZATION always wins. Recalibrate the reserve if the actor's per-GPU
# footprint changes (another model size, shard count or WEIGHT_SYNC_BUCKET_MB); an
# over-allocation fails as an out-of-memory error during a step.
GPU_MEMORY_RESERVE_GIB=${GPU_MEMORY_RESERVE_GIB:-35}
if [[ -z "${GPU_MEMORY_UTILIZATION:-}" ]]; then
    if [[ -n "${GPU_TOTAL_MIB}" ]]; then
        # floor to 2dp and clamp: under 0.50 something is badly wrong, over 0.90 no card
        # leaves room for the fixed overhead.
        GPU_MEMORY_UTILIZATION=$(awk -v t="${GPU_TOTAL_MIB}" -v r="${GPU_MEMORY_RESERVE_GIB}" \
            'BEGIN{u=1-(r*1024)/t; u=int(u*100)/100; if(u<0.50)u=0.50; if(u>0.90)u=0.90; printf "%.2f", u}')
        _gpu_util_reason="${GPU_TOTAL_MIB} MiB/GPU minus a ${GPU_MEMORY_RESERVE_GIB} GiB reserve"
    else
        GPU_MEMORY_UTILIZATION=0.75
        _gpu_util_reason="nvidia-smi unreadable; conservative default"
    fi
    echo "GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION} (${_gpu_util_reason})" >&2
    unset _gpu_util_reason
fi

# trainer.project_name, and the W&B project when LOGGER=wandb.
PROJECT_NAME=${PROJECT_NAME:-${WANDB_PROJECT:-rl-runs}}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-feedback-grpo}
RUN_ROOT=${RUN_ROOT:-${REPO_ROOT}/runs/${EXPERIMENT_NAME}}
DEFAULT_LOCAL_DIR=${DEFAULT_LOCAL_DIR:-${RUN_ROOT}/checkpoints}
ROLLOUT_DATA_DIR=${ROLLOUT_DATA_DIR:-${RUN_ROOT}/rollouts}
VALIDATION_DATA_DIR=${VALIDATION_DATA_DIR:-${RUN_ROOT}/validation_generations}
SAVE_FREQ=${SAVE_FREQ:-50}
# Validation every 25 training steps (Table 11).
TEST_FREQ=${TEST_FREQ:-${DEFAULT_TEST_FREQ}}
# Two epochs (Table 11). This also sets total_training_steps, the horizon of verl's default
# cosine learning-rate schedule.
TOTAL_EPOCHS=${TOTAL_EPOCHS:-2}
MAX_CKPT_TO_KEEP=${MAX_CKPT_TO_KEEP:-4}
# Learning rate 3e-6 with 25 warmup steps (Table 11).
ACTOR_LR=${ACTOR_LR:-${DEFAULT_ACTOR_LR}}
# Absolute warmup steps. -1 means "use the ratio", and the ratio defaults to 0.0 -- i.e. no
# warmup at all. Absolute steps also keep the warmup independent of the run length.
LR_WARMUP_STEPS=${LR_WARMUP_STEPS:-25}
# KL coefficient beta (Table 11: 0.1, low-variance estimator, a separate loss term).
KL_LOSS_COEF=${KL_LOSS_COEF:-${DEFAULT_KL_LOSS_COEF}}

# The SFT run used LlamaFactory's "empty" template: raw prompt text followed
# directly by generated proof text. Keep GRPO on that same prompt distribution.
# actor_rollout_ref.model.custom_chat_template patches the tokenizers of the workers and
# the rollout agent loop; +data.apply_chat_template_kwargs.chat_template also passes the
# template to the driver-side calls that read the data config (such as the overlong-prompt
# filter). The leading '+' is required: data.apply_chat_template_kwargs is an empty dict in
# the schema, and Hydra's struct mode rejects a new key without it. A question rendered
# with this template is exactly the question text, trailing newline included, with no BOS
# token or role markers.
EMPTY_CHAT_TEMPLATE=${EMPTY_CHAT_TEMPLATE:-'{% for message in messages %}{% if message["role"] == "user" %}{{ message["content"] }}{% endif %}{% endfor %}'}

# Lean verification settings, passed through to LeanRewardManager (Table 11: Lean v4.15.0,
# 60 s per candidate, 800,000 heartbeats).
LEAN_NUM_WORKERS=${LEAN_NUM_WORKERS:-64}
LEAN_TIMEOUT=${LEAN_TIMEOUT:-60}
LEAN_RETRY_ATTEMPTS=${LEAN_RETRY_ATTEMPTS:-2}
LEAN_RETRY_SLEEP=${LEAN_RETRY_SLEEP:-1.0}
LEAN_REPLAY_TIMEOUT=${LEAN_REPLAY_TIMEOUT:-120}
LEAN_VERSION=${LEAN_VERSION:-v4.15.0}
LEAN_FEEDBACK_AUX=${LEAN_FEEDBACK_AUX:-${FEEDBACK_AUX_BOOL}}
case "${LEAN_FEEDBACK_AUX,,}" in
    1|true|yes|y|on) LEAN_FEEDBACK_AUX_BOOL=true ;;
    *)               LEAN_FEEDBACK_AUX_BOOL=false ;;
esac
# Header cache: adaptive reuses a warmed environment per import header and keeps the
# problem's own context when a candidate omits a helper declaration the problem defines.
# off with LEAN_INCREMENTAL_OPTIMIZATION (which then warms the primary header) is a lighter
# profile for standalone code.
LEAN_HEADER_CACHE_MODE=${LEAN_HEADER_CACHE_MODE:-adaptive}
LEAN_INCREMENTAL_OPTIMIZATION=${LEAN_INCREMENTAL_OPTIMIZATION:-1}
case "${LEAN_INCREMENTAL_OPTIMIZATION,,}" in
    1|true|yes|y|on) LEAN_INCREMENTAL_OPTIMIZATION_BOOL=true ;;
    *)               LEAN_INCREMENTAL_OPTIMIZATION_BOOL=false ;;
esac
if [[ "${LEAN_HEADER_CACHE_MODE,,}" == "off" && "${LEAN_INCREMENTAL_OPTIMIZATION_BOOL}" == "true" ]]; then
    DEFAULT_LEAN_WARM_PRIMARY_HEADER=1
else
    DEFAULT_LEAN_WARM_PRIMARY_HEADER=0
fi
LEAN_WARM_PRIMARY_HEADER=${LEAN_WARM_PRIMARY_HEADER:-${DEFAULT_LEAN_WARM_PRIMARY_HEADER}}
LEAN_PRIMARY_IMPORTS=${LEAN_PRIMARY_IMPORTS:-Mathlib,Aesop}
LEAN_ENFORCE_TRAIN_HEADER=${LEAN_ENFORCE_TRAIN_HEADER:-1}
LEAN_PARALLEL_ELABORATION=${LEAN_PARALLEL_ELABORATION:-0}
LEAN_MAX_TOTAL_MEMORY=${LEAN_MAX_TOTAL_MEMORY:-0.9}
LEAN_MAX_PROCESS_MEMORY=${LEAN_MAX_PROCESS_MEMORY:-0.85}
LEAN_MEMORY_HARD_LIMIT_MB=${LEAN_MEMORY_HARD_LIMIT_MB:-16384}
LEAN_MAX_HEADER_CACHE_ENTRIES=${LEAN_MAX_HEADER_CACHE_ENTRIES:-64}
# Must be at least LEAN_MAX_DATA_CONTEXTS below, which is what the pre-flight
# contract check enforces on the data. When this cache fills it REFUSES new contexts
# rather than evicting, so a smaller value silently stops building expected-context
# environments after the first N problems -- and candidates that legitimately omit a
# problem-owned helper then fail to compile and are scored as the policy's fault.
LEAN_MAX_CONTEXT_CACHE_ENTRIES=${LEAN_MAX_CONTEXT_CACHE_ENTRIES:-4096}
LEAN_MAX_PROBLEM_CACHE_ENTRIES=${LEAN_MAX_PROBLEM_CACHE_ENTRIES:-16384}
LEAN_MAX_SIGNATURE_CACHE_ENTRIES=${LEAN_MAX_SIGNATURE_CACHE_ENTRIES:-8192}
LEAN_CACHE_FAILURE_TTL=${LEAN_CACHE_FAILURE_TTL:-60}
LEAN_MAX_DATA_HEADERS=${LEAN_MAX_DATA_HEADERS:-64}
LEAN_MAX_DATA_CONTEXTS=${LEAN_MAX_DATA_CONTEXTS:-4096}
LEAN_EXECUTOR_WORKERS=${LEAN_EXECUTOR_WORKERS:-${LEAN_NUM_WORKERS}}
LEAN_EAGER_INIT=${LEAN_EAGER_INIT:-1}
LEAN_STRIP_COMMENTS=${LEAN_STRIP_COMMENTS:-1}
LEAN_MAX_HEARTBEATS=${LEAN_MAX_HEARTBEATS:-800000}
LEAN_MAX_VERIFY_CHARS=${LEAN_MAX_VERIFY_CHARS:-0}

# --- Reward (Equation 1; Table 11) --------------------------------------------------------
# 1 for a verified proof and 0 for an ordinary failure, minus the candidate-timeout penalty
# and, for unsuccessful responses only, the construction penalty. Nontermination is 0. The
# other shaping terms below are implemented in lean_reward.py and are 0 (off) by default.
#
# Candidate timeout (0.02): a candidate whose Lean check exceeds LEAN_TIMEOUT gets no
# verdict, stays in its GRPO group and pays this penalty (Appendix D.3). A failure of the
# verification infrastructure is dropped from its group instead. 0 disables it.
LEAN_TIMEOUT_PENALTY=${LEAN_TIMEOUT_PENALTY:-0.02}
# A response with no Lean code. With the construction penalty on, such a response pays the
# construction penalty instead (an unusable code block), never both.
LEAN_NO_CODE_PENALTY=${LEAN_NO_CODE_PENALTY:-0.0}
# Nontermination (0). When nonzero it is charged to every response, verified included, that
# does not stop right after its last ```lean4 block: the last token must be a stop token, a
# block must have closed, and at most LEAN_MAX_TRAILING_WS whitespace characters may follow
# it.
LEAN_NO_TERMINATION_PENALTY=${LEAN_NO_TERMINATION_PENALTY:-0.0}
# Excess attempts, charged as a ramp (0 disables it):
#
#   penalty = min(CAP, PER_BLOCK * max(0, attempt_blocks - LEAN_MAX_CLOSED_BLOCKS))
#
# LEAN_EXCESS_BLOCKS_PENALTY is the PER-BLOCK increment. attempt_blocks counts closed blocks
# plus every abandoned ```lean4 opener except one left open at the very end of the response
# (a response cut off inside its last attempt already fails termination).
LEAN_EXCESS_BLOCKS_PENALTY=${LEAN_EXCESS_BLOCKS_PENALTY:-0.00}
# The ramp's ceiling. The reward manager refuses to start if CAP +
# LEAN_NO_TERMINATION_PENALTY >= 1.0, so a verified proof always outscores a failure
# under these two terms.
LEAN_EXCESS_BLOCKS_PENALTY_CAP=${LEAN_EXCESS_BLOCKS_PENALTY_CAP:-0.4}
# Read only by the fork's self-distillation (SDPO) loss mode, which these runs do not use:
# the smallest total reward with which a rollout may serve as a teacher. It is the midpoint
# between the best unverified score (0.0) and the worst verified one
# (1.0 - LEAN_NO_TERMINATION_PENALTY - LEAN_EXCESS_BLOCKS_PENALTY_CAP).
SDPO_SUCCESS_REWARD_THRESHOLD=${SDPO_SUCCESS_REWARD_THRESHOLD:-$(python3 -c "print(repr((1.0 - ${LEAN_NO_TERMINATION_PENALTY} - ${LEAN_EXCESS_BLOCKS_PENALTY_CAP}) / 2.0))")}
# The count a response must EXCEED, so 3 prices the 4th closed block and beyond.
LEAN_MAX_CLOSED_BLOCKS=${LEAN_MAX_CLOSED_BLOCKS:-3}
# Give-up (0): when nonzero, charged to an unverified response that stops after exactly one
# closed block with Lean code; never to a verified response or to one that produced no Lean
# code. A response that pays the construction penalty pays no give-up penalty.
LEAN_GIVE_UP_PENALTY=${LEAN_GIVE_UP_PENALTY:-0.0}
# Construction violations (0.2): missing or altered declaration, changed context, an
# admission, unauthorized axiom or other escape hatch, an unusable code block, or an exact
# repeated candidate (lean_construction.py). Charged only to unsuccessful responses.
LEAN_CONSTRUCTION_PENALTY=${LEAN_CONSTRUCTION_PENALTY:-0.2}
# A response that ends inside an unclosed ```lean4 block is exempt from the give-up penalty;
# with true, only if it did not stop on EOS.
LEAN_GIVE_UP_EXEMPT_ONLY_IF_NOT_EOS=${LEAN_GIVE_UP_EXEMPT_ONLY_IF_NOT_EOS:-true}
# Mixed-script penalty (0): when nonzero, a flat charge, verified responses included, for at
# least 30 characters of CJK, Hangul, Kana, Cyrillic, Arabic, Hebrew, Devanagari or Thai
# anywhere in the response (the gibberish heuristic of Appendix D.2, which is logged as a
# metric either way).
LEAN_GIBBERISH_PENALTY=${LEAN_GIBBERISH_PENALTY:-0.0}
# How much whitespace may follow the last closing fence and the rollout still count as
# having stopped AT its proof (condition 3 of strict termination). 3 is the width of the
# shapes the SFT format produces ("```", "```\n", "```\n\n") plus a character of slack;
# 0 tolerates nothing after the fence. Over the bound the row is simply not terminated.
LEAN_MAX_TRAILING_WS=${LEAN_MAX_TRAILING_WS:-3}
# loss_agg_mode=seq-mean-token-mean (Table 11: sequence mean of token means) gives every
# response the same weight whatever its length. With one response per micro-batch it is
# identical to token-mean; the two differ once a micro-batch holds several sequences
# (use_dynamic_bsz, or ppo_micro_batch_size_per_gpu above 1).
#
# Lower bound on the GRPO group std (Table 11: (1 - 1e-6)/sqrt(8)). 1/sqrt(ROLLOUT_N) is
# the smallest std a 0/1-reward group with any correctness variance can have, so flooring
# just below it never touches a group that has a real success signal; it only stops the
# denominator collapsing in groups whose sole variance is a penalty. Set to 0 to disable.
# The 1.0 is lean_code_utils.MIN_REWARD_GAP (= 1.0 - RENAMED_DECLARATION_REWARD), the
# smallest gap between two distinct successful outcomes. Kept as a literal so the
# launcher never has to import project code; tests/test_grpo_adv_std_floor.py asserts
# the two stay in step.
GRPO_ADV_STD_FLOOR=${GRPO_ADV_STD_FLOOR:-$(python3 -c "import math; print(repr(1.0 * (1.0 - 1e-6) / math.sqrt(${ROLLOUT_N})))")}
# True stops the policy-gradient mask one token past the end of the last closed ```lean4
# block, so the tail after it gets no gradient. False (default) keeps the whole response in
# the policy-gradient loss. Rows with no closed block are never truncated.
MASK_AFTER_LAST_LEAN_BLOCK=${MASK_AFTER_LAST_LEAN_BLOCK:-False}
# Refund LEAN_EXCESS_BLOCKS_PENALTY inside GRPO groups where NO rollout verified, where it
# would otherwise be the only thing separating rollouts. The refund is applied to the scalar
# reward before group normalisation, decides "solved" from the unshaped verdict
# (lean_status == "verified"), and refunds only the excess-attempt term.
NEUTRALIZE_ATTEMPT_PENALTY_ALL_FAIL=${NEUTRALIZE_ATTEMPT_PENALTY_ALL_FAIL:-True}
# Auxiliary feedback loss (Table 10). Lean annotates successful and failed candidates;
# failed annotations stop at the first error.
LEAN_FEEDBACK_INCLUDE_INVALID=${LEAN_FEEDBACK_INCLUDE_INVALID:-1}
LEAN_FEEDBACK_FALLBACK_TIMEOUT=${LEAN_FEEDBACK_FALLBACK_TIMEOUT:-5}
# A primary all-tactics timeout has already used the whole wall budget, so the bounded
# correctness fallback is skipped after it.
LEAN_FEEDBACK_FALLBACK_ON_TIMEOUT=${LEAN_FEEDBACK_FALLBACK_ON_TIMEOUT:-0}
# Payload budgets (Table 10): 4,000 characters per feedback block and 16,000 per proof.
# An oversized block loses its middle, so its head and the trailing error both survive.
# Set either to 0 to disable.
LEAN_FEEDBACK_MAX_BLOCK_CHARS=${LEAN_FEEDBACK_MAX_BLOCK_CHARS:-4000}
LEAN_FEEDBACK_MAX_TOTAL_CHARS=${LEAN_FEEDBACK_MAX_TOTAL_CHARS:-16000}
# Feedback-loss coefficient alpha (Table 10: 0.1).
FEEDBACK_LOSS_LAMBDA=${FEEDBACK_LOSS_LAMBDA:-${DEFAULT_FEEDBACK_LOSS_LAMBDA}}
# --- SFT replay (Table 10) ----------------------------------------------------------------
# OFF by default; the world-model launcher turns it on. Cross-entropy on the target tokens
# of real SFT examples, added to the same optimizer step as the policy gradient with
# coefficient rho = SFT_REPLAY_LAMBDA.
#
# The pool is a PUBLISHED SPLIT, read from the hub like the RL prompts (161,030 direct and
# repair examples). At launch it is tokenised for THIS run's model into ${RUN_ROOT}, so
# every experiment owns its own copy and concurrent runs share nothing on disk.
SFT_REPLAY_ENABLED=${SFT_REPLAY_ENABLED:-0}
SFT_REPLAY_LAMBDA=${SFT_REPLAY_LAMBDA:-0.1}
# GLOBAL sequences per optimizer step (Table 10: 128), split across the data-parallel ranks
# by dp_actor (each rank draws samples/world_size), so the replay:rollout ratio does not
# change with the GPU count.
SFT_REPLAY_SAMPLES=${SFT_REPLAY_SAMPLES:-128}
SFT_REPLAY_MICRO_BATCH=${SFT_REPLAY_MICRO_BATCH:-1}
SFT_REPLAY_SEED=${SFT_REPLAY_SEED:-1234}
# Cheap diagnostic: sample actor-gradient coordinates before and after replay backward to
# measure replay strength and alignment. This does not change the optimized loss.
SFT_REPLAY_GRAD_PROBE_SAMPLES=${SFT_REPLAY_GRAD_PROBE_SAMPLES:-65536}
# Where the published split lives. DEFAULT_SFT_REPLAY_DATASET is set per-arm above (feedback
# vs classic), because the two arms' SFT corpora present the task differently and a pool from
# the wrong one would anchor the wrong format. Each arm selects its own published split.
SFT_REPLAY_DATASET=${SFT_REPLAY_DATASET:-${DEFAULT_SFT_REPLAY_DATASET:-}}
SFT_REPLAY_SPLIT=${SFT_REPLAY_SPLIT:-${DEFAULT_SFT_REPLAY_SPLIT}}
# Prompt plus target at most 32,768 tokens (Table 10); re-checked when tokenising.
SFT_REPLAY_MAX_TOKENS=${SFT_REPLAY_MAX_TOKENS:-32768}
# Per-experiment, under the run's own directory: no cross-run cache, no staleness key. The
# token ids are model-specific, and RUN_ROOT is already unique per experiment, so a relaunch
# of the SAME experiment reuses its own pool and nothing else can collide with it.
SFT_REPLAY_FILES=${SFT_REPLAY_FILES:-${RUN_ROOT}/sft_replay_pool.parquet}

# Per-token weights inside feedback blocks (Table 10): 0.3 for state feedback, 0.5 for
# blocks containing an error. The loss divides by the sum of the weights, so only their
# ratio matters.
FEEDBACK_CE_WEIGHT=${FEEDBACK_CE_WEIGHT:-0.3}
ERROR_FEEDBACK_CE_WEIGHT=${ERROR_FEEDBACK_CE_WEIGHT:-0.5}
# Cross-entropy on the theorem statement: off, but passed explicitly because the fork
# enables it by default.
THEOREM_STATEMENT_CE_ENABLED=${THEOREM_STATEMENT_CE_ENABLED:-${DEFAULT_THEOREM_STATEMENT_CE_ENABLED}}
THEOREM_STATEMENT_CE_WEIGHT=${THEOREM_STATEMENT_CE_WEIGHT:-0.05}
LEAN_REWARD_DUMP_DIR=${LEAN_REWARD_DUMP_DIR:-${RUN_ROOT}/reward_samples}
# Per-process class-level counter, so at TRAIN_BATCH_SIZE x ROLLOUT_N rollouts per step a
# small value is exhausted inside the first step and every later reward dump is dropped.
LEAN_REWARD_DUMP_MAX=${LEAN_REWARD_DUMP_MAX:-2000}
REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS:-1}

# Which reward manager class verl loads, and from where: LeanRewardManager from
# lean_reward.py unless REWARD_MANAGER_NAME / REWARD_MANAGER_PATH name another class.
REWARD_MANAGER_NAME=${REWARD_MANAGER_NAME:-LeanRewardManager}
REWARD_MANAGER_PATH=${REWARD_MANAGER_PATH:-$(realpath "$(dirname "$0")/lean_reward.py")}
PREPARE_DATA=${PREPARE_DATA:-auto}

export WANDB_DIR=${WANDB_DIR:-${RUN_ROOT}/wandb}

# Full per-step metrics as JSON lines, via the fork's "file" tracking backend. The file
# logger appends (resume-safe; readers take the last record per step) and writes
# unbuffered, so the last line is complete the moment a step finishes.
export VERL_FILE_LOGGER_PATH=${VERL_FILE_LOGGER_PATH:-${RUN_ROOT}/metrics.jsonl}

# --- W&B run identity -------------------------------------------------------------------
# W&B generates a new run id at every launch; WANDB_RUN_NAME stays EXPERIMENT_NAME. To
# continue one W&B run across relaunches, export WANDB_RUN_ID yourself and it is honoured
# (with WANDB_RESUME=allow).
if [[ -n "${WANDB_RUN_ID:-}" ]]; then
    export WANDB_RUN_ID
    export WANDB_RESUME=${WANDB_RESUME:-allow}
    echo "W&B pinned to caller-supplied run id ${WANDB_RUN_ID}" >&2
fi
export HYDRA_FULL_ERROR=${HYDRA_FULL_ERROR:-1}
export LEAN_VERSION LEAN_NUM_WORKERS LEAN_TIMEOUT LEAN_RETRY_ATTEMPTS LEAN_RETRY_SLEEP
export LEAN_REPLAY_TIMEOUT
export LEAN_HEADER_CACHE_MODE LEAN_PRIMARY_IMPORTS LEAN_ENFORCE_TRAIN_HEADER
export LEAN_WARM_PRIMARY_HEADER LEAN_INCREMENTAL_OPTIMIZATION LEAN_PARALLEL_ELABORATION
export LEAN_MAX_TOTAL_MEMORY LEAN_MAX_PROCESS_MEMORY LEAN_MEMORY_HARD_LIMIT_MB
export LEAN_MAX_HEADER_CACHE_ENTRIES LEAN_MAX_CONTEXT_CACHE_ENTRIES
export LEAN_MAX_PROBLEM_CACHE_ENTRIES LEAN_MAX_SIGNATURE_CACHE_ENTRIES
export LEAN_CACHE_FAILURE_TTL LEAN_MAX_DATA_HEADERS LEAN_MAX_DATA_CONTEXTS
export LEAN_EXECUTOR_WORKERS LEAN_EAGER_INIT
export LEAN_STRIP_COMMENTS LEAN_MAX_HEARTBEATS LEAN_MAX_VERIFY_CHARS
export LEAN_TIMEOUT_PENALTY LEAN_NO_CODE_PENALTY
export LEAN_NO_TERMINATION_PENALTY LEAN_EXCESS_BLOCKS_PENALTY LEAN_MAX_CLOSED_BLOCKS
export LEAN_EXCESS_BLOCKS_PENALTY_CAP LEAN_MAX_TRAILING_WS
export LEAN_GIVE_UP_PENALTY
export LEAN_CONSTRUCTION_PENALTY LEAN_GIVE_UP_EXEMPT_ONLY_IF_NOT_EOS LEAN_GIBBERISH_PENALTY
export LEAN_FEEDBACK_AUX LEAN_FEEDBACK_INCLUDE_INVALID
export LEAN_FEEDBACK_FALLBACK_TIMEOUT LEAN_FEEDBACK_FALLBACK_ON_TIMEOUT
export LEAN_FEEDBACK_MAX_BLOCK_CHARS LEAN_FEEDBACK_MAX_TOTAL_CHARS
export LEAN_REWARD_DUMP_DIR LEAN_REWARD_DUMP_MAX
# Generation must terminate on the model's EOS. These are read directly by the
# vLLM rollout, so an inherited value from the caller's shell would silently
# re-enable stop strings even though this launcher no longer sets them.
unset VERL_VLLM_STOP VERL_VLLM_INCLUDE_STOP_STR_IN_OUTPUT

EXTRA_ARGS=("$@")
# Pin the KL reference independently of the actor init. Without this, initializing
# MODEL_PATH from a mid-run export silently makes that export the reference too --
# the drift brake then anchors to the restart point instead of the intended SFT model
# (fsdp_workers reads ref.model.path with model.path as the fallback).
if [[ -n "${REF_MODEL_PATH:-}" ]]; then
    EXTRA_ARGS+=("++actor_rollout_ref.ref.model.path=${REF_MODEL_PATH}")
fi

# SFT replay switch. Case-insensitive, and accepts yes/on; anything else stops the launch
# rather than silently disabling replay. The pool itself is built in Step 0b.
SFT_REPLAY_ENABLED_LC=$(printf '%s' "${SFT_REPLAY_ENABLED}" | tr '[:upper:]' '[:lower:]')
case "${SFT_REPLAY_ENABLED_LC}" in
    1|true|yes|on) SFT_REPLAY_WANTED=1 ;;
    0|false|no|off|"") SFT_REPLAY_WANTED=0 ;;
    *)
        echo "FATAL: SFT_REPLAY_ENABLED=${SFT_REPLAY_ENABLED} is not a recognised boolean." >&2
        exit 1
        ;;
esac
if [[ "${SFT_REPLAY_WANTED}" == "1" ]]; then
    if [[ -z "${SFT_REPLAY_DATASET}" ]]; then
        echo "FATAL: SFT_REPLAY_ENABLED is set but SFT_REPLAY_DATASET is empty." >&2
        exit 1
    fi
    SFT_REPLAY_ENABLED_BOOL=True
    echo "SFT replay ON: lambda=${SFT_REPLAY_LAMBDA} samples/step=${SFT_REPLAY_SAMPLES} " \
         "micro_bs=${SFT_REPLAY_MICRO_BATCH} pool=${SFT_REPLAY_FILES}" >&2
else
    SFT_REPLAY_ENABLED_BOOL=False
    SFT_REPLAY_FILES=""
    # Echoed on BOTH branches so a typo in an exported SFT_REPLAY_* name -- which bash cannot
    # catch, since ${VAR:-default} silently falls back -- is visible in the launch log.
    echo "SFT replay OFF (SFT_REPLAY_ENABLED=${SFT_REPLAY_ENABLED})" >&2
fi

case "${LOGGER:-none}" in
    none)  TRAINER_LOGGER='["console","file"]' ;;
    wandb) TRAINER_LOGGER='["console","wandb","file"]' ;;
    *)     TRAINER_LOGGER=${LOGGER} ;;
esac

# ---------------------------------------------------------------------------
# The trainer's environment and Hydra overrides (run in Step 1)
# ---------------------------------------------------------------------------
TRAINER_ENV=(
    "PYTHONPATH=${VERL_ROOT:+${VERL_ROOT}:}${PROJECT_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
    "WANDB_PROJECT=${PROJECT_NAME}"
    "WANDB_RUN_NAME=${EXPERIMENT_NAME}"
    "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
)
TRAINER_OVERRIDES=(
    algorithm.adv_estimator=grpo
    data.train_files="${TRAIN_FILES}"
    data.val_files="${VAL_FILES}"
    data.train_batch_size="${TRAIN_BATCH_SIZE}"
    data.val_max_samples="${VAL_MAX_SAMPLES}"
    data.max_prompt_length="${MAX_PROMPT_LENGTH}"
    data.max_response_length="${MAX_RESPONSE_LENGTH}"
    data.filter_overlong_prompts="${FILTER_OVERLONG_PROMPTS}"
    data.truncation=error
    data.trust_remote_code=True
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.custom_chat_template="'${EMPTY_CHAT_TEMPLATE}'"
    +data.apply_chat_template_kwargs.chat_template="'${EMPTY_CHAT_TEMPLATE}'"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.actor.optim.lr="${ACTOR_LR}"
    actor_rollout_ref.actor.optim.lr_warmup_steps="${LR_WARMUP_STEPS}"
    actor_rollout_ref.actor.ppo_mini_batch_size="${TRAIN_BATCH_SIZE}"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef="${KL_LOSS_COEF}"
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean
    actor_rollout_ref.actor.feedback_loss.enabled="${FEEDBACK_AUX_BOOL}"
    actor_rollout_ref.actor.feedback_loss.lambda_coef="${FEEDBACK_LOSS_LAMBDA}"
    actor_rollout_ref.actor.feedback_loss.feedback_weight="${FEEDBACK_CE_WEIGHT}"
    actor_rollout_ref.actor.feedback_loss.error_feedback_weight="${ERROR_FEEDBACK_CE_WEIGHT}"
    actor_rollout_ref.actor.feedback_loss.theorem_statement_enabled="${THEOREM_STATEMENT_CE_ENABLED}"
    actor_rollout_ref.actor.feedback_loss.theorem_statement_weight="${THEOREM_STATEMENT_CE_WEIGHT}"
    actor_rollout_ref.actor.sft_replay.enabled="${SFT_REPLAY_ENABLED_BOOL}"
    actor_rollout_ref.actor.sft_replay.lambda_coef="${SFT_REPLAY_LAMBDA}"
    actor_rollout_ref.actor.sft_replay.files="${SFT_REPLAY_FILES}"
    actor_rollout_ref.actor.sft_replay.samples_per_step="${SFT_REPLAY_SAMPLES}"
    actor_rollout_ref.actor.sft_replay.micro_batch_size="${SFT_REPLAY_MICRO_BATCH}"
    actor_rollout_ref.actor.sft_replay.seed="${SFT_REPLAY_SEED}"
    actor_rollout_ref.actor.sft_replay.grad_probe_samples="${SFT_REPLAY_GRAD_PROBE_SAMPLES}"
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.n="${ROLLOUT_N}"
    actor_rollout_ref.rollout.tensor_model_parallel_size="${TENSOR_PARALLEL_SIZE}"
    actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEMORY_UTILIZATION}"
    actor_rollout_ref.rollout.top_p="${ROLLOUT_TOP_P}"
    actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LEN}"
    actor_rollout_ref.rollout.max_num_batched_tokens="${MAX_NUM_BATCHED_TOKENS}"
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes="${WEIGHT_SYNC_BUCKET_MB}"
    actor_rollout_ref.rollout.val_kwargs.temperature="${VAL_TEMPERATURE}"
    actor_rollout_ref.rollout.val_kwargs.top_p="${VAL_TOP_P}"
    actor_rollout_ref.rollout.val_kwargs.n="${VAL_N}"
    actor_rollout_ref.rollout.val_kwargs.do_sample="${VAL_DO_SAMPLE}"
    data.seed="${DATA_SEED}"
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    algorithm.use_kl_in_reward=False
    algorithm.grpo_adv_std_floor="${GRPO_ADV_STD_FLOOR}"
    algorithm.mask_after_last_lean_block="${MASK_AFTER_LAST_LEAN_BLOCK}"
    algorithm.neutralize_attempt_penalty_in_all_fail_groups="${NEUTRALIZE_ATTEMPT_PENALTY_ALL_FAIL}"
    actor_rollout_ref.actor.self_distillation.success_reward_threshold="${SDPO_SUCCESS_REWARD_THRESHOLD}"
    reward.reward_manager.source=importlib
    reward.reward_manager.name="${REWARD_MANAGER_NAME}"
    reward.reward_manager.module.path="${REWARD_MANAGER_PATH}"
    reward.num_workers="${REWARD_NUM_WORKERS}"
    trainer.critic_warmup=0
    trainer.logger="${TRAINER_LOGGER}"
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.n_gpus_per_node="${NPROC_PER_NODE}"
    trainer.nnodes="${NNODES}"
    trainer.save_freq="${SAVE_FREQ}"
    trainer.test_freq="${TEST_FREQ}"
    trainer.total_epochs="${TOTAL_EPOCHS}"
    trainer.default_local_dir="${DEFAULT_LOCAL_DIR}"
    trainer.rollout_data_dir="${ROLLOUT_DATA_DIR}"
    trainer.validation_data_dir="${VALIDATION_DATA_DIR}"
    trainer.max_actor_ckpt_to_keep="${MAX_CKPT_TO_KEEP}"
    trainer.val_before_train=False
    hydra.run.dir="${RUN_ROOT}/hydra"
    "${EXTRA_ARGS[@]}"
)

if [[ "${GRPO_DRY_RUN}" == "1" ]]; then
    set +x
    echo "# GRPO_DRY_RUN=1: environment read by the trainer and LeanRewardManager"
    env | LC_ALL=C sort | grep -E '^(LEAN_[A-Z0-9_]*|VERL_FILE_LOGGER_PATH|WANDB_DIR|WANDB_RUN_ID|WANDB_RESUME|HYDRA_FULL_ERROR|GRPO_CHECKPOINT_SELECTOR_PATH)=' || true
    printf '%s\n' "${TRAINER_ENV[@]}"
    echo "# GRPO_DRY_RUN=1: command, one override per line"
    echo "python3 -m verl.trainer.main_ppo"
    printf '    %s\n' "${TRAINER_OVERRIDES[@]}"
    exit 0
fi

DATA_NEEDS_PREPARE=0
if [[ "${PREPARE_DATA}" == "1" || "${PREPARE_DATA}" == "true" || ! -f "${TRAIN_FILES}" || ! -f "${VAL_FILES}" ]]; then
    DATA_NEEDS_PREPARE=1
elif [[ "${PREPARE_DATA}" == "auto" ]]; then
    EXISTING_QUESTION_FIELD=$(python3 - "${TRAIN_FILES}" <<'PY'
import sys
import pandas as pd

path = sys.argv[1]
try:
    df = pd.read_parquet(path, columns=["extra_info"])
    if len(df) == 0:
        print("")
    else:
        extra = df.iloc[0]["extra_info"]
        print(extra.get("question_field", "") if isinstance(extra, dict) else "")
except Exception:
    print("")
PY
)
    if [[ "${EXISTING_QUESTION_FIELD}" != "${QUESTION_FIELD}" ]]; then
        DATA_NEEDS_PREPARE=1
    fi
fi

mkdir -p "${RUN_ROOT}/"{logs,wandb,tmp,hydra,rollouts,validation_generations,reward_samples}

# ---------------------------------------------------------------------------
# Step 0: Prepare data, if needed
# ---------------------------------------------------------------------------
if [[ "${DATA_NEEDS_PREPARE}" == "1" ]]; then
    echo "Preparing RL data..."
    PREPARE_ARGS=(
        --train_output "${TRAIN_FILES}"
        --val_output "${VAL_FILES}"
        --question_field "${QUESTION_FIELD}"
    )
    if [[ -n "${HF_DATASET}" ]]; then
        PREPARE_ARGS+=(
            --hf_dataset "${HF_DATASET}"
            --hf_train_split "${HF_TRAIN_SPLIT}"
            --hf_val_split "${HF_VAL_SPLIT}"
        )
        if [[ -n "${HF_DATASET_REVISION:-}" ]]; then
            PREPARE_ARGS+=(--hf_revision "${HF_DATASET_REVISION}")
        fi
    else
        # Offline fallback: refuse rather than silently train on the wrong data if either
        # file is missing.
        for _raw in "${RAW_TRAIN_FILES}" "${RAW_VAL_FILES}"; do
            if [[ ! -f "${_raw}" ]]; then
                echo "FATAL: HF_DATASET is empty and the offline fallback ${_raw} does not exist." >&2
                echo "  Set HF_DATASET=formalmathatepfl/rl_data (the intended source) or point" >&2
                echo "  RAW_TRAIN_FILES/RAW_VAL_FILES at real parquet exports." >&2
                exit 1
            fi
        done
        PREPARE_ARGS+=(
            --train_input "${RAW_TRAIN_FILES}"
            --val_input "${RAW_VAL_FILES}"
        )
    fi
    python3 "$(dirname "$0")/prepare_rl_data.py" "${PREPARE_ARGS[@]}"
fi

# ---------------------------------------------------------------------------
# Step 0b: Build the SFT replay pool, if enabled and not already built
# ---------------------------------------------------------------------------
if [[ "${SFT_REPLAY_WANTED}" == "1" ]]; then
    # Reuse only within this experiment's own RUN_ROOT: a relaunch of the SAME experiment
    # (same model, same name) skips the re-tokenise; a NEW experiment has a new RUN_ROOT and
    # always builds fresh for its own model.
    if [[ -f "${SFT_REPLAY_FILES}" ]]; then
        echo "SFT replay pool already present: ${SFT_REPLAY_FILES}" >&2
    else
        echo "Tokenising SFT replay pool from ${SFT_REPLAY_DATASET}:${SFT_REPLAY_SPLIT}..." >&2
        # --tokenizer is MODEL_PATH, not a default: the pool stores token ids, so a pool built
        # for another model is silently wrong rather than an error at load.
        python3 "$(dirname "$0")/prepare_sft_replay.py" \
            --hf_dataset "${SFT_REPLAY_DATASET}" \
            --split "${SFT_REPLAY_SPLIT}" \
            --output "${SFT_REPLAY_FILES}" \
            --tokenizer "${MODEL_PATH}" \
            --max_tokens "${SFT_REPLAY_MAX_TOKENS}"
    fi
    # Fail here, not at optimizer step 1, after Ray, the vLLM servers and the Lean REPL cache
    # have started -- a missing pool would otherwise surface as a crash deep in the actor, or
    # worse as a run that reports replay enabled and trains without it.
    if [[ ! -s "${SFT_REPLAY_FILES}" ]]; then
        echo "FATAL: SFT replay pool missing or empty after build: ${SFT_REPLAY_FILES}" >&2
        exit 1
    fi
fi

if [[ "${LEAN_ENFORCE_TRAIN_HEADER}" == "1" || "${LEAN_ENFORCE_TRAIN_HEADER}" == "true" || "${LEAN_ENFORCE_TRAIN_HEADER}" == "True" ]]; then
    python3 "$(dirname "$0")/check_lean_header_contract.py" \
        --expected-imports "${LEAN_PRIMARY_IMPORTS}" \
        --max-unique-headers "${LEAN_MAX_DATA_HEADERS}" \
        --max-unique-contexts "${LEAN_MAX_DATA_CONTEXTS}" \
        "${TRAIN_FILES}"
    python3 "$(dirname "$0")/check_lean_header_contract.py" \
        --allow-mixed-headers \
        --max-unique-headers "${LEAN_MAX_DATA_HEADERS}" \
        --max-unique-contexts "${LEAN_MAX_DATA_CONTEXTS}" \
        "${VAL_FILES}"
fi

# ---------------------------------------------------------------------------
# Step 1: GRPO training
# ---------------------------------------------------------------------------
env "${TRAINER_ENV[@]}" python3 -m verl.trainer.main_ppo "${TRAINER_OVERRIDES[@]}"
