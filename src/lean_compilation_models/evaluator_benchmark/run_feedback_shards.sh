#!/usr/bin/env bash
# Data-parallel feedback-family evaluation: one vLLM process per GPU.
# Default: every benchmark row (the paper's accuracy setting). Set BUCKETS=0-4
# for the timing workload. Paper settings go in EXTRA, e.g.
#   greedy: EXTRA="--temperature 0.0 --n-samples 1 --ngram-spec 8"
#   SC:     EXTRA="--temperature 0.8 --n-samples 5 --ngram-spec 8" ACCEPT_THRESHOLD=0.8
#   FP8:    EXTRA="--temperature 0.0 --n-samples 1 --ngram-spec 8 --quantization fp8"
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL=${MODEL:-EPFL-LARA/lean-feedback-qwen3-4b}
OUT=${OUT:?set OUT, e.g. OUT=runs/feedback_greedy.json}
BUCKETS=${BUCKETS:-}
NGPU=${NGPU:-8}
EXTRA=${EXTRA:-}
ACCEPT_THRESHOLD=${ACCEPT_THRESHOLD:-0.5}
LOG_DIR=${LOG_DIR:-logs}
SELECT=()
if [[ -n "$BUCKETS" ]]; then
  SELECT=(--buckets "$BUCKETS")
fi
mkdir -p "$(dirname "$OUT")" "$LOG_DIR"

# vLLM spawns EngineCore subprocesses that outlive a killed parent and keep
# holding GPU memory; make sure our whole process group goes down together.
cleanup() {
  pkill -P $$ 2>/dev/null || true
  pkill -f "VLLM::EngineCore" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

pids=()
for i in $(seq 0 $((NGPU-1))); do
  CUDA_VISIBLE_DEVICES=$i python3 "$HERE/evaluate_on_benchmark.py" \
    --family feedback --model "$MODEL" ${SELECT[@]+"${SELECT[@]}"} \
    --shard "$i/$NGPU" --output "$OUT" $EXTRA \
    --save-generations "$LOG_DIR/gen.rank$i.jsonl" > "$LOG_DIR/fb.rank$i.log" 2>&1 &
  pids+=($!)
done

failed=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "shard $i FAILED (see $LOG_DIR/fb.rank$i.log):" >&2
    tail -n 3 "$LOG_DIR/fb.rank$i.log" >&2
    failed=1
  fi
done
if [[ $failed -ne 0 ]]; then
  echo "One or more shards failed; not merging." >&2
  exit 1
fi

trap - EXIT
cleanup
python3 "$HERE/evaluate_on_benchmark.py" --family feedback --model "$MODEL" \
  ${SELECT[@]+"${SELECT[@]}"} --merge "$NGPU" --output "$OUT" \
  --accept-threshold "$ACCEPT_THRESHOLD" \
  --save-predictions "${OUT%.json}_preds.npy"
