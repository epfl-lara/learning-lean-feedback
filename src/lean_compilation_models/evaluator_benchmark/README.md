# Evaluator benchmark

Commands for the evaluator results of the paper (Tables 3-6 and 11, App. B and G). Run them from this
directory; `../baselines/` holds the zero-shot baselines. GPU numbers use one H100 per process.

## Setup

```bash
python3 fetch_benchmark.py   # data/lean_evaluator_benchmark.parquet: 68,932 rows, 40.8% valid
ENC=EPFL-LARA/lean-encoder-modernbert-large
OT=EPFL-LARA/lean-one-token-qwen3-8b
FB=EPFL-LARA/lean-feedback-qwen3-4b
mkdir -p runs
```

`fetch_benchmark.py` downloads [EPFL-LARA/lean-evaluation-benchmark](https://huggingface.co/datasets/EPFL-LARA/lean-evaluation-benchmark).
Buckets (SHA-256 of the source, modulo 100) fix the subsets: 0-4 for timing, 0 for paired speculation,
0-9 for the feedback sample. To rebuild the parquet from raw prover runs, verify them with
`../../evaluate_prover_lean_verifier.py` and run `python3 build_benchmark.py --add <*_lean_results.json ...>`.

## Predictions on the full benchmark

```bash
python3 evaluate_on_benchmark.py --family encoder --model $ENC --batch-size 8 \
  --output runs/encoder.json --save-predictions runs/encoder_preds.npy
python3 evaluate_on_benchmark.py --family one-token --model $OT --batch-size 4 \
  --output runs/one_token.json --save-predictions runs/one_token_preds.npy
MODEL=$FB OUT=runs/feedback_greedy.json EXTRA="--ngram-spec 8" bash run_feedback_shards.sh
MODEL=$FB OUT=runs/feedback_sc.json ACCEPT_THRESHOLD=0.8 \
  EXTRA="--temperature 0.8 --n-samples 5 --ngram-spec 8" bash run_feedback_shards.sh
MODEL=$FB OUT=runs/feedback_fp8.json EXTRA="--ngram-spec 8 --quantization fp8" bash run_feedback_shards.sh
python3 merge_predictions.py --output runs/full_preds.npz \
  --piece encoder=runs/encoder_preds.npy --piece gate=runs/one_token_preds.npy \
  --piece feedback=runs/feedback_greedy_preds.npy --piece feedback_sc=runs/feedback_sc_preds.npy \
  --piece feedback_fp8=runs/feedback_fp8_preds.npy
```

`run_feedback_shards.sh` starts one vLLM process per GPU (`NGPU`, default 8) and merges the shards.

## Paper numbers

| Paper | Command |
|---|---|
| Table 3, all rows; Table 4 | `python3 per_prover_table.py --preds runs/full_preds.npz --extra-gate-thresholds 0.86 0.82 --output runs/tables_3_4.json` |
| Thresholds 0.86, 0.89 and 0.66, gate 0.82, and their benchmark metrics (Table 3 †, App. G) | `python3 calibrate_thresholds.py --select-data $VAL --select-preds runs/val_preds.npz --apply-preds runs/full_preds.npz --output runs/calibration.json` ([inputs](#calibration-inputs)) |
| Cascade accuracy interval 0.863–0.892, SC cascade gain 0.4–1.7 points (App. G) | `python3 bootstrap_ci.py --preds runs/full_preds.npz --output runs/bootstrap_ci.json` |
| Three-of-five SC (Section 5.1) | `python3 per_prover_table.py --preds runs/full_preds.npz --sc-threshold 0.6` |
| FP8 greedy accuracy, 0.852 against 0.851 (Section 5.3) | `runs/feedback_fp8.json` and `runs/feedback_greedy.json` |
| Budgeted compilation replay (Section 5.1, App. G) | `python3 budgeted_replay.py --preds runs/full_preds.npz --output runs/budgeted_replay.json` |
| Table 5, acceptance breakdown and label disagreements (App. B) | [feedback sample](#feedback-sample-table-5) |
| Table 11 and the 86.0% / 87.8% on the sample (Section 5.2) | [cascade and baselines on the sample](#cascade-and-zero-shot-baselines-on-the-sample-table-11) |
| Table 6: ModernBERT, one-token, feedback without speculation | `python3 benchmark_cost.py --family encoder --model $ENC --output runs/cost_encoder.json`, likewise `--family one-token --model $OT` and `--family feedback --model $FB` (`rows_per_second`, `gpu_seconds_per_row`) |
| Table 6: feedback with speculation, 3.27/s | `runs/fb_0-4_timing.json` from the [feedback sample](#feedback-sample-table-5) runs |
| Table 6: cascade, 3.48/s and 0.287 s; cascade accounting (App. G) | `python3 cascade_pipeline.py --output runs/cascade.json` |
| Table 6: FP8 cascade, 3.59/s | `python3 cascade_pipeline.py --feedback-quantization fp8 --output runs/cascade_fp8.json` |
| FP8 with speculation, 3.50/s (Section 5.3) | `python3 evaluate_on_benchmark.py --family feedback --model $FB --buckets 0-4 --shard 0/1 --ngram-spec 8 --quantization fp8 --output runs/fp8_0-4.json --timing-output runs/fp8_0-4_timing.json` |
| Paired speculation on 638 programs, 1.04 to 3.17/s (Section 5.3) | `python3 evaluate_on_benchmark.py --family feedback --model $FB --buckets 0-0 --shard 0/1 --output runs/b0.json --timing-output runs/b0_timing.json`, then the same with `--ngram-spec 8` and other output names |
| SC throughput, 0.78/s with speculation and 0.27/s without (Section 5.3); SC's 4.2× wall-clock (Table 3 note) is 3.27/0.78 | `python3 evaluate_on_benchmark.py --family feedback --model $FB --temperature 0.8 --n-samples 5 --buckets 0-4 --ngram-spec 8 --shard 0/1 --output runs/sc_0-4.json --timing-output runs/sc_0-4_timing.json`; without speculation, `--buckets 0-0` and no `--ngram-spec` |
| Lean-version agreement: 23,092 programs, 98.9%, 247 of 259 changes valid to invalid (App. B) | [Lean version](#lean-version-agreement) |

A `--shard 0/1` run writes scores and timing; the same command with `--merge 1` instead (and
`--accept-threshold 0.8` for SC) writes the metrics JSON.

### Calibration inputs

`$VAL` is the in-house validation set (27,210 programs, Section 3.2; not released) in the benchmark's parquet layout.

```bash
python3 evaluate_on_benchmark.py --family one-token --model $OT --batch-size 4 --data $VAL \
  --output runs/val_one_token.json --save-predictions runs/val_one_token_preds.npy
python3 evaluate_on_benchmark.py --family feedback --model $FB --data $VAL --shard 0/1 \
  --ngram-spec 8 --output runs/val_feedback.json
python3 evaluate_on_benchmark.py --family feedback --model $FB --data $VAL --merge 1 \
  --output runs/val_feedback.json --save-predictions runs/val_feedback_preds.npy
python3 merge_predictions.py --data $VAL --output runs/val_preds.npz \
  --piece gate=runs/val_one_token_preds.npy --piece feedback=runs/val_feedback_preds.npy
```

### Feedback sample (Table 5)

```bash
for b in 0-4 5-9; do
  python3 evaluate_on_benchmark.py --family feedback --model $FB --buckets $b --shard 0/1 \
    --ngram-spec 8 --output runs/fb_$b.json --timing-output runs/fb_${b}_timing.json \
    --save-generations runs/gens_$b.jsonl
done
python3 build_feedback_sample.py --generations runs/gens_0-4.jsonl runs/gens_5-9.jsonl
python3 ../../data/annotate_lean_feedback.py --input_path feedback_quality/sample.jsonl \
  --output_path feedback_quality/annotated.jsonl --lean_version v4.15.0 --num_workers 64
python3 score_feedback_quality.py --per-row feedback_quality/per_row.jsonl
```

### Cascade and zero-shot baselines on the sample (Table 11)

```bash
python3 cascade_sample_audit.py sample --feedback-sample feedback_quality/sample.jsonl
python3 evaluate_on_benchmark.py --family one-token --model $OT --batch-size 4 \
  --data feedback_quality/cascade_sample.parquet --output runs/sample_one_token.json \
  --save-predictions runs/sample_gate.npy
python3 evaluate_on_benchmark.py --family feedback --model $FB --shard 0/1 --ngram-spec 8 \
  --data feedback_quality/cascade_sample.parquet --output runs/sample_feedback.json
python3 evaluate_on_benchmark.py --family feedback --model $FB --merge 1 \
  --data feedback_quality/cascade_sample.parquet --output runs/sample_feedback.json \
  --save-predictions runs/sample_feedback.npy
python3 cascade_sample_audit.py score --gate runs/sample_gate.npy \
  --feedback runs/sample_feedback.npy --output runs/cascade_sample.json

mkdir -p runs/baselines
python3 ../baselines/run.py sample data/lean_evaluator_benchmark.parquet runs/baselines/sample.jsonl
python3 ../baselines/run.py infer goedel runs/baselines/sample.jsonl runs/baselines
python3 ../baselines/run.py infer qwen runs/baselines/sample.jsonl runs/baselines --tensor-parallel-size 2
python3 ../baselines/score.py --sample runs/baselines/sample.jsonl --predictions runs/baselines \
  --output runs/baselines/results.json
```

### Lean-version agreement

Re-verify the raw Pythagoras-Prover-4B outputs with
`../../evaluate_prover_lean_verifier.py --lean_version v4.9.0-rc1`, then:

```bash
python3 build_benchmark.py --add <v4.9.0-rc1 *_lean_results.json ...> \
  --add-cohort lean-version-ablation --cohort lean-version-ablation \
  --output data/pythagoras_lean_v4.9.0-rc1.parquet --manifest data/manifest_lean_v4.9.0-rc1.json
python3 version_agreement.py --ablation data/pythagoras_lean_v4.9.0-rc1.parquet
```
