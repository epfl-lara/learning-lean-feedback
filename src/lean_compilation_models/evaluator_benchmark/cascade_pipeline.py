#!/usr/bin/env python3
"""Run the 8B->4B cascade as a real two-stage pipeline and measure it end to end.

Stage 1 scores every row with the one-token 8B (single forward pass). Stage 2
unloads the 8B, loads the 4B feedback generator, and generates ONLY for rows the
8B called valid (the 4B can only overturn valid->invalid, so rows the 8B already
rejects are final). Wall-clock is reported per stage, with the model swap timed
separately — the swap is the overhead a deployed alternating pipeline (or a
GRPO reward loop) actually pays.

The default --buckets 0-4 (3,413 programs) is the paper's cascade timing
workload (Table 6: 3.48 candidates/s; 3.59 with --feedback-quantization fp8).
--buckets 0-99 runs every benchmark row. The second stage is one greedy trace by
default; --feedback-samples 5 --feedback-temperature 0.8
--feedback-accept-threshold 0.8 gives the self-consistency stage (at least four
of five valid traces). Prompts longer than the context window are rejected
without generation, as in evaluate_on_benchmark.py.

The composed verdicts are checked against the offline composition of the two
prediction files, which must agree wherever the same model scored the same
row. The files may cover the selected buckets or the full benchmark.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen_one_token"))
sys.path.insert(0, str(HERE.parent / "feedback_generator"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-model", default="EPFL-LARA/lean-one-token-qwen3-8b")
    parser.add_argument("--feedback-model", default="EPFL-LARA/lean-feedback-qwen3-4b")
    parser.add_argument("--data", type=Path, default=HERE / "data" / "lean_evaluator_benchmark.parquet")
    parser.add_argument("--buckets", default="0-4",
                        help="Hash buckets to run; 0-4 is the paper's timing workload, 0-99 all rows.")
    parser.add_argument("--gate-threshold", type=float, default=0.5)
    parser.add_argument("--gate-batch-size", type=int, default=4)
    parser.add_argument("--max-num-seqs", type=int, default=96)
    parser.add_argument("--ngram-spec", type=int, default=8)
    parser.add_argument("--feedback-quantization", default=None, choices=[None, "fp8"],
                        help="vLLM weight quantization for the 4B trace stage.")
    parser.add_argument("--feedback-samples", type=int, default=1,
                        help="Traces per gate-positive row (5 for self-consistency).")
    parser.add_argument("--feedback-temperature", type=float, default=0.0)
    parser.add_argument("--feedback-accept-threshold", type=float, default=0.5,
                        help="Accept when this fraction of traces is valid (0.8 = four of five).")
    parser.add_argument("--cache-dir", default=None,
                        help="Hugging Face cache directory (default: the HF environment's).")
    parser.add_argument("--offline-gate-preds", type=Path, default=None,
                        help="Saved one-token scores (evaluate_on_benchmark.py --save-predictions).")
    parser.add_argument("--offline-feedback-preds", type=Path, default=None,
                        help="Saved feedback scores for the same check.")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_rows(args):
    table = pq.read_table(args.data, columns=["source", "label", "bucket", "benchmark"])
    buckets = np.array(table.column("bucket").to_pylist())
    low, _, high = args.buckets.partition("-")
    subset = np.flatnonzero((buckets >= int(low)) & (buckets <= int(high or low)))
    sources = table.column("source").to_pylist()
    labels = np.array(table.column("label").to_pylist())[subset]
    benchmarks = np.array(table.column("benchmark").to_pylist())[subset]
    return [sources[i] for i in subset], labels, benchmarks, subset, len(buckets)


def stage_gate(args, sources) -> tuple[np.ndarray, dict]:
    from lean_validity_one_token import make_bounded_prompt, verdict_token_ids
    from transformers import AutoModelForCausalLM, AutoTokenizer

    load_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.gate_model, cache_dir=args.cache_dir,
                                              fix_mistral_regex=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    true_id, false_id = verdict_token_ids(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        args.gate_model, cache_dir=args.cache_dir, dtype=torch.bfloat16,
        attn_implementation="flash_attention_2").cuda().eval()
    load_seconds = time.perf_counter() - load_start

    score_start = time.perf_counter()
    probabilities = np.zeros(len(sources))
    for start in range(0, len(sources), args.gate_batch_size):
        batch = sources[start : start + args.gate_batch_size]
        texts = [make_bounded_prompt(s, tokenizer, cutoff_len=32768).text for s in batch]
        inputs = tokenizer(texts, add_special_tokens=False, padding=True,
                           return_tensors="pt").to("cuda")
        with torch.inference_mode():
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :]
        binary = logits[:, [false_id, true_id]].float()
        probabilities[start : start + len(batch)] = (
            torch.softmax(binary, dim=-1)[:, 1].cpu().numpy())
        if start % (args.gate_batch_size * 100) == 0:
            print(f"  gate {start:,}/{len(sources):,}", flush=True)
    score_seconds = time.perf_counter() - score_start

    unload_start = time.perf_counter()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    unload_seconds = time.perf_counter() - unload_start
    return probabilities, {"load_seconds": load_seconds, "score_seconds": score_seconds,
                           "unload_seconds": unload_seconds}


def stage_feedback(args, sources) -> tuple[np.ndarray, dict]:
    from feedback_validity import classify_generated_feedback
    from predict_feedback_validity import VERDICT_STOPS, format_source
    from vllm import LLM, SamplingParams

    load_start = time.perf_counter()
    llm = LLM(
        model=args.feedback_model, tokenizer=args.feedback_model,
        tensor_parallel_size=1, dtype="bfloat16",
        quantization=args.feedback_quantization, max_model_len=32768,
        gpu_memory_utilization=0.90, max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=True, trust_remote_code=False, seed=0,
        disable_log_stats=True,
        speculative_config={"method": "ngram",
                            "num_speculative_tokens": args.ngram_spec,
                            "prompt_lookup_max": 8, "prompt_lookup_min": 2}
        if args.ngram_spec else None,
    )
    load_seconds = time.perf_counter() - load_start
    tokenizer = llm.get_tokenizer()

    prompts, params, fit = [], [], []
    for position, source in enumerate(sources):
        text = format_source(source)
        count = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        # vLLM rejects a prompt that alone fills the window; such inputs are
        # rejected without generation (the feedback evaluator's overlength rule).
        if count > 32768 - 9:
            continue
        fit.append(position)
        prompts.append(text)
        params.append(SamplingParams(
            n=args.feedback_samples, temperature=args.feedback_temperature,
            max_tokens=max(1, min(16384, 32768 - count - 8)),
            stop=VERDICT_STOPS, include_stop_str_in_output=True, seed=0))

    generate_start = time.perf_counter()
    outputs = llm.generate(prompts, params)
    generate_seconds = time.perf_counter() - generate_start

    verdicts = np.zeros(len(sources))
    tokens = 0
    for position, output in zip(fit, outputs):
        votes = []
        for completion in output.outputs:
            is_valid = classify_generated_feedback(completion.text).is_valid
            if completion.finish_reason == "length":
                is_valid = False
            votes.append(float(is_valid))
            tokens += len(completion.token_ids)
        verdicts[position] = float(np.mean(votes) >= args.feedback_accept_threshold)
    return verdicts, {"load_seconds": load_seconds, "generate_seconds": generate_seconds,
                      "generated_tokens": tokens,
                      "overlength_rejected": len(sources) - len(fit)}


def main() -> None:
    args = parse_args()
    sources, labels, benchmarks, subset, parquet_rows = load_rows(args)
    total = len(sources)
    print(f"cascade pipeline: {total:,} rows", flush=True)
    wall_start = time.perf_counter()

    gate_probs, gate_stats = stage_gate(args, sources)
    escalate = gate_probs >= args.gate_threshold
    escalated_indices = np.flatnonzero(escalate)
    print(f"gate done: escalating {len(escalated_indices):,}/{total:,} "
          f"({100 * escalate.mean():.1f}%)", flush=True)

    feedback_verdicts, feedback_stats = stage_feedback(
        args, [sources[i] for i in escalated_indices])

    predictions = np.zeros(total, dtype=int)
    predictions[escalated_indices] = feedback_verdicts.astype(int)
    wall_seconds = time.perf_counter() - wall_start

    from sklearn.metrics import f1_score, matthews_corrcoef
    result = {
        "rows": total,
        "escalated": int(len(escalated_indices)),
        "escalation_rate": float(escalate.mean()),
        "gate_threshold": args.gate_threshold,
        "ngram_spec": args.ngram_spec,
        "feedback_quantization": args.feedback_quantization,
        "feedback_samples": args.feedback_samples,
        "feedback_temperature": args.feedback_temperature,
        "feedback_accept_threshold": args.feedback_accept_threshold,
        "accuracy": float((predictions == labels).mean()),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "wall_seconds_total": wall_seconds,
        "wall_seconds_per_row": wall_seconds / total,
        "rows_per_second_end_to_end": total / wall_seconds,
        "stage_gate": gate_stats,
        "stage_feedback": feedback_stats,
        "swap_overhead_seconds": gate_stats["unload_seconds"] + feedback_stats["load_seconds"],
        "per_benchmark": {},
    }
    for bench in sorted(set(benchmarks)):
        mask = benchmarks == bench
        result["per_benchmark"][bench] = {
            "n": int(mask.sum()),
            "valid_fraction": float(labels[mask].mean()),
            "accuracy": float((predictions[mask] == labels[mask]).mean()),
            "mcc": float(matthews_corrcoef(labels[mask], predictions[mask])),
        }

    # Consistency against the offline composition on the same parquet build.
    if args.offline_gate_preds is not None and args.offline_feedback_preds is not None:
        offline_gate = np.load(args.offline_gate_preds)
        offline_feedback = np.load(args.offline_feedback_preds)
        if len(offline_gate) == parquet_rows:  # full-benchmark files
            offline_gate = offline_gate[subset]
        if len(offline_feedback) == parquet_rows:
            offline_feedback = offline_feedback[subset]
        offline = np.where(offline_gate >= args.gate_threshold,
                           (offline_feedback >= args.feedback_accept_threshold).astype(int), 0)
        result["agreement_with_offline_composition"] = float((predictions == offline).mean())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
