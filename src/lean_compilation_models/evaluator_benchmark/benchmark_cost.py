#!/usr/bin/env python3
"""Measure inference cost for each evaluator family on identical rows.

Reports throughput (rows/sec) and single-item latency, which answer different
questions: throughput is what matters when filtering many candidates, latency
when judging one.

Measurement rules, chosen so no family gets an unearned advantage:
  * Warm-up rows are drawn from a DISJOINT bucket, never re-timed. With vLLM
    prefix caching on, re-timing warm rows would prefill them for free.
  * Latency rows are a separate, length-stratified, unsorted draw, and the
    latency pass runs with prefix caching disabled. Otherwise the generative
    family measures cache hits while the others do real work.
  * Throughput is measured in both length-sorted and shuffled order. Sorted
    batching gives near-zero padding waste, which flatters the padded families;
    real queues are unsorted.
  * Tokenization is excluded from the timed region and reported separately as
    prep_seconds_per_row. The 8B path tokenizes, decodes, and re-tokenizes, and
    charging that to GPU time misattributes CPU cost.
  * Model load time is reported separately and excluded from both.

The paper's standalone rows (Table 6: ModernBERT-large, one-token 8B, and the
feedback 4B without speculation) come from this script with its defaults
(rows_per_second, gpu_seconds_per_row). The "+ speculation" row and the FP8
feedback throughput come from evaluate_on_benchmark.py --timing-output on
buckets 0-4 (--ngram-spec 8, plus --quantization fp8 for FP8), and the cascade
rows from cascade_pipeline.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "encoder_classifier"))
sys.path.insert(0, str(HERE.parent / "qwen_one_token"))
sys.path.insert(0, str(HERE.parent / "feedback_generator"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=["encoder", "one-token", "feedback"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "lean_evaluator_benchmark.parquet")
    parser.add_argument("--rows", type=int, default=300)
    parser.add_argument("--bucket", type=int, default=0, help="Bucket for timed rows.")
    parser.add_argument("--warmup-bucket", type=int, default=9, help="Disjoint warm-up bucket.")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--latency-rows", type=int, default=20)
    parser.add_argument("--cache-dir", default=None,
                        help="Hugging Face cache directory (default: the HF environment's).")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=16384)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def draw(table, bucket: int, count: int, stratify: bool, seed: int) -> list[str]:
    buckets = np.array(table.column("bucket").to_pylist())
    sources = table.column("source").to_pylist()
    chars = np.array(table.column("source_chars").to_pylist())
    index = np.flatnonzero(buckets == bucket)
    if len(index) == 0:
        raise SystemExit(f"bucket {bucket} is empty")
    if stratify:
        # Even coverage of the length distribution, then shuffled so batch order
        # is not length-sorted.
        order = index[np.argsort(chars[index])]
        picks = order[np.linspace(0, len(order) - 1, min(count, len(order))).astype(int)]
    else:
        picks = index[: min(count, len(index))]
    picks = np.array(picks)
    np.random.default_rng(seed).shuffle(picks)
    return [sources[i] for i in picks]


def main() -> None:
    args = parse_args()
    table = pq.read_table(args.data, columns=["source", "bucket", "source_chars"])
    timed = draw(table, args.bucket, args.rows, True, args.seed)
    warm = draw(table, args.warmup_bucket, args.warmup, True, args.seed + 1)
    latency_rows = draw(table, args.warmup_bucket, args.latency_rows, True, args.seed + 2)

    lengths = np.array([len(s) for s in timed])
    result = {
        "family": args.family,
        "model": args.model,
        "rows": len(timed),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "source_chars": {
            "median": float(np.median(lengths)),
            "p90": float(np.percentile(lengths, 90)),
            "max": int(lengths.max()),
        },
    }

    load_start = time.perf_counter()

    if args.family == "feedback":
        from predict_feedback_validity import VERDICT_STOPS, format_source
        from vllm import LLM, SamplingParams

        def build(prefix_caching: bool):
            return LLM(
                model=args.model, tokenizer=args.model, tensor_parallel_size=1,
                dtype="bfloat16", max_model_len=32768, gpu_memory_utilization=0.90,
                max_num_seqs=args.max_num_seqs, enable_prefix_caching=prefix_caching,
                trust_remote_code=False, seed=0, disable_log_stats=True,
            )

        llm = build(True)
        result["load_seconds"] = time.perf_counter() - load_start
        tokenizer = llm.get_tokenizer()

        def prepare(batch):
            prompts, params = [], []
            for source in batch:
                text = format_source(source)
                count = len(tokenizer(text, add_special_tokens=False)["input_ids"])
                prompts.append(text)
                params.append(SamplingParams(
                    n=1, temperature=0.0,
                    max_tokens=max(1, min(args.max_new_tokens, 32768 - count - 8)),
                    stop=VERDICT_STOPS, include_stop_str_in_output=True, seed=0))
            return prompts, params

        prep_start = time.perf_counter()
        prompts, params = prepare(timed)
        result["prep_seconds_per_row"] = (time.perf_counter() - prep_start) / len(timed)

        warm_prompts, warm_params = prepare(warm)
        llm.generate(warm_prompts, warm_params)

        start = time.perf_counter()
        outputs = llm.generate(prompts, params)
        throughput_seconds = time.perf_counter() - start
        result["generated_tokens"] = int(sum(len(o.outputs[0].token_ids) for o in outputs))
        result["generated_tokens_per_row"] = result["generated_tokens"] / len(timed)
        result["cap_hit_fraction"] = float(
            np.mean([o.outputs[0].finish_reason == "length" for o in outputs])
        )
        result["order_note"] = "shuffled (vLLM schedules continuously; order effect is minor)"

        # Latency on a fresh engine with prefix caching OFF, on unseen rows.
        del llm
        torch.cuda.empty_cache()
        llm = build(False)
        latencies = []
        for source in latency_rows:
            single_prompts, single_params = prepare([source])
            single = time.perf_counter()
            llm.generate(single_prompts, single_params)
            latencies.append(time.perf_counter() - single)
    else:
        from transformers import AutoTokenizer

        if args.family == "encoder":
            from train import encode_head_tail
            from transformers import AutoModelForSequenceClassification

            tokenizer = AutoTokenizer.from_pretrained(args.model, cache_dir=args.cache_dir)
            model = AutoModelForSequenceClassification.from_pretrained(
                args.model, cache_dir=args.cache_dir, dtype=torch.bfloat16,
                attn_implementation="flash_attention_2").cuda().eval()
            result["load_seconds"] = time.perf_counter() - load_start

            def prepare(batch):
                return [encode_head_tail(tokenizer, batch, max_length=8192)]

            def run(prepared):
                for inputs in prepared:
                    inputs = {k: v.cuda() for k, v in inputs.items()}
                    with torch.inference_mode():
                        model(**inputs)
        else:
            from lean_validity_one_token import make_bounded_prompt, verdict_token_ids
            from transformers import AutoModelForCausalLM

            tokenizer = AutoTokenizer.from_pretrained(
                args.model, cache_dir=args.cache_dir, fix_mistral_regex=False)
            tokenizer.padding_side = "left"
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = tokenizer.eos_token_id
            true_id, false_id = verdict_token_ids(tokenizer)
            model = AutoModelForCausalLM.from_pretrained(
                args.model, cache_dir=args.cache_dir, dtype=torch.bfloat16,
                attn_implementation="flash_attention_2").cuda().eval()
            result["load_seconds"] = time.perf_counter() - load_start

            def prepare(batch):
                texts = [make_bounded_prompt(s, tokenizer, cutoff_len=32768).text for s in batch]
                return [tokenizer(texts, add_special_tokens=False, padding=True,
                                  return_tensors="pt")]

            def run(prepared):
                for inputs in prepared:
                    inputs = {k: v.cuda() for k, v in inputs.items()}
                    with torch.inference_mode():
                        model(**inputs, use_cache=False, logits_to_keep=1)

        def batches(rows):
            return [rows[i : i + args.batch_size] for i in range(0, len(rows), args.batch_size)]

        # Tokenize everything up front; only GPU work is inside the timer.
        prep_start = time.perf_counter()
        prepared_shuffled = [prepare(b)[0] for b in batches(timed)]
        result["prep_seconds_per_row"] = (time.perf_counter() - prep_start) / len(timed)

        sorted_rows = sorted(timed, key=len)
        prepared_sorted = [prepare(b)[0] for b in batches(sorted_rows)]

        for warm_batch in batches(warm):
            run(prepare(warm_batch))
        torch.cuda.synchronize()

        start = time.perf_counter()
        for inputs in prepared_shuffled:
            run([inputs])
        torch.cuda.synchronize()
        throughput_seconds = time.perf_counter() - start

        start = time.perf_counter()
        for inputs in prepared_sorted:
            run([inputs])
        torch.cuda.synchronize()
        result["sorted_order_rows_per_second"] = len(timed) / (time.perf_counter() - start)
        result["order_note"] = "headline is shuffled order; sorted reported separately"

        latencies = []
        for source in latency_rows:
            prepared = prepare([source])
            single = time.perf_counter()
            run(prepared)
            torch.cuda.synchronize()
            latencies.append(time.perf_counter() - single)

    result["throughput_seconds"] = throughput_seconds
    result["rows_per_second"] = len(timed) / throughput_seconds
    result["gpu_seconds_per_row"] = throughput_seconds / len(timed)
    result["latency_seconds"] = {
        "median": float(np.median(latencies)),
        "p90": float(np.percentile(latencies, 90)),
        "mean": float(np.mean(latencies)),
    }
    result["peak_memory_gb"] = float(torch.cuda.max_memory_allocated() / 1e9)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
