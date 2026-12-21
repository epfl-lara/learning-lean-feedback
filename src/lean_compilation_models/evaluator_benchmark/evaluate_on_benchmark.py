#!/usr/bin/env python3
"""Score a Lean validity evaluator against compiler-verified prover output.

Supports the three evaluator families trained in this directory tree:

  --family encoder    ModernBERT sequence classifier (encoder_classifier/)
  --family one-token  Qwen final-position true/false logits (qwen_one_token/)
  --family feedback   Qwen feedback traces generated with vLLM, verdict from
                      feedback_generator/feedback_validity.py (requires --shard/--merge)

Each model is fed exactly the input format it was trained on. Run the two
forward-pass families on several GPUs with torchrun; rows are sharded
round-robin and metrics all-reduced. The feedback family runs one process per
GPU (run_feedback_shards.sh) and merges the shard files afterwards.

Without --buckets every row of the benchmark is scored, as for the paper's
accuracy tables. Self-consistency (--n-samples 5 --temperature 0.8) scores each
row by its fraction of valid votes; --accept-threshold 0.8 is the paper's
four-of-five rule. Metrics are reported overall and per benchmark, run and prover.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "encoder_classifier"))
sys.path.insert(0, str(HERE.parent / "qwen_one_token"))

DEFAULT_DATA = HERE / "data" / "lean_evaluator_benchmark.parquet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path or hub id of the evaluator")
    parser.add_argument(
        "--family", required=True, choices=["encoder", "one-token", "feedback"]
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--cache-dir", default=None,
                        help="Hugging Face cache directory (default: the HF environment's).")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=None,
                        help="Defaults to 8192 (encoder) or 32768 (one-token).")
    parser.add_argument("--buckets", default=None,
                        help="Deterministic subset, e.g. '0-19' for 20%% of rows.")
    parser.add_argument("--benchmark", default=None, help="Filter to one benchmark.")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None, help="Write metrics JSON here.")
    parser.add_argument("--save-predictions", type=Path, default=None)
    parser.add_argument(
        "--shard",
        default=None,
        help="Process only shard i of N, as 'i/N', writing that shard's file. "
        "Data-parallel alternative to torchrun, used for the vLLM family.",
    )
    parser.add_argument(
        "--merge",
        type=int,
        default=None,
        help="Merge N previously written shard files and report metrics.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=16384)
    parser.add_argument(
        "--save-generations",
        type=Path,
        default=None,
        help="Write the raw generations (feedback family) for inspection. Each "
        "record's 'position' indexes the rows of this shard; build_feedback_sample.py "
        "expects single-shard (--shard 0/1) runs over --buckets 0-4 and 5-9.",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=96,
        help="vLLM concurrent sequences (paper runs: 96). 32 leaves throughput on "
        "the table for a 4B at these lengths; the KV cache fits far more.",
    )
    parser.add_argument("--timing-output", type=Path, default=None)
    parser.add_argument(
        "--quantization",
        default=None,
        choices=[None, "fp8"],
        help="vLLM weight quantization for the feedback family (fp8 = on-the-fly "
        "W8 FP8 with dynamic activation scales; H100 native). Default BF16.",
    )
    parser.add_argument(
        "--ngram-spec",
        type=int,
        default=0,
        help="Enable n-gram (prompt-lookup) speculative decoding with this many "
        "speculative tokens. Lossless: output is identical to normal decoding. "
        "The feedback family's output largely copies its input, so acceptance "
        "should be high. 0 disables. The paper's feedback runs use 8; the "
        "no-speculation throughput rows use 0.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--n-samples",
        type=int,
        default=1,
        help="Samples per row. With n>1 the score is the fraction voting valid, "
        "which turns this hard-label family into a probability.",
    )
    parser.add_argument(
        "--truncated-policy",
        choices=["invalid", "valid", "raw"],
        default="invalid",
        help="How to score a sample whose generation hit the token cap. "
        "'invalid' is correct: an unfinished annotation never reached the error "
        "it would have reported. 'raw' keeps the regex verdict.",
    )
    parser.add_argument(
        "--accept-threshold",
        type=float,
        default=0.5,
        help="Accept a row when its score is at least this value. 0.5 for the "
        "classifiers and greedy feedback; 0.8 for five-sample self-consistency "
        "(at least four valid votes); a calibrated classifier threshold otherwise.",
    )
    return parser.parse_args()


def setup_distributed() -> tuple[int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        # gloo, not nccl: the only collective here moves CPU-side probabilities,
        # and allocating NCCL's GPU buffers after a long run on a shared GPU can
        # OOM and discard every result.
        dist.init_process_group(backend="gloo")
    return rank, local_rank, world_size


def load_rows(
    args: argparse.Namespace,
) -> tuple[list[str], np.ndarray, list[str], list[str], list[str]]:
    table = pq.read_table(
        args.data, columns=["source", "label", "benchmark", "bucket", "run_id", "prover_model"]
    )
    sources = table.column("source").to_pylist()
    labels = np.array(table.column("label").to_pylist(), dtype=np.int64)
    benchmarks = table.column("benchmark").to_pylist()
    buckets = np.array(table.column("bucket").to_pylist(), dtype=np.int64)

    keep = np.ones(len(labels), dtype=bool)
    if args.benchmark:
        keep &= np.array([b == args.benchmark for b in benchmarks])
    if args.buckets:
        low, _, high = args.buckets.partition("-")
        low = int(low)
        high = int(high) if high else low
        keep &= (buckets >= low) & (buckets <= high)
    index = np.flatnonzero(keep)
    if args.max_samples is not None:
        index = index[: args.max_samples]
    run_ids = table.column("run_id").to_pylist()
    provers = table.column("prover_model").to_pylist()
    return (
        [sources[i] for i in index],
        labels[index],
        [benchmarks[i] for i in index],
        [run_ids[i] for i in index],
        [provers[i] for i in index],
    )


def encoder_scorer(args, device):
    from train import encode_head_tail
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    max_length = args.max_length or 8192
    tokenizer = AutoTokenizer.from_pretrained(args.model, cache_dir=args.cache_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        cache_dir=args.cache_dir,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation="flash_attention_2" if device.type == "cuda" else "sdpa",
    ).to(device).eval()

    def score(batch: list[str]) -> np.ndarray:
        inputs = encode_head_tail(tokenizer, batch, max_length=max_length)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits.float()
        return torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()

    return score


def one_token_scorer(args, device):
    from lean_validity_one_token import make_bounded_prompt, verdict_token_ids
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cutoff_len = args.max_length or 32768
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, cache_dir=args.cache_dir, fix_mistral_regex=False
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    true_id, false_id = verdict_token_ids(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        cache_dir=args.cache_dir,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation="flash_attention_2" if device.type == "cuda" else "sdpa",
    ).to(device).eval()

    def score(batch: list[str]) -> np.ndarray:
        prompts = [
            make_bounded_prompt(source, tokenizer, cutoff_len=cutoff_len).text
            for source in batch
        ]
        inputs = tokenizer(
            prompts, add_special_tokens=False, padding=True, return_tensors="pt"
        ).to(device)
        with torch.inference_mode():
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :]
        binary = logits[:, [false_id, true_id]].float()
        return torch.softmax(binary, dim=-1)[:, 1].cpu().numpy()

    return score


def feedback_scores(args, sources: list[str]) -> np.ndarray:
    """Generate feedback with vLLM and apply the audited validity rule."""
    sys.path.insert(0, str(HERE.parent / "feedback_generator"))
    from feedback_validity import classify_generated_feedback
    from predict_feedback_validity import VERDICT_STOPS, format_source
    from vllm import LLM, SamplingParams

    speculative = (
        {
            "method": "ngram",
            "num_speculative_tokens": args.ngram_spec,
            "prompt_lookup_max": 8,
            "prompt_lookup_min": 2,
        }
        if args.ngram_spec > 0
        else None
    )
    llm = LLM(
        model=args.model,
        tokenizer=args.model,
        tensor_parallel_size=1,
        dtype="bfloat16",
        quantization=args.quantization,
        max_model_len=args.max_length or 32768,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=True,
        trust_remote_code=False,
        seed=0,
        disable_log_stats=True,
        speculative_config=speculative,
    )
    # The model annotates the whole program, so the output is longer than the
    # input and there is no early verdict to stop on. max_model_len covers
    # prompt+output together, so a flat max_tokens would overflow the window on
    # long programs; give each request whatever the window leaves it.
    prompts = [format_source(source) for source in sources]
    window = args.max_length or 32768
    tokenizer = llm.get_tokenizer()
    budgets = []
    prompt_lengths = []
    starved = 0
    for prompt in prompts:
        prompt_tokens = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        prompt_lengths.append(prompt_tokens)
        budget = max(1, min(args.max_new_tokens, window - prompt_tokens - 8))
        if budget < 2048:
            starved += 1
        budgets.append(budget)
    if starved:
        print(
            f"  note: {starved:,}/{len(prompts):,} prompts leave under 2048 output "
            f"tokens; those verdicts come from partial feedback",
            flush=True,
        )
    sampling = [
        SamplingParams(
            n=args.n_samples,
            temperature=args.temperature,
            max_tokens=budget,
            stop=VERDICT_STOPS,
            include_stop_str_in_output=True,
            seed=0,
        )
        for budget in budgets
    ]
    # A prompt that alone exceeds the window cannot be submitted at all (vLLM
    # rejects it at request-add time). Nothing can be generated for it, so the
    # truncation policy decides its verdict directly.
    oversized = {i for i, n in enumerate(prompt_lengths) if n > window - 9}
    if oversized:
        print(
            f"  note: {len(oversized):,}/{len(prompts):,} prompts exceed the "
            f"{window}-token window before any output; scored as "
            f"{args.truncated_policy} without generation",
            flush=True,
        )
    fit = [i for i in range(len(prompts)) if i not in oversized]
    started = time.perf_counter()
    fit_outputs = llm.generate([prompts[i] for i in fit], [sampling[i] for i in fit])
    elapsed = time.perf_counter() - started
    outputs_by_position = dict(zip(fit, fit_outputs))

    scores = np.zeros(len(sources), dtype=np.float64)
    truncated_samples = 0
    total_samples = 0
    generated_tokens = 0
    records = []
    for position in range(len(prompts)):
        output = outputs_by_position.get(position)
        if output is None:
            is_valid = args.truncated_policy == "valid"
            scores[position] = float(is_valid)
            truncated_samples += 1
            total_samples += 1
            if args.save_generations is not None:
                records.append(
                    {
                        "position": position,
                        "source_chars": len(sources[position]),
                        "prompt_tokens": int(prompt_lengths[position]),
                        "score": scores[position],
                        "samples": [{
                            "raw_is_valid": False,
                            "scored_is_valid": is_valid,
                            "finish_reason": "prompt_overflow",
                            "tokens": 0,
                            "method": "prompt_overflow",
                            "has_error_feedback": False,
                            "has_terminal_proof_state": False,
                            "feedback_block_count": 0,
                            "explicit_verdict_count": 0,
                        }],
                        "generated": "",
                    }
                )
            continue
        votes = []
        per_sample = []
        for completion in output.outputs:
            verdict = classify_generated_feedback(completion.text)
            hit_cap = completion.finish_reason == "length"
            is_valid = verdict.is_valid
            if hit_cap and args.truncated_policy == "invalid":
                is_valid = False
            elif hit_cap and args.truncated_policy == "valid":
                is_valid = True
            votes.append(float(is_valid))
            truncated_samples += int(hit_cap)
            total_samples += 1
            generated_tokens += len(completion.token_ids)
            per_sample.append(
                {
                    "raw_is_valid": verdict.is_valid,
                    "scored_is_valid": is_valid,
                    "finish_reason": completion.finish_reason,
                    "tokens": len(completion.token_ids),
                    "method": verdict.method,
                    "has_error_feedback": verdict.has_error_feedback,
                    "has_terminal_proof_state": verdict.has_terminal_proof_state,
                    "feedback_block_count": verdict.feedback_block_count,
                    "explicit_verdict_count": verdict.explicit_verdict_count,
                }
            )
        # With n>1 this is P(valid); with n=1 it is the hard 0/1 label.
        scores[position] = float(np.mean(votes))
        if args.save_generations is not None:
            records.append(
                {
                    "position": position,
                    "source_chars": len(sources[position]),
                    "prompt_tokens": int(prompt_lengths[position]),
                    "score": scores[position],
                    "samples": per_sample,
                    # Only the first sample's text, to bound file size.
                    "generated": output.outputs[0].text,
                }
            )
    print(
        f"  generated {generated_tokens:,} tokens for {len(sources):,} rows "
        f"({total_samples:,} samples) in {elapsed:.1f}s "
        f"= {len(sources) / elapsed:.2f} rows/s, "
        f"{generated_tokens / elapsed:,.0f} tok/s",
        flush=True,
    )
    if truncated_samples:
        print(
            f"  note: {truncated_samples:,}/{total_samples:,} samples hit the token cap "
            f"(scored as {args.truncated_policy})",
            flush=True,
        )
    if args.timing_output is not None:
        args.timing_output.parent.mkdir(parents=True, exist_ok=True)
        args.timing_output.write_text(
            json.dumps(
                {
                    "rows": len(sources),
                    "samples": total_samples,
                    "generated_tokens": generated_tokens,
                    "generate_seconds": elapsed,
                    "rows_per_second": len(sources) / elapsed,
                    "tokens_per_second": generated_tokens / elapsed,
                    "truncated_samples": truncated_samples,
                    "temperature": args.temperature,
                    "n_samples": args.n_samples,
                    "ngram_spec": args.ngram_spec,
                    "quantization": args.quantization,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    if args.save_generations is not None:
        args.save_generations.parent.mkdir(parents=True, exist_ok=True)
        with args.save_generations.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return scores


def metrics_from(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    binary_scores: bool = False,
    threshold: float = 0.5,
) -> dict:
    from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score

    predictions = (probabilities >= threshold).astype(np.int64)
    total = len(labels)
    accuracy = float((predictions == labels).mean())
    positives = labels.mean()
    result = {
        "samples": total,
        "accept_threshold": threshold,
        "valid_fraction": float(positives),
        "majority_baseline_accuracy": float(max(positives, 1 - positives)),
        "accuracy": accuracy,
        "accuracy_standard_error": float(np.sqrt(accuracy * (1 - accuracy) / total)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "brier": float(((probabilities - labels) ** 2).mean()),
        "mean_predicted_valid": float(probabilities.mean()),
    }
    if 0 < labels.sum() < total:
        # A hard 0/1 predictor has no ranking to measure; reporting AUROC for it
        # would invite comparison against models that emit real probabilities.
        if not binary_scores:
            result["auroc"] = float(roc_auc_score(labels, probabilities))
        for name, mask, target in (
            ("valid", predictions == 1, 1),
            ("invalid", predictions == 0, 0),
        ):
            actual = labels == target
            precision = float((labels[mask] == target).mean()) if mask.any() else 0.0
            recall = float((predictions[actual] == target).mean()) if actual.any() else 0.0
            result[f"{name}_precision"] = precision
            result[f"{name}_recall"] = recall
    if binary_scores:
        result["binary_scores"] = True
        return result
    result["threshold_sweep"] = [
        {
            "threshold": threshold,
            "kept_fraction": float((probabilities >= threshold).mean()),
            "precision": float(labels[probabilities >= threshold].mean())
            if (probabilities >= threshold).any()
            else None,
            "recall": float(labels[probabilities >= threshold].sum() / labels.sum())
            if labels.sum()
            else None,
        }
        for threshold in (0.5, 0.7, 0.9, 0.95, 0.99)
    ]
    return result


def report(
    args, labels, merged, benchmarks, run_ids, provers, *, binary_scores=False
) -> dict:
    threshold = args.accept_threshold
    result = {
        "model": args.model,
        "family": args.family,
        "data": str(args.data),
        "benchmark_filter": args.benchmark,
        "buckets": args.buckets,
        **metrics_from(labels, merged, binary_scores=binary_scores, threshold=threshold),
    }
    # Base rates differ enormously between benchmarks (miniF2F ~0.6 valid,
    # ProofNet ~0.04), so a single pooled number hides more than it shows.
    for field, values in (
        ("per_benchmark", benchmarks),
        ("per_run", run_ids),
        ("per_prover", provers),
    ):
        groups: dict[str, dict] = {}
        for name in sorted(set(values)):
            mask = np.array([value == name for value in values])
            if mask.sum() < 2:
                continue
            groups[name] = metrics_from(
                labels[mask], merged[mask], binary_scores=binary_scores, threshold=threshold
            )
            groups[name].pop("threshold_sweep", None)
        result[field] = groups

    print(
        f"\nOVERALL  n={result['samples']:,}  valid={result['valid_fraction']:.4f}  "
        f"baseline={result['majority_baseline_accuracy']:.4f}\n"
        f"  acc={result['accuracy']:.4f}  macro_f1={result['macro_f1']:.4f}  "
        f"mcc={result['mcc']:.4f}  auroc={result.get('auroc', float('nan')):.4f}",
        flush=True,
    )
    for name, group in [*result["per_benchmark"].items(), *result["per_prover"].items()]:
        print(
            f"  [{name}] n={group['samples']:,} valid={group['valid_fraction']:.4f} "
            f"acc={group['accuracy']:.4f} mcc={group['mcc']:.4f} "
            f"auroc={group.get('auroc', float('nan')):.4f}",
            flush=True,
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run_sharded(args) -> None:
    """Data-parallel path: one process per GPU, no torch.distributed."""
    sources, labels, benchmarks, run_ids, provers = load_rows(args)

    if args.merge is not None:
        merged = np.full(len(sources), np.nan, dtype=np.float64)
        for index in range(args.merge):
            payload = np.load(args.output.with_suffix(f".rank{index}.npz"))
            merged[payload["indices"]] = payload["probabilities"]
        missing = int(np.isnan(merged).sum())
        if missing:
            raise SystemExit(f"{missing:,} rows missing across {args.merge} shards")
        if args.save_predictions:
            np.save(args.save_predictions, merged)
        # Multi-sample regimes yield real probabilities; deciding from the
        # family name would suppress AUROC for exactly the runs that have it.
        report(
            args,
            labels,
            merged,
            benchmarks,
            run_ids,
            provers,
            binary_scores=bool(np.isin(merged, (0.0, 1.0)).all()),
        )
        return

    index, _, total = args.shard.partition("/")
    index, total = int(index), int(total)
    positions = list(range(index, len(sources), total))
    print(f"shard {index}/{total}: {len(positions):,} rows", flush=True)
    scores = feedback_scores(args, [sources[i] for i in positions])
    shard_path = args.output.with_suffix(f".rank{index}.npz")
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        shard_path,
        indices=np.array(positions, dtype=np.int64),
        probabilities=scores,
    )
    print(f"wrote {shard_path}", flush=True)


def main() -> None:
    args = parse_args()
    # The vLLM family only exists on the sharded path; without this guard
    # --family feedback silently falls through to the one-token scorer and
    # produces plausible metrics from the wrong model.
    if args.family == "feedback" and not (args.shard or args.merge is not None):
        raise SystemExit("--family feedback requires --shard i/N or --merge N")
    if args.family != "feedback" and (args.shard or args.merge is not None):
        raise SystemExit("--shard/--merge is for the vLLM feedback family only")
    if args.shard or args.merge is not None:
        if args.output is None:
            raise SystemExit("--shard/--merge require --output")
        run_sharded(args)
        return
    rank, local_rank, world_size = setup_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    sources, labels, benchmarks, run_ids, provers = load_rows(args)
    if rank == 0:
        print(f"Scoring {len(sources):,} rows on {world_size} process(es)", flush=True)

    shard = list(range(rank, len(sources), world_size))
    score = (encoder_scorer if args.family == "encoder" else one_token_scorer)(args, device)

    shard_path = None
    if args.output is not None:
        shard_path = args.output.with_suffix(f".rank{rank}.npz")
        shard_path.parent.mkdir(parents=True, exist_ok=True)

    probabilities = np.zeros(len(shard), dtype=np.float64)
    for start in range(0, len(shard), args.batch_size):
        chunk = shard[start : start + args.batch_size]
        probabilities[start : start + len(chunk)] = score([sources[i] for i in chunk])
        done = start + len(chunk)
        if start % (args.batch_size * 25) == 0:
            if rank == 0:
                print(f"  {start:,}/{len(shard):,}", flush=True)
            # Checkpoint the shard so an interruption costs minutes, not hours.
            if shard_path is not None:
                np.savez(
                    shard_path,
                    indices=np.array(shard[:done], dtype=np.int64),
                    probabilities=probabilities[:done],
                )
    if shard_path is not None:
        np.savez(
            shard_path,
            indices=np.array(shard, dtype=np.int64),
            probabilities=probabilities,
        )

    if world_size > 1:
        gathered: list[tuple] = [None] * world_size  # type: ignore[list-item]
        try:
            dist.all_gather_object(gathered, (shard, probabilities.tolist()))
        except Exception as error:  # noqa: BLE001 - fall back to the shard files
            print(f"[rank {rank}] gather failed ({error}); using shard files", flush=True)
            if args.output is None:
                raise
            gathered = []
            for other in range(world_size):
                payload = np.load(args.output.with_suffix(f".rank{other}.npz"))
                gathered.append(
                    (payload["indices"].tolist(), payload["probabilities"].tolist())
                )
    else:
        gathered = [(shard, probabilities.tolist())]

    if rank == 0:
        merged = np.full(len(sources), np.nan, dtype=np.float64)
        for indices, values in gathered:
            merged[np.array(indices, dtype=np.int64)] = np.array(values)
        uncovered = int(np.isnan(merged).sum())
        if uncovered:
            raise SystemExit(
                f"{uncovered:,} rows were never scored; refusing to report metrics"
            )
        result = {
            "model": args.model,
            "family": args.family,
            "data": str(args.data),
            "benchmark_filter": args.benchmark,
            "buckets": args.buckets,
            **metrics_from(labels, merged, threshold=args.accept_threshold),
        }
        # Base rates differ enormously between benchmarks (miniF2F ~0.6 valid,
        # ProofNet ~0.04), so a single pooled number hides more than it shows.
        for field, values in (
            ("per_benchmark", benchmarks),
            ("per_run", run_ids),
            ("per_prover", provers),
        ):
            groups: dict[str, dict] = {}
            for name in sorted(set(values)):
                mask = np.array([value == name for value in values])
                if mask.sum() < 2:
                    continue
                groups[name] = metrics_from(
                    labels[mask], merged[mask], threshold=args.accept_threshold
                )
                groups[name].pop("threshold_sweep", None)
            result[field] = groups
        print(
            f"\nOVERALL  n={result['samples']:,}  valid={result['valid_fraction']:.4f}  "
            f"baseline={result['majority_baseline_accuracy']:.4f}\n"
            f"  acc={result['accuracy']:.4f}  macro_f1={result['macro_f1']:.4f}  "
            f"mcc={result['mcc']:.4f}  auroc={result.get('auroc', float('nan')):.4f}",
            flush=True,
        )
        for name, group in [*result["per_benchmark"].items(), *result["per_prover"].items()]:
            print(
                f"  [{name}] n={group['samples']:,} valid={group['valid_fraction']:.4f} "
                f"acc={group['accuracy']:.4f} mcc={group['mcc']:.4f} "
                f"auroc={group.get('auroc', float('nan')):.4f}",
                flush=True,
            )
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if args.save_predictions:
            np.save(args.save_predictions, merged)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
