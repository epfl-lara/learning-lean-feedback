#!/usr/bin/env python3
"""Generate compiler feedback with vLLM and emit binary Lean validity JSONL.

Defaults to the released feedback model EPFL-LARA/lean-feedback-qwen3-4b. Each
program is sent as raw text followed by two newlines (format_source, no chat
template) and annotated with one greedy trace. The verdict follows
feedback_validity.py: an error marker or a terminal proof-state block means
invalid and the last explicit validity tag overrides. A generation stopped at
the output-token limit, or an input too long for the context window, is invalid.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

try:
    from .feedback_validity import classify_generated_feedback, predict_validity
except ImportError:  # Direct execution from this directory.
    from feedback_validity import classify_generated_feedback, predict_validity


DEFAULT_MODEL = "EPFL-LARA/lean-feedback-qwen3-4b"
VERDICT_STOPS = [r"\lean4_valid{True}", r"\lean4_valid{False}"]


def format_source(source_code: str) -> str:
    """Match the empty-template SFT prompt: source followed by two newlines."""
    return str(source_code).rstrip() + "\n\n"


def output_token_budget(
    prompt_tokens: int, *, max_model_len: int, max_new_tokens: int
) -> int | None:
    """Output tokens one request may generate; None if its prompt fills the window.

    The model annotates the whole program, so the output is longer than the
    input and there is no early verdict to stop on. max_model_len covers prompt
    and output together, so a flat max_tokens would overflow the window on long
    programs; each request gets what the window leaves, up to max_new_tokens.
    vLLM rejects a prompt that alone fills the window, so such an input is
    scored invalid without generation (as in the benchmark harness).
    """
    if prompt_tokens > max_model_len - 9:
        return None
    return max(1, min(max_new_tokens, max_model_len - prompt_tokens - 8))


def _visible_gpu_count() -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        return max(1, len([item for item in visible.split(",") if item.strip()]))
    import torch

    return max(1, torch.cuda.device_count())


def _read_sources(paths: list[Path]) -> list[tuple[str, str]]:
    if paths:
        return [(str(path), path.read_text()) for path in paths]
    if sys.stdin.isatty():
        raise SystemExit("Pass one or more Lean files, or pipe Lean source on stdin.")
    return [("stdin", sys.stdin.read())]


def _shutdown_vllm(llm: object) -> None:
    engine = getattr(llm, "llm_engine", None)
    core = getattr(engine, "engine_core", None)
    if core is not None and hasattr(core, "shutdown"):
        core.shutdown()
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except (ImportError, RuntimeError):
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="Lean source files; stdin if omitted")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, help="Write JSONL here instead of stdout")
    parser.add_argument("--tensor-parallel-size", type=int)
    parser.add_argument("--max-model-len", type=int, default=32_768)
    parser.add_argument("--max-new-tokens", type=int, default=16_384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--include-generated-feedback", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sources = _read_sources(args.files)

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model,
        tokenizer=args.model,
        tensor_parallel_size=args.tensor_parallel_size or _visible_gpu_count(),
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=max(1, min(16, len(sources))),
        enable_prefix_caching=True,
        trust_remote_code=False,
        seed=0,
        disable_log_stats=True,
    )

    try:
        tokenizer = llm.get_tokenizer()
        prompts = [format_source(source) for _, source in sources]
        prompt_lengths = [
            len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) for prompt in prompts
        ]
        budgets = [
            output_token_budget(
                length, max_model_len=args.max_model_len, max_new_tokens=args.max_new_tokens
            )
            for length in prompt_lengths
        ]
        fit = [index for index, budget in enumerate(budgets) if budget is not None]
        sampling = [
            SamplingParams(
                n=1,
                temperature=0.0,
                max_tokens=budgets[index],
                stop=VERDICT_STOPS,
                include_stop_str_in_output=True,
                seed=0,
            )
            for index in fit
        ]
        outputs = llm.generate([prompts[index] for index in fit], sampling) if fit else []
        by_position = dict(zip(fit, outputs, strict=True))
        records = []
        for index, (name, _) in enumerate(sources):
            if index not in by_position:
                # Too long to submit: scored invalid without generation.
                record: dict[str, object] = {
                    "source": name,
                    **classify_generated_feedback("").to_dict(),
                    "is_valid": predict_validity("", finish_reason="prompt_overflow"),
                    "method": "prompt_overflow",
                    "generated_tokens": 0,
                    "finish_reason": "prompt_overflow",
                    "prompt_tokens": prompt_lengths[index],
                }
                if args.include_generated_feedback:
                    record["prediction"] = ""
                records.append(record)
                continue
            completion = by_position[index].outputs[0]
            generated = completion.text
            record = {
                "source": name,
                **classify_generated_feedback(generated).to_dict(),
                # Overrides the trace verdict when generation hit the output limit.
                "is_valid": predict_validity(generated, finish_reason=completion.finish_reason),
                "generated_tokens": len(completion.token_ids),
                "finish_reason": completion.finish_reason,
                "prompt_tokens": prompt_lengths[index],
            }
            if args.include_generated_feedback:
                record["prediction"] = generated
            records.append(record)
    finally:
        _shutdown_vllm(llm)

    rendered = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    else:
        sys.stdout.write(rendered)


if __name__ == "__main__":
    main()
