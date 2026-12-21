#!/usr/bin/env python3
"""GRPO step grading with the two-stage evaluator, both models resident.

Same protocol as grpo_step_timing.py (steps, sampling, 128 rollouts per GPU,
step wall = slowest shard), but each GPU keeps BOTH models loaded: the 8B
classifier gates all 128 rollouts, then the 4B feedback model (speculation on)
generates only for gate-positives. No per-step model swap. Verdict is the
conjunction; per-row verdicts are saved for the hybrid-protocol simulation.

The saved GRPO training rollouts these scripts read (one <step>.jsonl per step,
written to trainer.rollout_data_dir by the GRPO launchers) are not released;
--rollouts-dir must point at rollouts of your own run.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "lean_compilation_models" / "feedback_generator"))
sys.path.insert(0, str(HERE.parents[2] / "lean_compilation_models" / "qwen_one_token"))

from grpo_step_timing import load_step, sample_groups  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gate-model", default="EPFL-LARA/lean-one-token-qwen3-8b")
    parser.add_argument("--feedback-model", default="EPFL-LARA/lean-feedback-qwen3-4b")
    parser.add_argument("--rollouts-dir", type=Path, required=True,
                        help="Directory of saved GRPO rollouts, <step>.jsonl (not released).")
    parser.add_argument("--steps", type=int, nargs="+", default=[20, 21, 22, 23])
    parser.add_argument("--per-step", type=int, default=512)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--group", type=int, required=True)
    parser.add_argument("--gate-batch-size", type=int, default=4)
    parser.add_argument("--gate-threshold", type=float, default=0.5)
    parser.add_argument("--ngram-spec", type=int, default=8)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    from feedback_validity import classify_generated_feedback
    from lean_validity_one_token import make_bounded_prompt, verdict_token_ids
    from predict_feedback_validity import VERDICT_STOPS, format_source
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams

    load_start = time.perf_counter()
    # vLLM first so its memory fraction is computed on a mostly-empty GPU.
    llm = LLM(
        model=args.feedback_model, tokenizer=args.feedback_model,
        tensor_parallel_size=1, dtype="bfloat16", max_model_len=32768,
        gpu_memory_utilization=0.45, max_num_seqs=96,
        enable_prefix_caching=True, trust_remote_code=False, seed=0,
        disable_log_stats=True,
        speculative_config={"method": "ngram",
                            "num_speculative_tokens": args.ngram_spec,
                            "prompt_lookup_max": 8, "prompt_lookup_min": 2}
        if args.ngram_spec else None,
    )
    fb_tokenizer = llm.get_tokenizer()
    gate_tokenizer = AutoTokenizer.from_pretrained(args.gate_model, cache_dir=args.cache_dir,
                                                   fix_mistral_regex=False)
    gate_tokenizer.padding_side = "left"
    if gate_tokenizer.pad_token_id is None:
        gate_tokenizer.pad_token_id = gate_tokenizer.eos_token_id
    true_id, false_id = verdict_token_ids(gate_tokenizer)
    gate = AutoModelForCausalLM.from_pretrained(
        args.gate_model, cache_dir=args.cache_dir, dtype=torch.bfloat16,
        attn_implementation="flash_attention_2").cuda().eval()
    load_seconds = time.perf_counter() - load_start

    result = {"group": args.group, "mode": "cascade-resident",
              "load_seconds": load_seconds, "steps": []}
    for step in args.steps:
        rows = load_step(args, step)
        group = list(sample_groups(args, step)[args.group])
        sources = [rows[i]["clean_lean_code"] for i in group]

        start = time.perf_counter()
        probs = np.zeros(len(sources))
        for lo in range(0, len(sources), args.gate_batch_size):
            batch = sources[lo:lo + args.gate_batch_size]
            texts = [make_bounded_prompt(s, gate_tokenizer, cutoff_len=32768).text for s in batch]
            inputs = gate_tokenizer(texts, add_special_tokens=False, padding=True,
                                    return_tensors="pt").to("cuda")
            with torch.inference_mode():
                logits = gate(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :]
            binary = logits[:, [false_id, true_id]].float()
            probs[lo:lo + len(batch)] = torch.softmax(binary, dim=-1)[:, 1].cpu().numpy()
        gate_wall = time.perf_counter() - start

        escalated = [k for k, p in enumerate(probs) if p >= args.gate_threshold]
        prompts, sampling, kept = [], [], []
        for k in escalated:
            text = format_source(sources[k])
            count = len(fb_tokenizer(text, add_special_tokens=False)["input_ids"])
            if count > 32768 - 9:
                continue
            kept.append(k)
            prompts.append(text)
            sampling.append(SamplingParams(
                n=1, temperature=0.0, max_tokens=max(1, min(16384, 32768 - count - 8)),
                stop=VERDICT_STOPS, include_stop_str_in_output=True, seed=0))
        fb_start = time.perf_counter()
        outputs = llm.generate(prompts, sampling, use_tqdm=False)
        fb_wall = time.perf_counter() - fb_start
        wall = time.perf_counter() - start

        verdicts = np.zeros(len(sources), dtype=bool)
        for k, out in zip(kept, outputs):
            completion = out.outputs[0]
            ok = classify_generated_feedback(completion.text).is_valid
            if completion.finish_reason == "length":
                ok = False
            verdicts[k] = ok

        per_row = [{"index": int(i), "verdict": bool(verdicts[k]),
                    "gate_prob": float(probs[k]),
                    "lean_verified": float(rows[i].get("lean_verified", 0.0)),
                    "lean_status": rows[i].get("lean_status")}
                   for k, i in enumerate(group)]
        result["steps"].append({"step": step, "rows": len(sources),
                                "escalated": len(kept),
                                "gate_wall_seconds": gate_wall,
                                "feedback_wall_seconds": fb_wall,
                                "wall_seconds": wall, "per_row": per_row})
        print(f"group {args.group} step {step}: gate {gate_wall:.1f}s + "
              f"4B({len(kept)}) {fb_wall:.1f}s = {wall:.1f}s", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
