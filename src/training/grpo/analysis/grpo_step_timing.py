#!/usr/bin/env python3
"""Time learned reward scoring at real GRPO sharding: 128 rollouts per GPU.

A GRPO step's reward phase ends when the slowest shard finishes. This measures
that quantity for the 4B grader: for each selected training step, 512 rollouts
are sampled (seeded) from the step's 1,024 and split into 4 groups of 128; one
process per GPU scores its group and records the wall. Step scoring time is
the max over groups. Rollout records carry the real Lean pipeline's own
timings for the same rollouts, so ``aggregate`` prints both sides.

Inputs are ``clean_lean_code`` --- the exact program the reward pipeline
verified, in the model's native header format. Accuracy is not measured here.

Run one worker per GPU (CUDA_VISIBLE_DEVICES set outside):
  python3 grpo_step_timing.py --rollouts-dir <rollouts> --group <g> --output <out>/grpo_step_gpu<g>.json
then:
  python3 grpo_step_timing.py --rollouts-dir <rollouts> --aggregate '<out>/grpo_step_gpu*.json'

The saved GRPO training rollouts these scripts read (one <step>.jsonl per step,
written to trainer.rollout_data_dir by the GRPO launchers) are not released;
--rollouts-dir must point at rollouts of your own run.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "lean_compilation_models" / "feedback_generator"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="EPFL-LARA/lean-feedback-qwen3-4b")
    parser.add_argument("--rollouts-dir", type=Path, required=True,
                        help="Directory of saved GRPO rollouts, <step>.jsonl (not released).")
    parser.add_argument("--steps", type=int, nargs="+", default=[20, 21, 22, 23])
    parser.add_argument("--per-step", type=int, default=512)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--group", type=int, default=None, help="Which group (= GPU) this worker scores.")
    parser.add_argument("--ngram-spec", type=int, default=8)
    parser.add_argument("--quantization", default=None, choices=[None, "fp8"])
    parser.add_argument("--max-num-seqs", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--aggregate", nargs="*", default=None,
                        help="Worker output globs; print step stats and exit.")
    args = parser.parse_args()
    if args.aggregate is None and args.output is None:
        parser.error("--output is required unless --aggregate is given")
    return args


def sample_groups(args, step: int) -> list[list[int]]:
    rng = np.random.default_rng(args.seed + step)
    picked = rng.choice(1024, size=args.per_step, replace=False)
    return np.array_split(picked, args.per_step // args.group_size)


def load_step(args, step: int) -> list[dict]:
    with (args.rollouts_dir / f"{step}.jsonl").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def aggregate(args) -> None:
    workers = []
    for pattern in args.aggregate:
        for path in sorted(glob.glob(pattern)):
            workers.append(json.load(open(path)))
    steps = sorted({s["step"] for w in workers for s in w["steps"]})
    print(f"{len(workers)} workers, steps {steps} "
          f"(spec={workers[0]['ngram_spec']}, quant={workers[0]['quantization']})")
    step_walls = []
    for step in steps:
        walls = [s["wall_seconds"] for w in workers for s in w["steps"] if s["step"] == step]
        skipped = sum(s["oversized_skipped"] for w in workers for s in w["steps"] if s["step"] == step)
        step_walls.append(max(walls))
        rows = load_step(args, step)
        sampled = [rows[i] for g in sample_groups(args, step) for i in g]
        verify = np.array([r["lean_verify_s"] for r in sampled])
        total = np.array([r["lean_total_s"] for r in sampled])
        starts = np.array([r["reward_request_started_unix_ns"] for r in rows], dtype=float)
        ends = np.array([r["reward_request_finished_unix_ns"] for r in rows], dtype=float)
        lean_wall = (ends.max() - starts.min()) / 1e9
        print(f"step {step}: grader walls/GPU {sorted(round(w,1) for w in walls)} "
              f"-> step={max(walls):.1f}s (skipped {skipped}) | real Lean same rollouts: "
              f"verify mean {verify.mean():.1f}s p90 {np.percentile(verify,90):.1f}s "
              f"max {verify.max():.1f}s; pipeline total mean {total.mean():.1f}s "
              f"max {total.max():.1f}s; actual step reward wall {lean_wall:.0f}s")
    arr = np.array(step_walls)
    print(f"\ngrader step-scoring wall over {len(arr)} steps: "
          f"mean {arr.mean():.1f}s  max {arr.max():.1f}s "
          f"(= per-GPU batch of {args.group_size}; one-time model load excluded)")

    # ---- accuracy and trace quality on the same rollouts ----
    entries = [e for w in workers for s in w["steps"] for e in s.get("per_row", [])]
    if not entries:
        return
    censored_statuses = {"lean_timeout", "lean_infra_failed", "no_lean_code"}
    labeled = [e for e in entries if e["lean_status"] not in censored_statuses]
    censored = [e for e in entries if e["lean_status"] in censored_statuses]
    verdicts = np.array([e["verdict"] for e in labeled])
    lean = np.array([e["lean_verified"] > 0.5 for e in labeled])
    from sklearn.metrics import matthews_corrcoef
    print(f"\ngrader vs real Lean on {len(labeled):,} labeled rollouts "
          f"(valid rate {lean.mean():.3f}): acc={float((verdicts==lean).mean()):.4f} "
          f"mcc={matthews_corrcoef(lean, verdicts):.4f} "
          f"valid-recall={float(verdicts[lean].mean()):.4f} "
          f"fpr={float(verdicts[~lean].mean()):.4f}")
    if censored:
        cv = np.array([e["verdict"] for e in censored])
        print(f"censored rollouts ({len(censored)}: timeout/infra/no-code): "
              f"grader calls {float(cv.mean()):.3f} valid")
    scored = [e for e in entries if "quality" in e]
    if scored:
        keys = sorted(scored[0]["quality"])
        means = {k: float(np.mean([e["quality"][k] for e in scored])) for k in keys}
        print(f"grader trace quality vs canonical annotation (n={len(scored):,}): "
              + "  ".join(f"{k}={v:.3f}" for k, v in means.items() if "f1" in k or "presence" in k))
        # the policy's own inline feedback quality on the same sampled rollouts
        policy = []
        for step in steps:
            rows = load_step(args, step)
            for g in sample_groups(args, step):
                for i in g:
                    r = rows[i]
                    if r.get("feedback_quality_scored"):
                        policy.append(r["feedback_quality_block_f1"])
        if policy:
            print(f"policy's own inline feedback block F1 on the same rollouts "
                  f"(n={len(policy):,}): {float(np.mean(policy)):.3f}")


def main() -> None:
    args = parse_args()
    if args.aggregate is not None:
        aggregate(args)
        return

    from predict_feedback_validity import VERDICT_STOPS, format_source
    from vllm import LLM, SamplingParams

    load_start = time.perf_counter()
    llm = LLM(
        model=args.model, tokenizer=args.model, tensor_parallel_size=1,
        dtype="bfloat16", quantization=args.quantization, max_model_len=32768,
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

    result = {"group": args.group, "ngram_spec": args.ngram_spec,
              "quantization": args.quantization, "load_seconds": load_seconds,
              "steps": []}
    for step in args.steps:
        rows = load_step(args, step)
        group = sample_groups(args, step)[args.group]
        prompts, sampling, skipped, kept = [], [], 0, []
        for i in group:
            text = format_source(rows[i]["clean_lean_code"])
            count = len(tokenizer(text, add_special_tokens=False)["input_ids"])
            if count > 32768 - 9:
                skipped += 1
                continue
            kept.append(i)
            prompts.append(text)
            sampling.append(SamplingParams(
                n=1, temperature=0.0, max_tokens=max(1, min(16384, 32768 - count - 8)),
                stop=VERDICT_STOPS, include_stop_str_in_output=True, seed=0))
        start = time.perf_counter()
        outputs = llm.generate(prompts, sampling, use_tqdm=False)
        wall = time.perf_counter() - start
        tokens = sum(len(o.outputs[0].token_ids) for o in outputs)

        # Post-timing scoring: verdict vs the real Lean outcome recorded in the
        # rollout, and predicted-trace quality vs the canonical annotation.
        from feedback_quality import feedback_quality
        from feedback_validity import classify_generated_feedback
        per_row = []
        output_iter = iter(outputs)
        for i in kept:
            completion = next(output_iter).outputs[0]
            verdict = classify_generated_feedback(completion.text).is_valid
            if completion.finish_reason == "length":
                verdict = False
            row = rows[i]
            entry = {"index": int(i), "verdict": bool(verdict),
                     "lean_verified": float(row.get("lean_verified", 0.0)),
                     "lean_status": row.get("lean_status")}
            gold = row.get("canonical_annotated_code")
            if row.get("has_canonical_feedback") and isinstance(gold, str) and gold.strip():
                entry["quality"] = {k: v for k, v in
                                    dict(feedback_quality(completion.text, gold)).items()
                                    if isinstance(v, (int, float))}
            per_row.append(entry)

        result["steps"].append({"step": step, "rows": len(prompts),
                                "oversized_skipped": skipped,
                                "wall_seconds": wall, "generated_tokens": tokens,
                                "per_row": per_row})
        print(f"group {args.group} step {step}: {len(prompts)} rollouts in "
              f"{wall:.1f}s ({tokens:,} tokens)", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
