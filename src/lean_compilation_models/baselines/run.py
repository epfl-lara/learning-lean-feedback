#!/usr/bin/env python3
"""Sample the Lean evaluator benchmark and run a zero-shot validity baseline.

``sample`` writes the 2,004 programs of the feedback-quality sample (334 per
prover-label cell, seed 42; see evaluator_benchmark/cascade_sample_audit.py).
``infer`` asks one pinned off-the-shelf model whether Lean accepts each program
and writes its predictions and a summary into the output directory; score.py
then resolves verdicts written in prose.

  python3 run.py sample ../evaluator_benchmark/data/lean_evaluator_benchmark.parquet sample.jsonl
  python3 run.py infer goedel sample.jsonl out/
  python3 run.py infer qwen sample.jsonl out/ --tensor-parallel-size 2
  python3 score.py --sample sample.jsonl --predictions out/ --output out/results.json
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evaluator_benchmark"))


MODELS = {
    "goedel": ("Goedel-LM/Goedel-Prover-V2-8B", "dfd02e6271a58375dfbf3ece0175277cf6b6a89a"),
    "qwen": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
}
SEED = 42
ROWS_PER_CELL = 334
MAX_NEW_TOKENS = 4096
PROMPT = """Is this Lean 4.15.0 program valid as written? A valid program is accepted by Lean with the given imports and has complete proofs. Compilation errors, unsolved goals, and proof placeholders such as `sorry` or `admit` make it invalid. Other warnings are allowed.

```lean
{source}
```

Give your final answer on a line by itself as a single word, VALID or INVALID."""


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def sample_rows(parquet, output):
    import pyarrow.parquet as pq
    from cascade_sample_audit import select_feedback_sample

    table = pq.read_table(parquet)
    metadata = table.select(["bucket", "prover_model", "label"]).to_pylist()
    selected = select_feedback_sample(metadata, per_cell=ROWS_PER_CELL, seed=SEED)
    rows = table.take(selected).to_pylist()
    for index, row in zip(selected, rows, strict=True):
        row["parquet_row"] = index
    write_jsonl(output, rows)
    print(f"Wrote {len(rows)} programs to {output}")


def parse_verdict(completion):
    final = completion.rsplit("</think>", maxsplit=1)[-1]
    if "<think>" in final:
        return None
    final = final.strip().removesuffix("<|im_end|>").removesuffix("<|endoftext|>").strip()
    lines = final.splitlines()
    if lines and lines[-1].strip() == "```":
        lines.pop()
    if not lines:
        return None
    line = re.sub(r"^(?:verdict|answer)\s*:\s*", "", lines[-1].strip(), flags=re.I)
    line = line.rstrip(".!").strip("*`_ ")
    box = re.fullmatch(r"\\boxed\{\s*(\w+)\s*\}", line)
    if box:
        line = box[1]
    return {"VALID": 1, "INVALID": 0}.get(line.upper())


def metrics(rows):
    counts = Counter((row["label"], row["prediction"]) for row in rows)
    valid = sum(counts[1, prediction] for prediction in (0, 1, None))
    invalid = sum(counts[0, prediction] for prediction in (0, 1, None))
    return {
        "rows": len(rows),
        # A missing verdict counts as an error in accuracy, not as an acceptance in FPR.
        "accuracy": (counts[0, 0] + counts[1, 1]) / len(rows),
        "recall": counts[1, 1] / valid if valid else None,
        "false_positive_rate": counts[0, 1] / invalid if invalid else None,
        "valid": {"total": valid, "correct": counts[1, 1], "no_verdict": counts[1, None]},
        "invalid": {"total": invalid, "correct": counts[0, 0], "no_verdict": counts[0, None]},
        "finished_at_token_cap": sum(row["finish_reason"] == "length" for row in rows),
    }


def infer(args):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams, __version__ as vllm_version
    from vllm.inputs import TokensPrompt

    model, revision = MODELS[args.model]
    snapshot = args.snapshot or snapshot_download(model, revision=revision)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    rows = [json.loads(line) for line in args.sample.read_text(encoding="utf-8").splitlines()]
    inputs = []
    for row in rows:
        messages = [{"role": "user", "content": PROMPT.format(source=row["source"])}]
        token_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=True
        )
        inputs.append(TokensPrompt(prompt_token_ids=token_ids))
    max_input = max(len(prompt["prompt_token_ids"]) for prompt in inputs)
    print(f"{model}: {len(rows)} prompts, max input length {max_input} tokens", flush=True)

    start = perf_counter()
    engine = LLM(
        model=str(snapshot),
        dtype="bfloat16",
        safetensors_load_strategy="eager",
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=max_input + MAX_NEW_TOKENS,
        max_num_seqs=128,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.92,
        enforce_eager=True,
        seed=SEED,
    )
    load_seconds = perf_counter() - start
    params = SamplingParams(
        temperature=0.6, top_p=0.95, top_k=20, min_p=0,
        max_tokens=MAX_NEW_TOKENS, seed=SEED, skip_special_tokens=False,
    )
    start = perf_counter()
    outputs = engine.generate(inputs, params)
    inference_seconds = perf_counter() - start

    predictions = []
    for row, output in zip(rows, outputs, strict=True):
        completion = output.outputs[0]
        predictions.append({
            "parquet_row": row["parquet_row"],
            "source_sha256": row["source_sha256"],
            "benchmark": row["benchmark"],
            "prover_model": row["prover_model"],
            "label": row["label"],
            "prediction": parse_verdict(completion.text),
            "finish_reason": completion.finish_reason,
            "output_tokens": len(completion.token_ids),
            "response": completion.text,
        })

    summary = {
        "model": model,
        "revision": revision,
        "prompt": PROMPT,
        "enable_thinking": True,
        "dtype": "bfloat16",
        "tensor_parallel_size": args.tensor_parallel_size,
        "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0, "seed": SEED,
                     "max_tokens": MAX_NEW_TOKENS},
        "vllm_version": vllm_version,
        "load_seconds": round(load_seconds, 2),
        "inference_seconds": round(inference_seconds, 2),
        "candidates_per_second": round(len(rows) / inference_seconds, 3),
        "overall": metrics(predictions),
        "by_benchmark": {
            name: metrics([row for row in predictions if row["benchmark"] == name])
            for name in sorted({row["benchmark"] for row in predictions})
        },
    }
    write_jsonl(args.output / f"{args.model}_predictions.jsonl", predictions)
    with (args.output / f"{args.model}_summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary["overall"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("sample")
    sample.add_argument("parquet", type=Path, help="Evaluation benchmark parquet.")
    sample.add_argument("output", type=Path, help="Sample JSONL to create.")
    run = commands.add_parser("infer")
    run.add_argument("model", choices=MODELS)
    run.add_argument("sample", type=Path)
    run.add_argument("output", type=Path, help="Existing directory for predictions and summary.")
    run.add_argument("--snapshot", type=Path, help="Local copy of the pinned model revision.")
    run.add_argument("--tensor-parallel-size", type=int, default=1,
                     help="The paper runs Goedel-Prover-V2-8B on one H100 and Qwen3-32B on two.")
    args = parser.parse_args()
    if args.command == "sample":
        sample_rows(args.parquet, args.output)
    else:
        infer(args)


if __name__ == "__main__":
    main()
