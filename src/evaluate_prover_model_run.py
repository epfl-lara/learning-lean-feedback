"""Sample prover responses with vLLM and save them for Lean verification.

No Lean runs here. Each response's final candidate, saved as lean_code, is its last
complete Lean code block; a response without one fails.
evaluate_prover_lean_verifier.py checks these candidates, and evaluate_prover_feedback.py
scores the predicted feedback of every attempt in a response (it needs --raw_outputs).

Sampling follows the paper's protocol (App. E.2): --max_attempts responses per problem,
top-p 0.95, at most 32,768 generated tokens, and a temperature set by the sample count
(utils.prompt_utils.default_generation_temperature): 0.3 for one sample (pass@1), 0.5 up
to 16 samples, 0.7 up to 32 (pass@32), 0.8 up to 64, and 1.0 above. Prompt flags per
prover: none for S8, --feedback for the world-model provers (WM8, WM4, WM8-NR),
--reasoning for S8 + reasoning, and --feedback --reasoning for WM8 + reasoning. Prompts
are plain completions without a chat template, except that DeepSeek-Prover-V2 and
Goedel-Prover-V2 get their tokenizer chat template automatically (override with
--use_chat_template or --raw_prompt).

Output: <output_dir>/<model>_<benchmark>_<timestamp>_raw.json. <model> is the Hub ID
with "/" replaced by "_", or the directory name of a local checkpoint.

Example, one pass@32 evaluation of WM8 after GRPO on miniF2F:
    python src/evaluate_prover_model_run.py -m EPFL-LARA/lean-world-model-qwen3-8b-grpo \\
        -i benchmarks/minif2f.jsonl -ma 32 --feedback --raw_outputs --seed 0
"""

import os
import json
import argparse
import re
import sys
import traceback
import tempfile
from datetime import datetime
from pathlib import Path

import torch
from vllm import LLM, SamplingParams
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

os.environ["TOKENIZERS_PARALLELISM"] = "true"

try:
    from utils.prompt_utils import (
        DEFAULT_GENERATION_TOP_P,
        DEFAULT_MISSING_LEAN_CODE,
        default_generation_temperature,
        build_prover_prompt_for_example,
        default_generation_max_tokens,
        default_lean_stop_sequences,
        is_deepseek_style_model,
        model_uses_model_card_chat_template,
        parse_generated_lean,
    )
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parent))
    from utils.prompt_utils import (
        DEFAULT_GENERATION_TOP_P,
        DEFAULT_MISSING_LEAN_CODE,
        default_generation_temperature,
        build_prover_prompt_for_example,
        default_generation_max_tokens,
        default_lean_stop_sequences,
        is_deepseek_style_model,
        model_uses_model_card_chat_template,
        parse_generated_lean,
    )


def load_benchmark_data(input_path: str, split: str = "none") -> list[dict]:
    """Load benchmark dataset from JSONL file."""
    data_list: list[dict] = []
    with open(input_path, "r") as file:
        for line in file:
            data = json.loads(line)
            if split == "none":
                data_list.append(data)
            else:
                try:
                    int_split = int(split)
                except Exception:
                    int_split = None
                if isinstance(int_split, int):
                    if int(data["split"]) == int(split):
                        data_list.append(data)
                else:
                    if data["split"] == split:
                        data_list.append(data)
    return data_list


def build_prompt_for_example(
    example: dict,
    use_informal_statement: bool,
    is_deepseek: bool,
    tgat_prompt: bool = False,
    reasoning: bool = False,
) -> tuple[str, str]:
    """Build formal_statement and raw prompt string for one example."""
    return build_prover_prompt_for_example(
        example,
        use_informal_statement=use_informal_statement,
        is_deepseek=is_deepseek,
        tgat_prompt=tgat_prompt,
        reasoning=reasoning,
    )


def parse_outputs(
    vllm_output,
    example: dict,
    is_deepseek: bool,
    save_raw_text: bool = False,
) -> list[dict]:
    """Extract lean_code from each sample in a single vLLM output."""
    problem_outputs = []
    for i, output in enumerate(vllm_output.outputs):
        raw_text = output.text
        lean_code = parse_generated_lean(
            raw_text,
            example=example,
            is_deepseek=is_deepseek,
            missing_code=DEFAULT_MISSING_LEAN_CODE if is_deepseek else None,
        )

        sample_record = {
            "sample_id": i,
            "lean_code": lean_code,
        }
        token_ids = getattr(output, "token_ids", None)
        if isinstance(token_ids, (list, tuple)):
            sample_record["generated_token_count"] = len(token_ids)
        if save_raw_text:
            sample_record["raw_text"] = raw_text
        problem_outputs.append(sample_record)
    return problem_outputs


def save_results_to_json(
    model_id: str,
    max_attempts: int,
    input_path: str,
    timestamp: str,
    test_data: list[dict],
    problems_data: list[dict],
    output_path: str,
    tgat_prompt: bool = False,
    reasoning: bool = False,
    use_chat_template: bool = False,
):
    """Save results dictionary to a JSON file."""
    results_blob = {
        "model_id": model_id,
        "max_attempts": max_attempts,
        "input_path": input_path,
        "timestamp": timestamp,
        "tgat_prompt": tgat_prompt,
        "reasoning": reasoning,
        "use_chat_template": use_chat_template,
        "num_problems": len(test_data),
        "problems": problems_data,
    }
    with open(output_path, "w") as f:
        json.dump(results_blob, f, indent=2)


def prepare_model_path_for_tokenizer_loading(
    model_id: str,
) -> tuple[str, tempfile.TemporaryDirectory | None]:
    """Create a temporary sanitized model view for checkpoints with bad tokenizer metadata."""
    model_path = Path(model_id)

    if model_path.is_dir():
        resolved_model_path = model_path
    else:
        try:
            resolved_model_path = Path(
                snapshot_download(repo_id=model_id, local_files_only=True)
            )
        except Exception:
            return model_id, None

    tokenizer_config_path = resolved_model_path / "tokenizer_config.json"
    if not tokenizer_config_path.exists():
        return model_id, None

    with open(tokenizer_config_path, "r") as f:
        tokenizer_config = json.load(f)

    needs_sanitizing = False

    if tokenizer_config.get("tokenizer_class") == "TokenizersBackend":
        tokenizer_config.pop("tokenizer_class", None)
        needs_sanitizing = True

    if isinstance(tokenizer_config.get("extra_special_tokens"), list):
        tokenizer_config.pop("extra_special_tokens", None)
        needs_sanitizing = True

    if not needs_sanitizing:
        return model_id, None

    temp_dir = tempfile.TemporaryDirectory(prefix="sanitized_model_")
    temp_path = Path(temp_dir.name)

    for child in resolved_model_path.iterdir():
        if child.name == "tokenizer_config.json":
            continue
        os.symlink(child, temp_path / child.name)

    with open(temp_path / "tokenizer_config.json", "w") as f:
        json.dump(tokenizer_config, f, indent=2)

    print(
        "Detected incompatible tokenizer metadata; using a sanitized temporary "
        "model view for loading."
    )
    return str(temp_path), temp_dir


def output_model_name(model_id: str) -> str:
    """File-name part for a model: ``org_name`` for a Hub ID, the directory name of a local
    checkpoint, so that no local path ends up in result file names."""
    path = Path(model_id).expanduser()
    if path.is_absolute() or model_id.startswith((".", "~")) or path.exists():
        model_id = path.resolve().name
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id).strip("_") or "model"


def run_model_only(
    input_path: str,
    model_id: str,
    max_attempts: int,
    use_informal_statement: bool = False,
    tp: int | None = None,
    swap_space: int = 8,
    trust_remote_code: bool = False,
    seed: int = 0,
    output_path: str | None = None,
    output_dir: str = "results",
    enforce_eager: bool = False,
    verbose: bool = False,
    include_debug_fields: bool = False,
    batch_size: int = 100,
    raw_outputs: bool = False,
    resume: bool = False,
    tgat_prompt: bool = False,
    feedback: bool = False,
    reasoning: bool = False,
    use_chat_template: bool | None = None,
):
    """
    Run the LLM on all problems (batched) and save raw outputs to JSON.
    No Lean verification is performed here.
    """
    tgat_prompt = tgat_prompt or feedback
    is_deepseek = is_deepseek_style_model(model_id)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model_id = output_model_name(model_id)
    bench_name = Path(input_path).stem

    if output_path is None:
        output_path = os.path.join(
            output_dir, f"{safe_model_id}_{bench_name}_{timestamp}_raw.json"
        )

    # -- Resume support: load existing partial results --
    problems_data: list[dict] = []
    skip_count = 0
    partial_path = output_path + ".partial"

    if resume and os.path.exists(partial_path):
        try:
            with open(partial_path, "r") as f:
                existing = json.load(f)
            problems_data = existing.get("problems", [])
            skip_count = len(problems_data)
            timestamp = existing.get("timestamp", timestamp)
            print(f"Resuming from {partial_path}: {skip_count} problems already done.")
        except (json.JSONDecodeError, KeyError) as e:
            print(f"Warning: could not resume from {partial_path}: {e}. Starting fresh.")
            problems_data = []
            skip_count = 0

    print(f"Loading dataset from {input_path}...")
    test_data = load_benchmark_data(input_path)

    print(f"Loading model: {model_id}")
    loadable_model_id, temp_model_dir = prepare_model_path_for_tokenizer_loading(model_id)
    is_deepseek = is_deepseek_style_model(model_id, loadable_model_id)
    if use_chat_template is None:
        use_chat_template = model_uses_model_card_chat_template(
            model_id,
            loadable_model_id,
        )
    if loadable_model_id != model_id:
        print(f"Using sanitized tokenizer/model path: {loadable_model_id}")
    print(
        "Prompt formatting: "
        + ("tokenizer chat template" if use_chat_template else "raw completion prompt")
    )

    _tp = tp if tp is not None else (
        torch.cuda.device_count() if torch.cuda.is_available() else 1
    )

    try:
        tokenizer = None
        if use_chat_template:
            tokenizer = AutoTokenizer.from_pretrained(
                loadable_model_id,
                use_fast=True,
                trust_remote_code=trust_remote_code,
            )
            if not getattr(tokenizer, "chat_template", None):
                raise ValueError(
                    f"Model {model_id!r} has no tokenizer chat template. "
                    "Use --raw_prompt only if the checkpoint was trained for raw completion."
                )

        llm = LLM(
            model=loadable_model_id,
            tokenizer=loadable_model_id,
            tensor_parallel_size=_tp,
            dtype="auto",
            enforce_eager=enforce_eager,
            swap_space=swap_space,
            trust_remote_code=trust_remote_code,
            seed=seed,
            gpu_memory_utilization=0.90,
        )

        sampling_params = SamplingParams(
            max_tokens=default_generation_max_tokens(is_deepseek),
            temperature=default_generation_temperature(max_attempts),
            top_p=DEFAULT_GENERATION_TOP_P,
            stop=default_lean_stop_sequences(is_deepseek),
            include_stop_str_in_output=True,
            n=max_attempts,
        )

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        # -- Build all prompts upfront --
        print(f"\nBuilding prompts for {len(test_data)} problems (n={max_attempts} each)...")
        all_prompts: list[object] = []
        all_formal_statements: list[str] = []
        all_raw_prompts: list[str] = []
        all_formatted_prompts: list[str] = []

        for idx, example in enumerate(test_data):
            formal_statement, prompt = build_prompt_for_example(
                example,
                use_informal_statement=use_informal_statement,
                is_deepseek=is_deepseek,
                tgat_prompt=tgat_prompt,
                reasoning=reasoning,
            )
            if use_chat_template:
                messages = [{"role": "user", "content": prompt}]
                # Tokenize through apply_chat_template itself. Passing these IDs
                # to vLLM avoids adding a second BOS/special-token layer.
                prompt_token_ids = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                )
                formatted_prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                model_prompt = {"prompt_token_ids": list(prompt_token_ids)}
            else:
                formatted_prompt = prompt
                model_prompt = prompt

            all_prompts.append(model_prompt)
            all_formal_statements.append(formal_statement)
            all_raw_prompts.append(prompt)
            all_formatted_prompts.append(formatted_prompt)

            if idx == 0:
                print("\n" + "=" * 60)
                print("FIRST PROMPT GIVEN TO THE MODEL")
                print("=" * 60)
                print(formatted_prompt)
                print("=" * 60 + "\n")

            if verbose:
                print(f"  [{idx+1}] {example.get('name', f'problem_{idx}')}")
                print(f"       prompt length: {len(formatted_prompt)} chars")

        # -- Batched generation with incremental saves --
        remaining_prompts = all_prompts[skip_count:]
        remaining_data = test_data[skip_count:]
        num_remaining = len(remaining_prompts)
        num_batches = (num_remaining + batch_size - 1) // batch_size
        print(f"\nRunning batched generation: {num_remaining} prompts in {num_batches} batches of up to {batch_size}...")
        if skip_count > 0:
            print(f"  (skipping first {skip_count} already-completed problems)")

        for batch_idx in range(num_batches):
            start = batch_idx * batch_size
            end = min(start + batch_size, num_remaining)
            batch_prompts = remaining_prompts[start:end]
            global_start = skip_count + start

            print(f"\n  Batch {batch_idx+1}/{num_batches} [problems {global_start}:{global_start + len(batch_prompts)}] ({len(batch_prompts)} prompts)...")
            batch_outputs = llm.generate(batch_prompts, sampling_params)

            for local_idx, vllm_out in enumerate(batch_outputs):
                global_idx = global_start + local_idx
                example = test_data[global_idx]
                problem_name = example.get("name", f"problem_{global_idx}")
                outputs_list = parse_outputs(
                    vllm_out,
                    example,
                    is_deepseek,
                    save_raw_text=raw_outputs,
                )

                problem_record = {
                    "index": global_idx,
                    "name": problem_name,
                    "outputs": outputs_list,
                    "theorem_statement": example["formal_statement"],
                    "header": example.get("header", ""),
                }
                if include_debug_fields:
                    problem_record.update(
                        {
                            "raw_example": example,
                            "formal_statement": all_formal_statements[global_idx],
                            "prompt": all_raw_prompts[global_idx],
                            "formatted_prompt": all_formatted_prompts[global_idx],
                        }
                    )
                problems_data.append(problem_record)

            # Incremental save after each batch
            save_results_to_json(
                model_id=model_id,
                max_attempts=max_attempts,
                input_path=input_path,
                timestamp=timestamp,
                test_data=test_data,
                problems_data=problems_data,
                output_path=partial_path,
                tgat_prompt=tgat_prompt,
                reasoning=reasoning,
                use_chat_template=use_chat_template,
            )
            print(f"  Saved {len(problems_data)}/{len(test_data)} problems to {partial_path}")

        # Rename partial -> final
        os.replace(partial_path, output_path)

        print("\n" + "=" * 60)
        print("MODEL RUN COMPLETE (NO LEAN)")
        print("=" * 60)
        print(f"Model: {model_id}")
        print(f"Total problems: {len(test_data)}")
        print(f"Raw outputs saved to: {output_path}")
        print("=" * 60)

        del llm
        return output_path
    finally:
        if temp_model_dir is not None:
            temp_model_dir.cleanup()


def main():
    parser = argparse.ArgumentParser(
        description="Run LLM on formal math dataset and save raw outputs (no Lean)."
    )
    parser.add_argument("--input_path", "-i", type=str, required=True,
                        help="Path to the input dataset file (e.g. benchmarks/minif2f.jsonl).")
    parser.add_argument("--model_id", "-m", type=str, required=True,
                        help="HF model id or local path.")
    parser.add_argument("--max_attempts", "-ma", type=int, default=32,
                        help="Responses sampled per problem (default 32, for pass@32). The "
                             "temperature follows this count: 0.3 for 1, 0.5 up to 16, 0.7 up to 32, "
                             "0.8 up to 64, 1.0 above; top-p 0.95, at most 32,768 new tokens.")
    parser.add_argument("--use_informal_statement", "-if", action="store_true", default=False,
                        help="Include the informal statement in the prompt (if available).")
    parser.add_argument("--tp", type=int, default=None,
                        help="Tensor parallel size. Default: all GPUs if available else 1.")
    parser.add_argument("--swap_space", type=int, default=8)
    parser.add_argument("--trust_remote_code", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=0,
                        help="vLLM sampling seed. Use a different seed for each repeated evaluation.")
    parser.add_argument("--enforce_eager", action="store_true", default=False,
                        help="Force eager execution (usually slower).")
    parser.add_argument("--verbose", action="store_true", default=False,
                        help="Print per-problem debug logs.")
    parser.add_argument("--include_debug_fields", action="store_true", default=False,
                        help="Store raw_example/prompt/formatted_prompt in output JSON.")
    parser.add_argument("--output_dir", type=str, default="results",
                        help="Directory for the raw outputs JSON (default: results).")
    parser.add_argument("--output_path", "-o", type=str, default=None,
                        help="Raw outputs JSON path. Default: "
                             "<output_dir>/<model>_<benchmark>_<timestamp>_raw.json. "
                             "Pass the same path again to --resume.")
    parser.add_argument("--batch_size", "-bs", type=int, default=10,
                        help="Number of prompts per generation batch (default: 10).")
    parser.add_argument("--raw_outputs", action="store_true", default=False,
                        help="Also save the full text of each response; evaluate_prover_feedback.py "
                             "needs it to score every attempt.")
    parser.add_argument("--resume", action="store_true", default=False,
                        help="Resume from partial results file if it exists.")
    parser.add_argument("--tgat_prompt", "--feedback", action="store_true",
                        default=False, dest="tgat_prompt",
                        help="Use the world-model prompt, which asks for a proof annotated with "
                             "feedback blocks (world-model provers).")
    parser.add_argument("--reasoning", action="store_true", default=False,
                        help="Use the phase-2 reasoning prompt (informal solution sections before the proof); "
                             "combines with --tgat_prompt/--feedback.")
    prompt_format_group = parser.add_mutually_exclusive_group()
    prompt_format_group.add_argument(
        "--use_chat_template",
        action="store_true",
        dest="use_chat_template",
        help=(
            "Apply the tokenizer's native chat template. This is selected "
            "automatically for DeepSeek-Prover-V2 and Goedel-Prover-V2."
        ),
    )
    prompt_format_group.add_argument(
        "--raw_prompt",
        action="store_false",
        dest="use_chat_template",
        help="Bypass tokenizer chat formatting and send the completion prompt verbatim.",
    )
    parser.set_defaults(use_chat_template=None)

    args = parser.parse_args()

    run_model_only(
        input_path=args.input_path,
        model_id=args.model_id,
        max_attempts=args.max_attempts,
        use_informal_statement=args.use_informal_statement,
        tp=args.tp,
        swap_space=args.swap_space,
        trust_remote_code=args.trust_remote_code,
        seed=args.seed,
        output_path=args.output_path,
        output_dir=args.output_dir,
        enforce_eager=args.enforce_eager,
        verbose=args.verbose,
        include_debug_fields=args.include_debug_fields,
        batch_size=args.batch_size,
        raw_outputs=args.raw_outputs,
        resume=args.resume,
        tgat_prompt=args.tgat_prompt,
        reasoning=args.reasoning,
        use_chat_template=args.use_chat_template,
    )


if __name__ == "__main__":
    main()
