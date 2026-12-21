#!/usr/bin/env python3
"""Predict Lean compiler acceptance by comparing one-step true/false logits.

Defaults to the released classifier EPFL-LARA/lean-one-token-qwen3-8b. One
forward pass per batch; probability_true is normalized over the two label
tokens, and is_valid means probability_true >= 0.5.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lean_validity_one_token import make_bounded_prompt, verdict_token_ids


DEFAULT_MODEL = "EPFL-LARA/lean-one-token-qwen3-8b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="Lean files to classify. With no files, source is read from stdin.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--device", default=None, help="Defaults to cuda:0, or CPU if needed.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--cutoff-len", type=int, default=32768)
    return parser.parse_args()


def batched(items: list[tuple[str, str]], size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    if args.files:
        examples = [(str(path), path.read_text(encoding="utf-8")) for path in args.files]
    else:
        examples = [("<stdin>", sys.stdin.read())]

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        cache_dir=args.cache_dir,
        trust_remote_code=False,
        # Preserve Qwen's training regex. Transformers 4.57 can otherwise emit
        # a false-positive Mistral-regex warning for local Qwen checkpoints.
        fix_mistral_regex=False,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    true_id, false_id = verdict_token_ids(tokenizer)

    model_kwargs: dict[str, object] = {
        "cache_dir": args.cache_dir,
        "trust_remote_code": False,
        "dtype": dtype,
    }
    if device.startswith("cuda"):
        model_kwargs["attn_implementation"] = "flash_attention_2"
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs).to(device)
    model.eval()

    with torch.inference_mode():
        for batch in batched(examples, args.batch_size):
            bounded = [
                make_bounded_prompt(source, tokenizer, cutoff_len=args.cutoff_len)
                for _, source in batch
            ]
            inputs = tokenizer(
                [item.text for item in bounded],
                add_special_tokens=False,
                padding=True,
                return_tensors="pt",
            ).to(device)
            outputs = model(**inputs, use_cache=False, logits_to_keep=1)
            next_logits = outputs.logits[:, -1, :].float()
            binary_logits = next_logits[:, [false_id, true_id]]
            probabilities = torch.softmax(binary_logits, dim=-1)
            top_ids = next_logits.argmax(dim=-1)

            for index, ((name, _), prompt_info) in enumerate(zip(batch, bounded, strict=True)):
                false_probability, true_probability = probabilities[index].tolist()
                predicted_valid = true_probability >= false_probability
                unrestricted_id = int(top_ids[index])
                result = {
                    "source": name,
                    "is_valid": predicted_valid,
                    "probability_true": true_probability,
                    "probability_false": false_probability,
                    "true_minus_false_logit": float(
                        binary_logits[index, 1] - binary_logits[index, 0]
                    ),
                    "unrestricted_top_token": tokenizer.decode([unrestricted_id]),
                    "unrestricted_top_token_id": unrestricted_id,
                    "prompt_tokens": prompt_info.prompt_tokens,
                    "source_was_truncated": prompt_info.source_was_truncated,
                }
                print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
