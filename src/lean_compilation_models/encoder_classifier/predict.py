#!/usr/bin/env python3
"""Predict whether Lean source code compiles with a trained classifier.

Defaults to the released encoder EPFL-LARA/lean-encoder-modernbert-large; pass
--model to score with a checkpoint from train.py. The program is valid when
the VALID probability is at least 0.5.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train import DEFAULT_CACHE_DIR, encode_head_tail


DEFAULT_MODEL = "EPFL-LARA/lean-encoder-modernbert-large"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", help="Lean file; omit to read stdin")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--head-fraction", type=float, default=0.25)
    args = parser.parse_args()

    source_code = (
        Path(args.path).read_text(encoding="utf-8") if args.path else sys.stdin.read()
    )
    if not source_code.strip():
        parser.error("Lean source is empty")

    tokenizer = AutoTokenizer.from_pretrained(args.model, cache_dir=args.cache_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        cache_dir=args.cache_dir,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2"
        if torch.cuda.is_available()
        else "sdpa",
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    inputs = encode_head_tail(
        tokenizer,
        [source_code],
        max_length=args.max_length,
        head_fraction=args.head_fraction,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        probabilities = model(**inputs).logits.float().softmax(dim=-1)[0].cpu()
    valid_probability = float(probabilities[1])
    print(
        json.dumps(
            {
                "is_valid": valid_probability >= 0.5,
                "valid_probability": valid_probability,
                "invalid_probability": float(probabilities[0]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
