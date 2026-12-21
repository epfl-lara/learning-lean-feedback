#!/usr/bin/env python3
"""Prepare the training corpus for one-supervised-token Qwen SFT.

Reads a local copy of the training corpus (answer_data.parquet of
EPFL-LARA/lean-compiler-training-corpus; columns source_code and isValid) and
writes train.parquet and validation.parquet with prompt/response columns, plus
manifest.json. The prompt is the one-token wrapper of lean_validity_one_token.py
and the response is the single label token. A 1% validation split is held out
by declaration group (seed 42); the train split is the one-token SFT data.

    hf download EPFL-LARA/lean-compiler-training-corpus answer_data.parquet \\
        --repo-type dataset --local-dir data/lean-compiler-training-corpus
    python src/lean_compilation_models/qwen_one_token/prepare_lean_validity_one_token.py \\
        --input data/lean-compiler-training-corpus/answer_data.parquet \\
        --output-dir data/lean_validity_one_token_qwen3

The LLaMA-Factory registry src/lean_compilation_models/dataset_info.json reads
data/lean_validity_one_token_qwen3/{train,validation}.parquet relative to the
repository root. --model only supplies the tokenizer; Qwen/Qwen3-8B-Base and
its CPT checkpoint (outputs/cpt-qwen3-8b) share it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from lean_validity_one_token import (
    build_prompt,
    declaration_group_key,
    deterministic_split_fraction,
    make_bounded_prompt,
    verdict_text,
    verdict_token_ids,
)


DEFAULT_MODEL = "Qwen/Qwen3-8B-Base"

OUTPUT_SCHEMA = pa.schema(
    [
        pa.field("prompt", pa.large_string(), nullable=False),
        pa.field("response", pa.string(), nullable=False),
    ]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--validation-fraction", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cutoff-len", type=int, default=32768)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument(
        "--token-check-min-chars",
        type=int,
        default=12000,
        help="Only tokenize rows at least this long; shorter rows are safely below cutoff.",
    )
    parser.add_argument("--max-rows", type=int, default=None, help="Useful for smoke tests.")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    if args.output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {args.output_dir}"
        )
    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("--validation-fraction must be between 0 and 1")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")


def main() -> None:
    args = parse_args()
    validate_args(args)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        cache_dir=args.cache_dir,
        trust_remote_code=False,
    )
    true_id, false_id = verdict_token_ids(tokenizer)
    print(f"One-token labels verified: true={true_id}, false={false_id}", flush=True)

    parquet_file = pq.ParquetFile(args.input)
    required = {"source_code", "isValid"}
    missing = required.difference(parquet_file.schema_arrow.names)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(
        tempfile.mkdtemp(prefix=f".{args.output_dir.name}-", dir=args.output_dir.parent)
    )
    counts: Counter[str] = Counter()

    train_writer = pq.ParquetWriter(
        temporary_dir / "train.parquet", OUTPUT_SCHEMA, compression="zstd"
    )
    validation_writer = pq.ParquetWriter(
        temporary_dir / "validation.parquet", OUTPUT_SCHEMA, compression="zstd"
    )

    try:
        processed = 0
        for batch in parquet_file.iter_batches(
            batch_size=args.batch_size, columns=["source_code", "isValid"]
        ):
            if args.max_rows is not None:
                remaining = args.max_rows - processed
                if remaining <= 0:
                    break
                batch = batch.slice(0, min(len(batch), remaining))

            rows: dict[str, dict[str, list[str]]] = {
                "train": {"prompt": [], "response": []},
                "validation": {"prompt": [], "response": []},
            }
            sources = batch.column("source_code").to_pylist()
            labels = batch.column("isValid").to_pylist()
            for source_code, is_valid in zip(sources, labels, strict=True):
                if source_code is None or is_valid is None:
                    counts["dropped_null"] += 1
                    continue

                if len(source_code) >= args.token_check_min_chars:
                    bounded = make_bounded_prompt(
                        source_code, tokenizer, cutoff_len=args.cutoff_len
                    )
                    prompt = bounded.text
                    counts["token_checked"] += 1
                    if bounded.source_was_truncated:
                        counts["truncated"] += 1
                else:
                    prompt = build_prompt(source_code)

                split = (
                    "validation"
                    if deterministic_split_fraction(
                        declaration_group_key(source_code), seed=args.seed
                    )
                    < args.validation_fraction
                    else "train"
                )
                response = verdict_text(bool(is_valid))
                rows[split]["prompt"].append(prompt)
                rows[split]["response"].append(response)
                counts[f"{split}_rows"] += 1
                counts[f"{split}_{response}"] += 1

            for split, writer in (
                ("train", train_writer),
                ("validation", validation_writer),
            ):
                if rows[split]["prompt"]:
                    writer.write_table(pa.Table.from_pydict(rows[split], schema=OUTPUT_SCHEMA))

            processed += len(batch)
            if processed % (args.batch_size * 25) < len(batch):
                print(
                    f"Processed {processed:,} rows "
                    f"(train={counts['train_rows']:,}, validation={counts['validation_rows']:,}, "
                    f"truncated={counts['truncated']:,})",
                    flush=True,
                )
        train_writer.close()
        validation_writer.close()

        manifest = {
            "input": str(args.input),
            "model": args.model,
            "cutoff_len": args.cutoff_len,
            "validation_fraction": args.validation_fraction,
            "seed": args.seed,
            "label_token_ids": {"true": true_id, "false": false_id},
            "counts": dict(sorted(counts.items())),
        }
        (temporary_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        temporary_dir.rename(args.output_dir)
    except BaseException:
        train_writer.close()
        validation_writer.close()
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise

    print(json.dumps(manifest, indent=2), flush=True)
    print(f"Prepared dataset at {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
