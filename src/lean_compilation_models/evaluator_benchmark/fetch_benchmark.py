#!/usr/bin/env python3
"""Download the released evaluation benchmark in the layout the scripts here read.

EPFL-LARA/lean-evaluation-benchmark holds the 68,932 rows that build_benchmark.py
writes for the six public-prover runs (Lean v4.15.0), without the three columns
derived from ``source``. This script adds them back exactly as build_benchmark.py
computes them: ``source_chars``, ``source_sha256`` and the hash ``bucket``
(first four hex digits of the SHA-256, modulo 100). The buckets select the
deterministic subsets the paper's timing and sampling use: buckets 0-4 are the
throughput workload, bucket 0 the paired speculative-decoding run, and buckets
0-9 the pool of the 2,004-program feedback sample. Row order is kept, because
saved predictions are aligned with it.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
DATASET = "EPFL-LARA/lean-evaluation-benchmark"
RELEASED_COLUMNS = [
    "run_id", "benchmark", "prover_model", "lean_version", "problem", "sample_id",
    "candidate_index", "source", "label", "status", "error_kind",
]


def add_derived_columns(table: pa.Table) -> pa.Table:
    """Append source_chars, source_sha256 and bucket as build_benchmark.py does."""
    sources = table.column("source").to_pylist()
    digests = [hashlib.sha256(source.encode("utf-8")).hexdigest() for source in sources]
    table = table.select(RELEASED_COLUMNS)
    table = table.append_column("source_chars", pa.array([len(s) for s in sources], pa.int64()))
    table = table.append_column("source_sha256", pa.array(digests, pa.string()))
    return table.append_column(
        "bucket", pa.array([int(d[:4], 16) % 100 for d in digests], pa.int16())
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--revision", default=None, help="Dataset commit or tag (default: main).")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", type=Path,
                        default=HERE / "data" / "lean_evaluator_benchmark.parquet")
    args = parser.parse_args()

    from datasets import load_dataset

    dataset = load_dataset(args.dataset, split=args.split, revision=args.revision)
    table = add_derived_columns(dataset.data.table)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, args.output, compression="zstd")
    labels = table.column("label").to_pylist()
    print(f"wrote {len(labels):,} rows ({sum(labels) / max(len(labels), 1):.4f} valid) "
          f"to {args.output}")


if __name__ == "__main__":
    main()
