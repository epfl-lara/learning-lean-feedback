#!/usr/bin/env python3
"""Build the 2,004-program feedback-quality sample from saved greedy generations.

Draws a label-balanced, prover-stratified sample (334 programs per prover-label
cell, seed 42) from the greedy feedback generations of benchmark buckets 0-4
and 5-9, so the quality cohort matches the primary benchmark (external provers
only, all v4.15.0) and per-prover trace quality is measurable. The generations
come from single-shard runs of evaluate_on_benchmark.py --family feedback
--shard 0/1 --save-generations over each bucket range. Rows carry
``gen_index`` (position in the source generations file) and ``gen_file`` so
scoring can join back; annotation preserves both.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "lean_evaluator_benchmark.parquet")
    parser.add_argument("--generations", nargs="+", type=Path, required=True,
                        help="Greedy generations files, one per --buckets range.")
    parser.add_argument("--buckets", nargs="+", default=["0-4", "5-9"],
                        help="Bucket range each generations file was produced from, in order.")
    parser.add_argument("--per-cell", type=int, default=334,
                        help="Target rows per (prover, label) cell; 6 cells.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path,
                        default=HERE / "feedback_quality" / "sample.jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.generations) != len(args.buckets):
        raise SystemExit("give one --buckets range per --generations file")
    table = pq.read_table(args.data, columns=[
        "source", "label", "bucket", "benchmark", "problem", "prover_model",
        "lean_version", "source_sha256"])
    frame = {c: np.array(table.column(c).to_pylist()) for c in table.column_names}

    pool: list[dict] = []
    for gen_path, bucket_range in zip(args.generations, args.buckets):
        low, _, high = bucket_range.partition("-")
        subset = np.flatnonzero((frame["bucket"] >= int(low)) & (frame["bucket"] <= int(high or low)))
        with gen_path.open(encoding="utf-8") as handle:
            for line in handle:
                gen = json.loads(line)
                row = subset[gen["position"]]
                sample = gen["samples"][0]
                pool.append({
                    "gen_file": str(gen_path),
                    "gen_index": gen["position"],
                    "parquet_row": int(row),
                    "benchmark": str(frame["benchmark"][row]),
                    "problem": str(frame["problem"][row]),
                    "prover_model": str(frame["prover_model"][row]),
                    "label": int(frame["label"][row]),
                    "lean_version": str(frame["lean_version"][row]),
                    "sha": str(frame["source_sha256"][row]),
                    "lean_code": str(frame["source"][row]),
                    "truncated": sample["finish_reason"] == "length",
                })

    rng = np.random.default_rng(args.seed)
    cells: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in pool:
        cells[(row["prover_model"], row["label"])].append(row)

    chosen: list[dict] = []
    for key in sorted(cells):
        rows = cells[key]
        take = min(args.per_cell, len(rows))
        picked = rng.choice(len(rows), size=take, replace=False)
        chosen.extend(rows[i] for i in sorted(picked))
        print(f"{key[0]:45s} label={key[1]}  pool={len(rows):5,}  took={take}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in chosen:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    labels = [r["label"] for r in chosen]
    print(f"\nwrote {len(chosen):,} rows ({sum(labels):,} valid / {len(labels)-sum(labels):,} invalid) "
          f"to {args.output}")


if __name__ == "__main__":
    main()
