#!/usr/bin/env python3
"""Assemble per-run prediction files into one row-aligned npz.

Each evaluation run saves predictions (evaluate_on_benchmark.py
--save-predictions) over one deterministic bucket-range subset of the parquet,
in subset row order; a run without --buckets covers buckets 0-99, i.e. every
row. This stitches them into arrays aligned with the FULL parquet (NaN where
never scored) and reports the coverage of each array.

  python3 merge_predictions.py --output runs/full_preds.npz \\
      --piece gate=runs/one_token_preds.npy \\
      --piece feedback=runs/feedback_greedy_preds.npy \\
      --piece feedback_sc=runs/feedback_sc_preds.npy
  # one array from several bucket ranges:
  #   --piece feedback=runs/a_preds.npy:0-9 --piece feedback=runs/b_preds.npy:10-99
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent


def parse_piece(text: str) -> tuple[str, Path, int, int]:
    """NAME=PATH[:LOW-HIGH] -> (name, path, low, high); the range defaults to 0-99."""
    name, sep, rest = text.partition("=")
    if not sep or not name or not rest:
        raise argparse.ArgumentTypeError(f"expected NAME=PATH[:LOW-HIGH], got {text!r}")
    low, high = 0, 99
    match = re.fullmatch(r"(.+):(\d+)(?:-(\d+))?", rest)
    if match:
        rest, low = match.group(1), int(match.group(2))
        high = int(match.group(3)) if match.group(3) is not None else low
    return name, Path(rest), low, high


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path,
                        default=HERE / "data" / "lean_evaluator_benchmark.parquet")
    parser.add_argument("--piece", type=parse_piece, action="append", required=True,
                        help="NAME=PATH[:LOW-HIGH], repeatable.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    pieces: dict[str, list[tuple[Path, int, int]]] = defaultdict(list)
    for name, path, low, high in args.piece:
        pieces[name].append((path, low, high))

    table = pq.read_table(args.data, columns=["bucket"])
    buckets = np.array(table.column("bucket").to_pylist())
    n = len(buckets)
    out: dict[str, np.ndarray] = {}
    for name, entries in pieces.items():
        full = np.full(n, np.nan)
        for path, low, high in entries:
            if not path.exists():
                print(f"MISSING {path} (buckets {low}-{high}) -- skipping")
                continue
            subset = np.flatnonzero((buckets >= low) & (buckets <= high))
            preds = np.load(path)
            if len(preds) != len(subset):
                raise SystemExit(f"{path}: {len(preds)} preds vs {len(subset)} rows in {low}-{high}")
            if np.isnan(preds).any():
                raise SystemExit(f"{path} contains NaN")
            full[subset] = preds
        out[name] = full
        print(f"{name}: {np.isfinite(full).sum():,}/{n:,} rows covered")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **out)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
