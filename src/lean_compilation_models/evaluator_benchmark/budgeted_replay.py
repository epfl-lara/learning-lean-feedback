#!/usr/bin/env python3
"""Budgeted compilation replay over the benchmark's per-theorem candidate pools.

Pools are the post-deduplication candidate sets of one (benchmark, run,
problem) (tens per theorem). Protocol: rank within each pool, compile the
top-k, report coverage of pools that have at least one valid candidate, against
the analytic random-order expectation. Rankers: the one-token score, and the
cascade verdict (gate >= 0.5 and feedback valid) with the one-token score
breaking ties. --preds is an npz with ``gate`` and ``feedback`` arrays aligned
with the parquet rows, as written by merge_predictions.py.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
BUDGETS = (1, 2, 4, 8, 16, 32)


def expected_random(n: int, v: int, k: int) -> float:
    k = min(k, n)
    if v == 0:
        return 0.0
    return 1.0 - comb(n - v, k) / comb(n, k) if n - v >= k else 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=HERE / "data" / "lean_evaluator_benchmark.parquet")
    parser.add_argument("--preds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    table = pq.read_table(args.data, columns=["label", "benchmark", "problem", "run_id"])
    frame = {c: np.array(table.column(c).to_pylist()) for c in table.column_names}
    npz = np.load(args.preds)
    gate, feedback = npz["gate"], npz["feedback"]
    covered = np.isfinite(gate) & np.isfinite(feedback)
    print(f"covered: {covered.sum():,}/{len(gate):,}")

    cascade_score = np.where(covered, (gate >= 0.5) & (feedback >= 0.5), 0).astype(float) \
        + 0.001 * np.clip(np.nan_to_num(gate), 0, 0.999)
    rankers = {"one-token": np.nan_to_num(gate), "cascade": cascade_score}

    groups: dict[tuple, list[int]] = defaultdict(list)
    for i in np.flatnonzero(covered):
        groups[(frame["benchmark"][i], frame["run_id"][i], frame["problem"][i])].append(i)

    report: dict[str, dict] = {}
    for bench in sorted(set(frame["benchmark"].tolist())):
        sel = {k: v for k, v in groups.items() if k[0] == bench}
        oracle = {k: v for k, v in sel.items() if frame["label"][v].sum() > 0}
        sizes = np.array([len(v) for v in sel.values()])
        entry = {
            "theorem_groups": len(sel),
            "groups_with_any_valid": len(oracle),
            "candidates": int(sizes.sum()),
            "candidates_per_group_mean": float(sizes.mean()),
            "candidates_per_group_p90": float(np.percentile(sizes, 90)),
            "budgets": {},
        }
        for k in BUDGETS:
            row = {"compiled_fraction": float(
                sum(min(k, len(v)) for v in sel.values()) / max(sizes.sum(), 1))}
            for name, score in rankers.items():
                hits = sum(int(frame["label"][sorted(v, key=lambda i: -score[i])[:k]].sum() > 0)
                           for v in oracle.values())
                row[name] = hits / max(len(oracle), 1)
            row["random"] = float(np.mean([
                expected_random(len(v), int(frame["label"][v].sum()), k)
                for v in oracle.values()])) if oracle else 0.0
            entry["budgets"][f"top-{k}"] = row
        report[bench] = entry
        print(f"\n{bench}: {len(oracle)}/{len(sel)} provable groups, "
              f"{sizes.mean():.1f} candidates/group")
        for k, row in entry["budgets"].items():
            print(f"  {k:6s} compiled {100*row['compiled_fraction']:5.1f}% | "
                  f"one-token {row['one-token']:.3f}  cascade {row['cascade']:.3f}  "
                  f"random {row['random']:.3f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(
        {"note": "full-corpus replay; ProofNet reuses 19 problem names so a few "
                 "groups merge two theorems", "replay": report}, indent=2) + "\n",
        encoding="utf-8")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
