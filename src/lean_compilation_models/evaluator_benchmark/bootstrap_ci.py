#!/usr/bin/env python3
"""Problem-level bootstrap intervals for cascade accuracy and the paired SC gain.

Candidates that share a problem are not independent, so the bootstrap resamples
(benchmark, problem) groups: 5,000 resamples with replacement, seed 42, and the
2.5th and 97.5th percentiles as the 95% interval. The default cascade's
accuracy gets an interval, and, when the npz has ``feedback_sc``, the same
resamples give a paired interval for the accuracy gain of the cascade with the
self-consistency feedback stage. Verdicts are defined as in per_prover_table.py
(gate 0.5, SC four of five).

  python3 bootstrap_ci.py --preds runs/full_preds.npz --output runs/bootstrap_ci.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from per_prover_table import HERE, configurations, load


def group_index(benchmarks, problems) -> np.ndarray:
    keys = np.array([f"{b}\x00{p}" for b, p in zip(benchmarks, problems)])
    return np.unique(keys, return_inverse=True)[1].reshape(-1)


def bootstrap(groups, correct: dict[str, np.ndarray], resamples: int, seed: int) -> dict[str, np.ndarray]:
    """Resampled accuracy per configuration; every configuration sees the same draws."""
    n_groups = int(groups.max()) + 1
    sizes = np.bincount(groups, minlength=n_groups).astype(np.float64)
    hits = {name: np.bincount(groups, weights=values.astype(np.float64), minlength=n_groups)
            for name, values in correct.items()}
    draws = np.random.default_rng(seed).integers(0, n_groups, size=(resamples, n_groups))
    rows = sizes[draws].sum(axis=1)
    return {name: per_group[draws].sum(axis=1) / rows for name, per_group in hits.items()}


def interval(values: np.ndarray) -> list[float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return [float(low), float(high)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "lean_evaluator_benchmark.parquet")
    parser.add_argument("--preds", type=Path, required=True, help="npz from merge_predictions.py.")
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gate-threshold", type=float, default=0.5)
    parser.add_argument("--sc-threshold", type=float, default=0.8)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    frame, preds = load(args.data, args.preds)
    labels = frame["label"].astype(int) == 1
    configs = configurations(preds, args.gate_threshold, args.sc_threshold)
    names = [name for name in ("Cascade", "Cascade, SC feedback stage") if name in configs]
    correct = {name: configs[name] == labels for name in names}
    groups = group_index(frame["benchmark"], frame["problem"])
    samples = bootstrap(groups, correct, args.resamples, args.seed)

    result = {
        "rows": int(len(labels)),
        "groups": int(groups.max()) + 1,
        "resamples": args.resamples,
        "seed": args.seed,
        "accuracy": {name: {"point": float(correct[name].mean()), "ci95": interval(samples[name])}
                     for name in names},
    }
    if len(names) == 2:
        gain = samples[names[1]] - samples[names[0]]
        result["sc_cascade_gain"] = {
            "point": float(correct[names[1]].mean() - correct[names[0]].mean()),
            "ci95": interval(gain),
        }
    print(json.dumps(result, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
