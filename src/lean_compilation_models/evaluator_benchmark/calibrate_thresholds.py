#!/usr/bin/env python3
"""Threshold calibration: select on the in-house validation set, apply to the benchmark.

Answers whether the cascade's edge over the one-token model survives once the
one-token threshold is chosen properly instead of defaulting to 0.5:
  - one-token @ validation max-MCC threshold
  - one-token @ threshold matching the cascade's validation false-positive rate
  - one-token @ threshold matching the cascade's validation valid recall
  - cascade with its gate threshold re-chosen at validation max-MCC
All selection happens on the validation predictions (--select-*), on a grid
with spacing 0.01; everything reported is on the evaluation benchmark
(--apply-*). Prediction files are npz archives with ``gate`` (one-token
scores) and ``feedback`` (greedy feedback verdicts) arrays aligned with the
rows of their parquet, as written by merge_predictions.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import f1_score, matthews_corrcoef

HERE = Path(__file__).resolve().parent
BENCHMARK = HERE / "data" / "lean_evaluator_benchmark.parquet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select-data", type=Path, required=True,
                        help="Parquet of the in-house validation programs (needs a 'label' column).")
    parser.add_argument("--select-preds", type=Path, required=True,
                        help="npz with gate/feedback predictions aligned with --select-data.")
    parser.add_argument("--apply-data", type=Path, default=BENCHMARK)
    parser.add_argument("--apply-preds", type=Path, required=True,
                        help="npz with gate/feedback predictions aligned with --apply-data.")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def metrics(labels, verdicts) -> dict:
    verdicts = verdicts.astype(int)
    tp = int(((verdicts == 1) & (labels == 1)).sum())
    fp = int(((verdicts == 1) & (labels == 0)).sum())
    fn = int(((verdicts == 0) & (labels == 1)).sum())
    tn = int(((verdicts == 0) & (labels == 0)).sum())
    return {
        "accuracy": float((verdicts == labels).mean()),
        "macro_f1": float(f1_score(labels, verdicts, average="macro")),
        "mcc": float(matthews_corrcoef(labels, verdicts)),
        "valid_recall": tp / max(tp + fn, 1),
        "fpr": fp / max(fp + tn, 1),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def pick(thresholds, key, target=None, maximize=None):
    if maximize is not None:
        return max(thresholds, key=lambda t: maximize[t])
    return min(thresholds, key=lambda t: abs(key[t] - target))


def load(data: Path, preds: Path):
    labels = np.array(pq.read_table(data, columns=["label"]).column("label").to_pylist())
    npz = np.load(preds)
    gate, feedback = npz["gate"], npz["feedback"]
    if len(gate) != len(labels) or len(feedback) != len(labels):
        raise SystemExit(f"{preds}: predictions do not match the {len(labels):,} rows of {data}")
    scored = np.isfinite(gate) & np.isfinite(feedback)
    return labels[scored], gate[scored], feedback[scored]


def main() -> None:
    args = parse_args()
    dev_labels, dev_gate, dev_feedback = load(args.select_data, args.select_preds)
    test_labels, gate, feedback = load(args.apply_data, args.apply_preds)
    print(f"validation n={len(dev_labels):,}  benchmark n={len(test_labels):,}")

    grid = np.round(np.arange(0.02, 0.99, 0.01), 2)
    dev_mcc, dev_fpr, dev_recall = {}, {}, {}
    for t in grid:
        m = metrics(dev_labels, dev_gate >= t)
        dev_mcc[t], dev_fpr[t], dev_recall[t] = m["mcc"], m["fpr"], m["valid_recall"]

    cascade_dev = metrics(dev_labels, (dev_gate >= 0.5) & (dev_feedback >= 0.5))
    t_mcc = pick(grid, None, maximize=dev_mcc)
    t_fpr = pick(grid, dev_fpr, target=cascade_dev["fpr"])
    t_recall = pick(grid, dev_recall, target=cascade_dev["valid_recall"])

    gate_grid_mcc = {t: metrics(dev_labels, (dev_gate >= t) & (dev_feedback >= 0.5))["mcc"]
                     for t in grid}
    t_gate = pick(grid, None, maximize=gate_grid_mcc)

    labels = test_labels
    result = {
        "validation": {"n": int(len(dev_labels)), "cascade@0.5": cascade_dev,
                       "chosen": {"one_token_max_mcc": float(t_mcc),
                                  "one_token_matched_fpr": float(t_fpr),
                                  "one_token_matched_recall": float(t_recall),
                                  "cascade_gate_max_mcc": float(t_gate)}},
        "benchmark": {
            "one-token@0.5": metrics(labels, gate >= 0.5),
            f"one-token@{t_mcc} (validation max-MCC)": metrics(labels, gate >= t_mcc),
            f"one-token@{t_fpr} (matched cascade FPR)": metrics(labels, gate >= t_fpr),
            f"one-token@{t_recall} (matched cascade recall)": metrics(labels, gate >= t_recall),
            "cascade@gate0.5": metrics(labels, (gate >= 0.5) & (feedback >= 0.5)),
            f"cascade@gate{t_gate} (validation max-MCC)": metrics(
                labels, (gate >= t_gate) & (feedback >= 0.5)),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, m in result["benchmark"].items():
        print(f"{name:45s} acc={m['accuracy']:.4f} mcc={m['mcc']:.4f} "
              f"recall={m['valid_recall']:.4f} fpr={m['fpr']:.4f}")


if __name__ == "__main__":
    main()
