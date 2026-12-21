#!/usr/bin/env python3
"""Verdict metrics from saved predictions, pooled (Table 3) and by prover (Table 4).

Reads the benchmark parquet and a merge_predictions.py npz whose arrays are
aligned with its rows: ``gate`` (one-token probabilities) and ``feedback``
(greedy feedback verdicts), optionally ``feedback_sc`` (five-sample vote
fractions), ``feedback_fp8`` (greedy FP8 verdicts) and ``encoder`` (ModernBERT
probabilities). A configuration accepts a row when its score reaches the
threshold; a cascade accepts when the gate and its feedback stage both accept.
The classifier and gate threshold is 0.5 and self-consistency needs four of five
valid votes (0.8). ``--extra-gate-thresholds`` adds one-token and cascade rows
at other gate thresholds, e.g. the validation-selected 0.86 and 0.82.

  python3 per_prover_table.py --preds runs/full_preds.npz --extra-gate-thresholds 0.86 0.82 \\
      --output runs/per_prover_table.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
TABLE4 = ("Feedback 4B", "One-token 8B", "Cascade")


def configurations(preds, gate_threshold=0.5, sc_threshold=0.8, extra_gate_thresholds=()):
    """Name -> boolean accept array for every configuration the arrays support."""
    gate = preds["gate"] >= gate_threshold
    feedback = preds["feedback"] >= 0.5
    configs = {}
    if "encoder" in preds:
        configs["ModernBERT-large"] = preds["encoder"] >= 0.5
    configs["One-token 8B"] = gate
    configs["Feedback 4B"] = feedback
    configs["Cascade"] = gate & feedback
    if "feedback_sc" in preds:
        configs["Feedback 4B, SC"] = preds["feedback_sc"] >= sc_threshold
        configs["Cascade, SC feedback stage"] = gate & (preds["feedback_sc"] >= sc_threshold)
    if "feedback_fp8" in preds:
        configs["Cascade, FP8 feedback stage"] = gate & (preds["feedback_fp8"] >= 0.5)
    for threshold in extra_gate_thresholds:
        configs[f"One-token 8B @{threshold:g}"] = preds["gate"] >= threshold
        configs[f"Cascade, gate @{threshold:g}"] = (preds["gate"] >= threshold) & feedback
    return configs


def auroc(labels, scores):
    """Probability that a valid row outscores an invalid one, ties counting half."""
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    # Average ranks over ties.
    _, start, counts = np.unique(sorted_scores, return_index=True, return_counts=True)
    ranks[order] = np.repeat(start + (counts + 1) / 2.0, counts)
    positives = labels == 1
    n_pos, n_neg = int(positives.sum()), int((~positives).sum())
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def metric_block(labels, accepts):
    valid = labels == 1
    tp = int((accepts & valid).sum())
    fp = int((accepts & ~valid).sum())
    fn = int((~accepts & valid).sum())
    tn = int((~accepts & ~valid).sum())
    f1_valid = 2 * tp / max(2 * tp + fp + fn, 1)
    f1_invalid = 2 * tn / max(2 * tn + fn + fp, 1)
    denominator = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "n": len(labels),
        "accuracy": (tp + tn) / len(labels),
        "macro_f1": (f1_valid + f1_invalid) / 2,
        "mcc": (tp * tn - fp * fn) / denominator if denominator else 0.0,
        "valid_recall": tp / max(tp + fn, 1),
        "fpr": fp / max(fp + tn, 1),
    }


def load(data: Path, preds_path: Path):
    table = pq.read_table(data, columns=["label", "prover_model", "benchmark", "problem"])
    frame = {name: np.array(table.column(name).to_pylist()) for name in table.column_names}
    with np.load(preds_path) as archive:
        preds = {name: archive[name].astype(np.float64) for name in archive.files}
    for name, values in preds.items():
        if len(values) != len(frame["label"]):
            raise SystemExit(f"{name}: {len(values)} predictions vs {len(frame['label'])} rows")
        if np.isnan(values).any():
            raise SystemExit(f"{name}: {int(np.isnan(values).sum())} rows were never scored")
    missing = {"gate", "feedback"} - set(preds)
    if missing:
        raise SystemExit(f"{preds_path} lacks {sorted(missing)}")
    return frame, preds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "lean_evaluator_benchmark.parquet")
    parser.add_argument("--preds", type=Path, required=True, help="npz from merge_predictions.py.")
    parser.add_argument("--gate-threshold", type=float, default=0.5)
    parser.add_argument("--sc-threshold", type=float, default=0.8,
                        help="Vote fraction for self-consistency acceptance (0.6 = three of five).")
    parser.add_argument("--extra-gate-thresholds", type=float, nargs="*", default=[])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    frame, preds = load(args.data, args.preds)
    labels = frame["label"].astype(int)
    configs = configurations(preds, args.gate_threshold, args.sc_threshold, args.extra_gate_thresholds)
    result = {
        "rows": len(labels),
        "valid_fraction": float(labels.mean()),
        "pooled": {name: metric_block(labels, accepts) for name, accepts in configs.items()},
        "auroc": {name: auroc(labels, preds[name])
                  for name in ("encoder", "gate", "feedback_sc") if name in preds},
        "per_prover": {},
    }
    for prover in sorted(set(frame["prover_model"].tolist())):
        mask = frame["prover_model"] == prover
        result["per_prover"][prover] = {
            "n": int(mask.sum()),
            "valid_fraction": float(labels[mask].mean()),
            **{name: metric_block(labels[mask], accepts[mask])["accuracy"]
               for name, accepts in configs.items()},
        }

    print(f"{result['rows']:,} rows, valid fraction {result['valid_fraction']:.3f}\n")
    print(f"{'evaluator':36s}{'accuracy':>10s}{'macro F1':>10s}{'MCC':>8s}{'recall':>8s}")
    for name, block in result["pooled"].items():
        print(f"{name:36s}{block['accuracy']:10.3f}{block['macro_f1']:10.3f}"
              f"{block['mcc']:8.3f}{block['valid_recall']:8.3f}")
    print("AUROC: " + ", ".join(f"{name} {value:.3f}" for name, value in result["auroc"].items()))
    print(f"\n{'prover':40s}{'valid':>8s}" + "".join(f"{name:>14s}" for name in TABLE4))
    for prover, row in result["per_prover"].items():
        print(f"{prover:40s}{row['valid_fraction']:8.3f}" + "".join(f"{row[name]:14.3f}" for name in TABLE4))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
