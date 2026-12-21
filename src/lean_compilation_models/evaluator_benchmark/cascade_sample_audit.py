#!/usr/bin/env python3
"""Reconstruct the 2,004-program feedback sample and score saved cascade stages on it.

The feedback-quality sample (build_feedback_sample.py) takes 334 programs per
(prover, label) cell, seed 42, from the greedy generations of buckets 0-4 and
5-9. Those runs saved one record per position, including prompt overflows, so
the same programs can be selected from the benchmark parquet alone. ``sample``
writes them with their ``parquet_row``; ``score`` scores one-token gate
probabilities and binary greedy feedback verdicts for those rows, alone and as
the cascade, for the off-the-shelf comparison table.

  python3 cascade_sample_audit.py sample --output feedback_quality/cascade_sample.parquet
  # gate (one-token, batch 4) and greedy feedback predictions on the sample:
  #   evaluate_on_benchmark.py --data feedback_quality/cascade_sample.parquet --save-predictions ...
  python3 cascade_sample_audit.py score --gate gate.npy --feedback feedback.npy \\
      --output feedback_quality/cascade_sample_results.json
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "data" / "lean_evaluator_benchmark.parquet"
DEFAULT_SAMPLE = HERE / "feedback_quality" / "cascade_sample.parquet"
THRESHOLD = 0.5
PER_CELL = 334
SEED = 42


def select_feedback_sample(metadata, per_cell=PER_CELL, seed=SEED):
    """Parquet rows of the feedback sample, in build_feedback_sample.py order.

    ``metadata`` holds one dict per benchmark row with bucket, prover_model and label.
    """
    cells = defaultdict(list)
    # The builder visits buckets 0-4, then 5-9, in parquet order.
    for start in (0, 5):
        for index, row in enumerate(metadata):
            if start <= row["bucket"] < start + 5:
                cells[row["prover_model"], row["label"]].append(index)

    rng = np.random.default_rng(seed)
    selected = []
    for key in sorted(cells):
        choices = cells[key]
        selected.extend(choices[i] for i in sorted(rng.choice(len(choices), per_cell, replace=False)))
    return selected


def build_sample(benchmark_path, output, feedback_sample=None):
    benchmark = pq.read_table(benchmark_path)
    metadata = benchmark.select(["bucket", "prover_model", "label"]).to_pylist()
    selected = select_feedback_sample(metadata)
    table = benchmark.take(selected).append_column("parquet_row", pa.array(selected, type=pa.int64()))
    rows = table.select(["benchmark", "bucket", "label", "prover_model", "source_sha256"]).to_pylist()
    if len(rows) != 2004 or len({row["source_sha256"] for row in rows}) != 2004:
        raise ValueError("Expected 2,004 distinct programs")
    if feedback_sample is not None:
        with feedback_sample.open(encoding="utf-8") as handle:
            built = [json.loads(line)["parquet_row"] for line in handle]
        if built != selected:
            raise ValueError(f"{feedback_sample} selects different programs")
        print(f"Matches the programs of {feedback_sample}")

    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output)
    print(f"Reconstructed {len(rows)} programs into {output}")


def score_stages(sample, gate_path, feedback_path, provenance, output, verdicts_path):
    table = pq.read_table(sample, columns=["parquet_row", "source_sha256", "label", "benchmark", "status"])
    rows = table.to_pylist()
    labels = np.array([row["label"] for row in rows])
    gate = np.load(gate_path)
    feedback = np.load(feedback_path)
    if gate.shape != labels.shape or feedback.shape != labels.shape:
        raise ValueError("Prediction arrays must have one entry per audit row")
    if np.any(~np.isfinite(gate) | (gate < 0.0) | (gate > 1.0)) or np.any(~np.isin(feedback, [0, 1])):
        raise ValueError("Expected finite gate probabilities and binary feedback verdicts")
    gate_accepts = gate >= THRESHOLD
    feedback_accepts = feedback.astype(bool)
    cascade_accepts = gate_accepts & feedback_accepts

    def metrics(accepts):
        valid = labels == 1
        tp = int((accepts & valid).sum())
        fp = int((accepts & ~valid).sum())
        positives = int(valid.sum())
        negatives = len(valid) - positives
        return {
            "valid_accepted": tp,
            "valid_total": positives,
            "invalid_accepted": fp,
            "invalid_total": negatives,
            "accuracy": (tp + negatives - fp) / len(valid),
            "recall": tp / positives,
            "false_positive_rate": fp / negatives,
        }

    result = {
        "prediction_provenance": provenance,
        "sample_sha256": hashlib.sha256(sample.read_bytes()).hexdigest(),
        "gate_threshold": THRESHOLD,
        "gate_only": metrics(gate_accepts),
        "feedback_only": metrics(feedback_accepts),
        "cascade": metrics(cascade_accepts),
    }
    if verdicts_path is not None:
        with verdicts_path.open("w", encoding="utf-8") as handle:
            for i, row in enumerate(rows):
                row.update(gate_probability=float(gate[i]), feedback_accepts=bool(feedback_accepts[i]),
                           cascade_accepts=bool(cascade_accepts[i]))
                handle.write(json.dumps(row) + "\n")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subs = parser.add_subparsers(dest="command", required=True)
    build = subs.add_parser("sample")
    build.add_argument("--data", type=Path, default=DEFAULT_DATA)
    build.add_argument("--output", type=Path, default=DEFAULT_SAMPLE)
    build.add_argument("--feedback-sample", type=Path, default=None,
                       help="Optional build_feedback_sample.py output to check against.")
    score = subs.add_parser("score")
    score.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    score.add_argument("--gate", type=Path, required=True,
                       help="One-token probabilities, one per sample row (.npy).")
    score.add_argument("--feedback", type=Path, required=True,
                       help="Greedy feedback verdicts (0/1), one per sample row (.npy).")
    score.add_argument("--provenance", default=None, help="Free-text note stored in the result.")
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--verdicts", type=Path, default=None, help="Optional per-row JSONL.")
    args = parser.parse_args()
    if args.command == "sample":
        build_sample(args.data, args.output, args.feedback_sample)
    else:
        score_stages(args.sample, args.gate, args.feedback, args.provenance, args.output, args.verdicts)


if __name__ == "__main__":
    main()
