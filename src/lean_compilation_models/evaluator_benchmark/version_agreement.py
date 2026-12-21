#!/usr/bin/env python3
"""Lean-version label agreement: the same programs verified under two toolchains.

Joins the Pythagoras-Prover-4B rows of the primary benchmark (Lean v4.15.0)
with the lean-version-ablation build of the same runs verified under Lean
v4.9.0-rc1, by source hash, and counts agreeing verdicts and flips in each
direction. The ablation parquet comes from build_benchmark.py:

  python3 build_benchmark.py --add <v4.9.0-rc1 *_lean_results.json ...> \\
      --add-cohort lean-version-ablation --cohort lean-version-ablation \\
      --output data/pythagoras_lean_v4.9.0-rc1.parquet \\
      --manifest data/manifest_lean_v4.9.0-rc1.json
  python3 version_agreement.py --ablation data/pythagoras_lean_v4.9.0-rc1.parquet
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
PYTHAGORAS = "Pythagoras-LM/Pythagoras-Prover-4B"


def load(parquet: Path):
    names = pq.read_schema(parquet).names
    columns = ["label", "prover_model"]
    columns.append("source_sha256" if "source_sha256" in names else "source")
    table = pq.read_table(parquet, columns=columns)
    frame = {name: np.array(table.column(name).to_pylist()) for name in ("label", "prover_model")}
    if "source_sha256" in names:
        frame["source_sha256"] = np.array(table.column("source_sha256").to_pylist())
    else:
        frame["source_sha256"] = np.array([hashlib.sha256(source.encode("utf-8")).hexdigest()
                                           for source in table.column("source").to_pylist()])
    return frame


def version_transfer(new, old) -> dict:
    """Same generations, two toolchains: label flips."""
    pythagoras = new["prover_model"] == PYTHAGORAS
    new_labels = {s: int(l) for s, l in zip(new["source_sha256"][pythagoras], new["label"][pythagoras])}
    old_labels = {s: int(l) for s, l in zip(old["source_sha256"], old["label"])}
    shared = sorted(set(new_labels) & set(old_labels))
    flips_01 = sum(old_labels[s] == 0 and new_labels[s] == 1 for s in shared)
    flips_10 = sum(old_labels[s] == 1 and new_labels[s] == 0 for s in shared)
    return {
        "programs_scored_under_both_toolchains": len(shared),
        "only_v4.9.0-rc1": len(set(old_labels) - set(new_labels)),
        "only_v4.15.0": len(set(new_labels) - set(old_labels)),
        "label_agreement": float(np.mean([old_labels[s] == new_labels[s] for s in shared])),
        "flips_invalid_to_valid": int(flips_01),
        "flips_valid_to_invalid": int(flips_10),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--primary", type=Path, default=HERE / "data" / "lean_evaluator_benchmark.parquet",
                        help="Primary benchmark, Lean v4.15.0.")
    parser.add_argument("--ablation", type=Path, required=True,
                        help="Pythagoras runs re-verified under Lean v4.9.0-rc1.")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = version_transfer(load(args.primary), load(args.ablation))
    print(f"{report['programs_scored_under_both_toolchains']:,} programs under both toolchains, "
          f"label agreement {report['label_agreement']:.4f} "
          f"(0->1 {report['flips_invalid_to_valid']:,}, 1->0 {report['flips_valid_to_invalid']:,})")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
