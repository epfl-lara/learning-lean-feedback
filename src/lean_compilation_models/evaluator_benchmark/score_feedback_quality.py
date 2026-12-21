#!/usr/bin/env python3
"""Score the feedback evaluator's PREDICTED compiler feedback against Lean's real feedback.

The validity metrics elsewhere in this directory only ask whether the model got
valid/invalid right. They say nothing about whether the feedback it wrote to justify
that verdict was accurate -- a model can classify well while inventing diagnostics.
This measures the feedback itself.

  PREDICTED : the model's generation, saved during the benchmark run (no GPU needed).
  GOLD      : the same program annotated by the real Lean compiler, produced by
              src/data/annotate_lean_feedback.py.

Results are split by label, because the two cases ask different things: on a valid
proof the model should predict proof states and no error; on an invalid one it should
predict the error Lean actually reports. The label split uses the stored benchmark
labels; ``acceptance`` breaks each label down into traces with a predicted error,
output-limit stops without one, and acceptances.

  python3 build_feedback_sample.py --generations runs/gens_0-4.jsonl runs/gens_5-9.jsonl
  python3 ../../data/annotate_lean_feedback.py --input_path feedback_quality/sample.jsonl \
      --output_path feedback_quality/annotated.jsonl --lean_version v4.15.0
  python3 score_feedback_quality.py --per-row feedback_quality/per_row.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "feedback_generator"))

from feedback_quality import feedback_quality  # noqa: E402
from feedback_validity import classify_generated_feedback  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotated", type=Path,
                        default=HERE / "feedback_quality" / "annotated.jsonl")
    parser.add_argument("--generations", type=Path, default=None,
                        help="Generations file for annotated rows that carry no gen_file.")
    parser.add_argument("--output", type=Path,
                        default=HERE / "feedback_quality" / "quality_results.json")
    parser.add_argument("--per-row", type=Path, default=None,
                        help="Optional JSONL of per-row metrics for inspection.")
    return parser.parse_args()


def summarize(rows: list[dict], keys: list[str]) -> dict:
    out = {"n": len(rows)}
    for key in keys:
        values = [r[key] for r in rows if r.get(key) is not None]
        if values:
            out[key] = float(np.mean(values))
    return out


def main() -> None:
    args = parse_args()
    generation_files: dict[str, list[dict]] = {}

    def load_generations(path: str) -> list[dict]:
        if path not in generation_files:
            generation_files[path] = [
                json.loads(line) for line in Path(path).open(encoding="utf-8")
            ]
        return generation_files[path]

    annotated = [json.loads(line) for line in args.annotated.open(encoding="utf-8")]
    print(f"annotated: {len(annotated):,}")

    per_row: list[dict] = []
    skipped_no_gold = 0
    label_disagreement = 0
    for row in annotated:
        gold = row.get("answer_feedback")
        if not isinstance(gold, str) or not gold.strip():
            skipped_no_gold += 1
            continue
        # Samples from build_feedback_sample.py name their generations file per
        # row; --generations covers rows without one.
        gen_file = row.get("gen_file") or args.generations
        if gen_file is None:
            raise SystemExit("annotated row has no gen_file; pass --generations")
        generation = load_generations(str(gen_file))[row["gen_index"]]
        # The sample was built by index into the benchmark run, so this must hold.
        assert generation["position"] == row["gen_index"], "generation/annotation misalignment"
        predicted = generation["generated"]

        metrics = dict(feedback_quality(predicted, gold))
        verdict = classify_generated_feedback(predicted)
        sample = generation["samples"][0]
        truncated = sample["finish_reason"] == "length"

        # Lean re-verified the program during annotation; disagreeing with the stored
        # label would mean the benchmark label is unreliable for this row.
        lean_valid = row.get("valid")
        if lean_valid is not None and bool(lean_valid) != bool(row["label"]):
            label_disagreement += 1

        metrics.update({
            "gen_index": row["gen_index"],
            "label": int(row["label"]),
            "benchmark": row.get("benchmark"),
            "problem": row.get("problem"),
            "prover_model": row.get("prover_model"),
            "truncated": bool(truncated),
            # The evaluator also scores a prompt that overflows the window as invalid.
            "output_limit": sample["finish_reason"] in ("length", "prompt_overflow"),
            "predicted_is_valid": bool(verdict.is_valid),
            "predicted_has_error": bool(verdict.has_error_feedback),
            "predicted_blocks": verdict.feedback_block_count,
            "lean_reverified_valid": None if lean_valid is None else bool(lean_valid),
        })
        per_row.append(metrics)

    if not per_row:
        raise SystemExit("no rows with gold feedback")

    metric_keys = [k for k, v in per_row[0].items()
                   if isinstance(v, (int, float)) and k not in
                   {"gen_index", "label", "predicted_blocks"}]

    result = {
        "rows_scored": len(per_row),
        "skipped_no_gold": skipped_no_gold,
        "label_disagreement_with_lean": label_disagreement,
        "overall": summarize(per_row, metric_keys),
        "by_label": {
            "valid": summarize([r for r in per_row if r["label"] == 1], metric_keys),
            "invalid": summarize([r for r in per_row if r["label"] == 0], metric_keys),
        },
        "completed_only": summarize([r for r in per_row if not r["truncated"]], metric_keys),
    }
    # Verdicts as the evaluator scores them: the trace parser, then the output-limit
    # policy (a truncated trace is rejected even if it parses valid).
    result["acceptance"] = {}
    for name, label in (("valid", 1), ("invalid", 0)):
        rows = [r for r in per_row if r["label"] == label]
        accepted = [r["predicted_is_valid"] and not r["output_limit"] for r in rows]
        result["acceptance"][name] = {
            "n": len(rows),
            "predicted_error": sum(r["predicted_has_error"] for r in rows),
            "predicted_error_accepted": sum(
                a and r["predicted_has_error"] for a, r in zip(accepted, rows)),
            "no_error_output_limit": sum(
                r["output_limit"] and not r["predicted_has_error"] for r in rows),
            "no_error_parser_rejected": sum(
                not (r["output_limit"] or r["predicted_has_error"] or r["predicted_is_valid"])
                for r in rows),
            "accepted": sum(accepted),
        }
    for group_key, out_key in (("prover_model", "by_prover"), ("benchmark", "by_benchmark")):
        names = sorted({r[group_key] for r in per_row if r.get(group_key)})
        if len(names) > 1:
            result[out_key] = {
                name: {
                    "all": summarize([r for r in per_row if r.get(group_key) == name], metric_keys),
                    "valid": summarize([r for r in per_row
                                        if r.get(group_key) == name and r["label"] == 1], metric_keys),
                    "invalid": summarize([r for r in per_row
                                          if r.get(group_key) == name and r["label"] == 0], metric_keys),
                }
                for name in names
            }

    print(f"\nscored {result['rows_scored']:,} rows "
          f"(skipped {skipped_no_gold} with no gold, "
          f"{label_disagreement} label disagreements with Lean re-verification)")
    order = ["block_f1", "anchored_block_f1", "token_f1", "similarity",
             "block_precision", "block_recall", "error_agreement"]
    shown = [k for k in order if k in result["overall"]] + \
            [k for k in sorted(result["overall"]) if k not in order]
    print(f"\n{'metric':30s}{'overall':>10s}{'valid':>10s}{'invalid':>10s}")
    for key in shown:
        o = result["overall"].get(key)
        v = result["by_label"]["valid"].get(key)
        i = result["by_label"]["invalid"].get(key)
        if o is None:
            continue
        fmt = lambda x: f"{x:>10.4f}" if isinstance(x, float) else f"{'-':>10s}"
        print(f"  {key:28s}{fmt(o)}{fmt(v)}{fmt(i)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.per_row:
        with args.per_row.open("w", encoding="utf-8") as handle:
            for row in per_row:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
