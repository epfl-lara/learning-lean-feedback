#!/usr/bin/env python3
"""Score explicit verdicts on the supplied program, including verdicts in prose.

Reads the sample written by ``run.py sample`` and the ``<model>_predictions.jsonl``
and ``<model>_summary.json`` files written by ``run.py infer``. ``--annotations``
optionally maps a model name and sample index to a manually reviewed
``[verdict, evidence]`` pair for prose answers the rules below cannot resolve;
the evidence must occur in the response.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from run import MODELS, metrics, parse_verdict


PROSE_VERDICT = re.compile(
    r"^\s*(?:(?:the|this) (?:given |original |provided |above )?"
    r"Lean(?: [\d.]+)? (?:program|code) is (?P<negation>not )?"
    r"|#{1,6} *(?:final )?(?:answer|verdict)\s*\n\s*)"
    r"[*_`]*(?P<verdict>invalid|valid)\b",
    re.IGNORECASE | re.MULTILINE,
)


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def score(response, manual):
    final_line = parse_verdict(response)
    if final_line is not None:
        return final_line, "final line", None

    final = response.rsplit("</think>", maxsplit=1)[-1]
    if "<think>" in final:
        return None, None, None
    prose = "\n".join(final.split("```")[::2])
    first_line = next((line.strip() for line in prose.splitlines() if line.strip()), "")
    lead_verdict = parse_verdict(first_line)
    if lead_verdict is not None:
        return lead_verdict, "explicit prose", first_line
    if manual:
        verdict, evidence = manual
        if evidence not in prose:
            raise ValueError(f"Annotation does not match the response: {evidence}")
        return verdict, "reviewed prose", evidence

    matches = {}
    for match in PROSE_VERDICT.finditer(prose):
        verdict = int((match["verdict"].lower() == "valid") != bool(match["negation"]))
        matches[verdict] = match[0].strip()
    if len(matches) == 1:
        verdict, evidence = matches.popitem()
        return verdict, "explicit prose", evidence
    return None, None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True,
                        help="Directory with the run.py infer outputs.")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--annotations", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True, help="Results JSON.")
    parser.add_argument("--scored", type=Path, default=None, help="Optional per-row JSONL.")
    args = parser.parse_args()
    samples = load_jsonl(args.sample)
    annotations = (json.loads(args.annotations.read_text(encoding="utf-8"))
                   if args.annotations else {})
    cases = [{key: row[key] for key in ("parquet_row", "source_sha256", "benchmark", "problem",
                                      "prover_model", "label")} for row in samples]
    results = {
        "scoring": "An explicit verdict on the supplied program, including in prose. "
                   "Missing verdicts and unresolved contradictions receive no credit.",
        "models": {},
    }
    for model in args.models:
        predictions = load_jsonl(args.predictions / f"{model}_predictions.jsonl")
        run = json.loads((args.predictions / f"{model}_summary.json").read_text(encoding="utf-8"))
        for index, (case, row) in enumerate(zip(cases, predictions, strict=True)):
            for key in ("parquet_row", "source_sha256", "label"):
                if case[key] != row[key]:
                    raise ValueError(f"{model} prediction does not match sample row {index}")
            verdict, source, evidence = score(row["response"], annotations.get(model, {}).get(str(index)))
            case[model] = {
                "prediction": verdict, "verdict_source": source, "evidence": evidence,
                "final_line_prediction": row["prediction"],
                "finish_reason": row["finish_reason"], "output_tokens": row["output_tokens"],
            }
        rows = [{"label": case["label"], **case[model]} for case in cases]
        results["models"][model] = {
            "model": run["model"],
            "revision": run["revision"],
            "inference_seconds": run["inference_seconds"],
            "candidates_per_second": len(rows) / run["inference_seconds"],
            "max_output_tokens": run["sampling"]["max_tokens"],
            "overall": metrics(rows),
            "verdict_sources": dict(Counter(row["verdict_source"] or "no verdict" for row in rows)),
            "final_line_only": run["overall"],
            "by_benchmark": {
                benchmark: metrics([row for case, row in zip(cases, rows, strict=True)
                                    if case["benchmark"] == benchmark])
                for benchmark in sorted({case["benchmark"] for case in cases})
            },
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if args.scored is not None:
        with args.scored.open("w", encoding="utf-8") as handle:
            for case in cases:
                handle.write(json.dumps(case, ensure_ascii=False) + "\n")
    print(json.dumps({name: run["overall"] for name, run in results["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
