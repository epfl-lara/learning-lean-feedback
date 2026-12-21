#!/usr/bin/env python3
"""Mean and standard deviation over repeated evaluations of the same prover.

Reads the summary JSONs of evaluate_prover_lean_verifier.py (*_lean_results.json), one
per independent evaluation (for example three pass@32 or five pass@1 runs), and prints
per model, benchmark, sample count, Lean version and split the number of runs and the
mean and standard deviation across runs of:
- Pass: the percentage of the benchmark's problems solved in a run. Unsolved problems,
  including those whose check did not complete, stay in the denominator.
- Tok.: the mean number of generated tokens per response in a run.

A run's benchmark is found by matching its per-problem (index, name) pairs with the
benchmark rows, so every run must cover a whole benchmark; splits come from the rows.
The standard deviation divides by n - 1 unless --population-std is given.

Example:
    python src/eval/aggregate_runs.py results/*_lean_results.json
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def expand_inputs(values: list[str]) -> list[Path]:
    paths: list[Path] = []
    for value in values:
        matches = (sorted(Path(value).glob("*_lean_results.json")) if Path(value).is_dir()
                   else [Path(p) for p in sorted(glob.glob(value))])
        if not matches:
            raise SystemExit(f"No summary files matched {value!r}")
        for match in matches:
            if all(match.resolve() != p.resolve() for p in paths):
                paths.append(match)
    return paths


def load_benchmarks(paths: list[Path]) -> dict[str, list[tuple[str, str | None]]]:
    """Benchmark name -> (name, split) of every row, in file order."""
    benchmarks = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        benchmarks[Path(path).stem] = [(row.get("name"), row.get("split")) for row in rows]
    return benchmarks


def identify_benchmark(results: list[dict], benchmarks: dict) -> list[str]:
    """Benchmarks whose rows match the run's (index, name) pairs one to one."""
    indices = [r.get("index") for r in results]
    if not all(isinstance(i, int) for i in indices):
        return []
    return [
        bench for bench, rows in benchmarks.items()
        if sorted(indices) == list(range(len(rows)))
        and all(rows[r["index"]][0] == r.get("name") for r in results)
    ]


def run_rates(results: list[dict], rows: list) -> dict[str, tuple[float, float | None]]:
    """Split -> (solved problems in %, mean generated tokens per response)."""
    totals = defaultdict(lambda: [0, 0, 0, 0])  # problems, solved, tokens, responses
    for r in results:
        split = rows[r["index"]][1]
        for key in ["all"] + ([str(split)] if split not in (None, "") else []):
            total = totals[key]
            total[0] += 1
            total[1] += r.get("success") is True
            total[2] += r.get("total_answer_tokens") or 0
            total[3] += r.get("answers_with_token_count") or 0
    return {
        key: (100 * solved / problems, tokens / responses if responses else None)
        for key, (problems, solved, tokens, responses) in totals.items()
    }


def mean_std(values: list, population: bool, digits: int) -> str:
    values = [v for v in values if v is not None]
    if not values:
        return "n/a"
    mean = f"{statistics.fmean(values):,.{digits}f}"
    if len(values) < 2 and not population:
        return mean
    std = statistics.pstdev(values) if population else statistics.stdev(values)
    return f"{mean} ± {std:,.{digits}f}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("summaries", nargs="+",
                        help="Verifier summary JSONs, quoted globs, or directories of them.")
    parser.add_argument("--benchmarks", nargs="+", type=Path,
                        default=sorted((REPO_ROOT / "benchmarks").glob("*.jsonl")),
                        help="Benchmark JSONL files (default: the repository's benchmarks/*.jsonl).")
    parser.add_argument("--population-std", action="store_true",
                        help="Divide by n instead of n - 1 in the standard deviation.")
    args = parser.parse_args(argv)
    benchmarks = load_benchmarks(args.benchmarks)
    groups, raw_paths = defaultdict(list), defaultdict(dict)
    for path in expand_inputs(args.summaries):
        with open(path, encoding="utf-8") as f:
            summary = json.load(f)
        results = summary.get("per_problem_results") if isinstance(summary, dict) else None
        if not isinstance(results, list) or not results:
            raise SystemExit(f"{path}: no per_problem_results, not a verifier summary")
        matches = identify_benchmark(results, benchmarks)
        if len(matches) != 1:
            raise SystemExit(
                f"{path}: matches {', '.join(matches) or 'no'} benchmark; "
                "every run must cover exactly one whole benchmark"
            )
        key = (str(summary.get("model_id")), matches[0], summary.get("max_attempts"),
               str(summary.get("lean_version")))
        raw = summary.get("raw_outputs_path")
        if raw is not None and raw in raw_paths[key]:
            print(f"Warning: {path} and {raw_paths[key][raw]} check the same raw outputs {raw}",
                  file=sys.stderr)
        raw_paths[key].setdefault(raw, path)
        unchecked = sum(r.get("error") is not None for r in results)
        if unchecked:
            print(f"Warning: {path}: {unchecked} problems without a completed check count as unsolved",
                  file=sys.stderr)
        groups[key].append(run_rates(results, benchmarks[matches[0]]))

    print("| Model | Benchmark | Samples | Lean | Split | Runs | Pass (%) | Tok. |")
    print("|---|---|---:|---|---|---:|---:|---:|")
    for (model, bench, samples, lean), runs in sorted(
        groups.items(), key=lambda item: (item[0][0], item[0][1], str(item[0][2]).zfill(8), item[0][3])
    ):
        for split in sorted({s for run in runs for s in run}, key=lambda s: (s != "all", s)):
            values = [run[split] for run in runs if split in run]
            passed = mean_std([v[0] for v in values], args.population_std, 2)
            tokens = mean_std([v[1] for v in values], args.population_std, 0)
            print(f"| {model} | {bench} | {samples} | {lean} | {split} | {len(values)} | {passed} | {tokens} |")


if __name__ == "__main__":
    main()
