#!/usr/bin/env python3
"""Build a Lean-evaluator benchmark from prover runs verified by the Lean compiler.

Each row is one generated Lean program together with the verdict the real Lean
compiler gave it, reconstructed exactly as ``evaluate_prover_lean_verifier``
assembled the source it compiled. Runs are registered in ``runs.json`` (created
by ``--add``) so the benchmark can be rebuilt reproducibly as more prover runs
land. The released build of the six public-prover runs is the Hugging Face
dataset EPFL-LARA/lean-evaluation-benchmark; ``fetch_benchmark.py`` downloads it
in this script's output layout.

Every registered run carries a ``cohort`` tag and one build assembles one
cohort (default ``primary``). The primary benchmark holds only external,
publicly known provers, each trained by its own authors on its own data, all
verified under Lean v4.15.0 — the toolchain the evaluators were trained
against. In-house prover runs belong in a separate cohort (their generator
shares a training pipeline with the evaluators, so they are not a fair OOD
test), and the Pythagoras runs re-verified under a mismatched toolchain form
the ``lean-version-ablation`` cohort.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import evaluate_prover_lean_verifier as verifier


HERE = Path(__file__).resolve().parent
DEFAULT_REGISTRY = HERE / "runs.json"
DEFAULT_OUTPUT = HERE / "data" / "lean_evaluator_benchmark.parquet"
DEFAULT_MANIFEST = HERE / "data" / "manifest.json"

# Statuses carrying a real compiler verdict. ``exception`` (timeout, OOM,
# infrastructure) has valid=None and no ground truth. ``precheck_failed``
# candidates were rejected before Lean ever ran, so they measure output
# well-formedness rather than compiler acceptance.
SCORED_STATUSES = {"passed": 1, "failed": 0, "wrong_declaration": 0}

SCHEMA = pa.schema(
    [
        pa.field("run_id", pa.string(), nullable=False),
        pa.field("benchmark", pa.string(), nullable=False),
        pa.field("prover_model", pa.string(), nullable=False),
        pa.field("lean_version", pa.string(), nullable=False),
        pa.field("problem", pa.string(), nullable=False),
        pa.field("sample_id", pa.int64(), nullable=True),
        pa.field("candidate_index", pa.int64(), nullable=False),
        pa.field("source", pa.large_string(), nullable=False),
        pa.field("label", pa.int8(), nullable=False),
        pa.field("status", pa.string(), nullable=False),
        pa.field("error_kind", pa.string(), nullable=True),
        pa.field("source_chars", pa.int64(), nullable=False),
        pa.field("source_sha256", pa.string(), nullable=False),
        pa.field("bucket", pa.int16(), nullable=False),
    ]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--add",
        nargs="*",
        type=Path,
        default=[],
        help="Register these *_lean_results.json files, then rebuild.",
    )
    parser.add_argument(
        "--add-cohort",
        default="primary",
        help="Cohort tag assigned to runs registered via --add.",
    )
    parser.add_argument(
        "--cohort",
        default="primary",
        help="Which cohort of registered runs to build ('all' for every run).",
    )
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Keep byte-identical programs instead of deduplicating them.",
    )
    parser.add_argument("--list", action="store_true", help="Show registered runs and exit.")
    return parser.parse_args()


def load_registry(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    runs = json.loads(path.read_text(encoding="utf-8"))["runs"]
    for entry in runs:
        entry.setdefault("cohort", "primary")
    return runs


def save_registry(path: Path, runs: list[dict]) -> None:
    path.write_text(json.dumps({"runs": runs}, indent=2) + "\n", encoding="utf-8")


def run_identifier(results_path: Path) -> str:
    stem = results_path.name
    for suffix in ("_raw_lean_results.json", ".json"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem


def resolve_raw_outputs(results: dict, results_path: Path) -> Path:
    """Locate the raw generations, preferring a sibling file over a stale path."""
    recorded = results.get("raw_outputs_path")
    candidates = []
    if isinstance(recorded, str) and recorded:
        recorded_path = Path(recorded)
        candidates.append(results_path.parent / recorded_path.name)
        candidates.append(recorded_path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate raw outputs for {results_path.name}; tried {candidates}"
    )


def benchmark_name(raw: dict, results_path: Path) -> str:
    input_path = raw.get("input_path")
    if isinstance(input_path, str) and input_path.strip():
        return Path(input_path).stem
    return "unknown"


def extract_run(results_path: Path, run_id: str | None = None) -> tuple[list[dict], dict]:
    """Reconstruct (source, compiler verdict) rows for one verified prover run."""
    results = json.loads(results_path.read_text(encoding="utf-8"))
    raw_path = resolve_raw_outputs(results, results_path)
    raw = json.loads(raw_path.read_text(encoding="utf-8"))

    run_id = run_id or run_identifier(results_path)
    bench = benchmark_name(raw, results_path)
    prover_model = str(results.get("model_id", "unknown"))
    lean_version = str(results.get("lean_version", "unknown"))
    max_heartbeats = int(results.get("max_heartbeats", verifier.DEFAULT_MAX_HEARTBEATS))

    # Join on positional index, NOT name: ProofNet reuses problem names (19 names
    # span 41 entries), and a name-keyed dict silently keeps only the last, pairing
    # one problem's verdicts with another's generations. per_problem_results and
    # raw["problems"] are both index-aligned, and the name is kept as a checksum.
    raw_by_index = list(raw.get("problems", []))
    rows: list[dict] = []
    stats: Counter[str] = Counter()

    for problem_result in results.get("per_problem_results", []):
        position = problem_result.get("index")
        raw_problem = (
            raw_by_index[position]
            if isinstance(position, int) and 0 <= position < len(raw_by_index)
            else None
        )
        if raw_problem is None:
            stats["missing_raw_problem"] += 1
            continue
        if raw_problem.get("name") != problem_result.get("name"):
            # Index alignment is the contract; a name disagreement means it broke.
            stats["index_name_disagreement"] += 1
            continue

        # ``collect_candidate_answers`` drops empty generations; candidate_index
        # refers to that filtered list, so filter identically here.
        candidates = [
            output
            for output in raw_problem.get("outputs", [])
            if isinstance(output, dict)
            and isinstance(output.get("lean_code"), str)
            and output["lean_code"].strip()
        ]
        header = verifier.resolve_problem_header(raw_problem)
        by_sample_id = {
            candidate["sample_id"]: candidate
            for candidate in candidates
            if candidate.get("sample_id") is not None
        }

        for diagnostic in problem_result.get("candidate_results", []):
            status = diagnostic.get("status")
            if status not in SCORED_STATUSES:
                stats[f"skipped_{status}"] += 1
                continue

            # ``candidate_index`` is positional over the diagnostics the
            # verifier emitted, which can skip a candidate; joining on
            # sample_id is the reliable key. Fall back to the index only when
            # a run predates sample ids.
            index = diagnostic.get("candidate_index")
            sample_id = diagnostic.get("sample_id")
            candidate = by_sample_id.get(sample_id) if sample_id is not None else None
            if candidate is None:
                if not isinstance(index, int) or index >= len(candidates):
                    stats["unmatched_candidate"] += 1
                    continue
                candidate = candidates[index]
                if candidate.get("sample_id") != sample_id:
                    stats["sample_id_mismatch"] += 1
                    continue

            lean_code = verifier.remove_feedback_and_state_blocks(
                candidate["lean_code"].strip()
            ).strip()
            context, theorem_code, found = verifier.split_lean_context_and_declaration(
                lean_code
            )
            if not found or not theorem_code:
                stats["no_declaration"] += 1
                continue

            merged = verifier.merge_headers(
                header if header else verifier.LEAN4_DEFAULT_HEADER, context
            )
            source = verifier.ensure_max_heartbeats(
                f"{merged}\n{theorem_code}", max_heartbeats
            )
            digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
            rows.append(
                {
                    "run_id": run_id,
                    "benchmark": bench,
                    "prover_model": prover_model,
                    "lean_version": lean_version,
                    "problem": problem_result["name"],
                    "sample_id": diagnostic.get("sample_id"),
                    "candidate_index": index,
                    "source": source,
                    "label": SCORED_STATUSES[status],
                    "status": status,
                    "error_kind": diagnostic.get("error_kind"),
                    "source_chars": len(source),
                    "source_sha256": digest,
                    "bucket": int(digest[:4], 16) % 100,
                }
            )
            stats["rows"] += 1

    summary = {
        "run_id": run_id,
        "benchmark": bench,
        "prover_model": prover_model,
        "lean_version": lean_version,
        "results_path": str(results_path),
        "raw_outputs_path": str(raw_path),
        "rows": stats["rows"],
        "valid": sum(row["label"] for row in rows),
        "reported_pass_rate": results.get("overall_pass_rate"),
        "skipped": {k: v for k, v in sorted(stats.items()) if k != "rows"},
    }
    return rows, summary


def main() -> None:
    args = parse_args()
    runs = load_registry(args.registry)

    if args.list:
        for entry in runs:
            print(f"[{entry['cohort']}] {entry['run_id']}  {entry['results_path']}")
        return

    known = {entry["results_path"] for entry in runs}
    for results_path in args.add:
        resolved = results_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        if str(resolved) in known:
            print(f"Already registered, skipping: {resolved.name}")
            continue
        runs.append(
            {
                "run_id": run_identifier(resolved),
                "results_path": str(resolved),
                "cohort": args.add_cohort,
            }
        )
        known.add(str(resolved))
        print(f"Registered {resolved.name} in cohort {args.add_cohort!r}")

    selected = [
        entry for entry in runs if args.cohort == "all" or entry["cohort"] == args.cohort
    ]
    if not selected:
        raise SystemExit(
            f"No registered runs in cohort {args.cohort!r}. "
            "Pass --add <path to *_lean_results.json> or pick another --cohort."
        )

    all_rows: list[dict] = []
    summaries: list[dict] = []
    for entry in selected:
        rows, summary = extract_run(Path(entry["results_path"]), entry.get("run_id"))
        print(
            f"{summary['run_id']}: {summary['rows']:,} rows, "
            f"{summary['valid'] / max(summary['rows'], 1):.4f} valid "
            f"(run reported pass rate {summary['reported_pass_rate']})",
            flush=True,
        )
        if summary["skipped"]:
            print(f"    excluded: {summary['skipped']}", flush=True)
        all_rows.extend(rows)
        summaries.append(summary)

    duplicates_removed = 0
    conflicting_rows_dropped = 0
    conflicts: set[tuple[str, str]] = set()
    if not args.keep_duplicates:
        # A program is only the same data point under the same Lean version:
        # v4.9 and v4.15 can legitimately disagree about identical source.
        labels_by_key: dict[tuple[str, str], set[int]] = {}
        for row in all_rows:
            key = (row["source_sha256"], row["lean_version"])
            labels_by_key.setdefault(key, set()).add(row["label"])
        # Identical source + identical Lean version landing on both verdicts
        # means the verifier was nondeterministic (heartbeat/timeout edge), so
        # the ground truth is unreliable. Drop those programs entirely.
        conflicts = {key for key, labels in labels_by_key.items() if len(labels) > 1}

        seen: set[tuple[str, str]] = set()
        deduplicated: list[dict] = []
        for row in all_rows:
            key = (row["source_sha256"], row["lean_version"])
            if key in conflicts:
                conflicting_rows_dropped += 1
                continue
            if key in seen:
                duplicates_removed += 1
                continue
            seen.add(key)
            deduplicated.append(row)
        all_rows = deduplicated

    args.output.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(all_rows, schema=SCHEMA)
    pq.write_table(table, args.output, compression="zstd")

    per_benchmark: dict[str, dict] = {}
    for row in all_rows:
        entry = per_benchmark.setdefault(row["benchmark"], {"rows": 0, "valid": 0})
        entry["rows"] += 1
        entry["valid"] += row["label"]

    lean_versions = sorted({row["lean_version"] for row in all_rows})
    if args.cohort == "primary" and len(lean_versions) > 1:
        print(
            f"WARNING: primary cohort mixes Lean versions {lean_versions}; "
            "labels are only comparable within one toolchain.",
            file=sys.stderr,
        )

    manifest = {
        "output": str(args.output),
        "cohort": args.cohort,
        "lean_versions": lean_versions,
        "rows": len(all_rows),
        "valid": sum(row["label"] for row in all_rows),
        "valid_fraction": sum(row["label"] for row in all_rows) / max(len(all_rows), 1),
        "deduplicated": not args.keep_duplicates,
        "duplicates_removed": duplicates_removed,
        "conflicting_programs_dropped": len(conflicts),
        "conflicting_rows_dropped": conflicting_rows_dropped,
        "per_benchmark": per_benchmark,
        "runs": summaries,
    }
    save_registry(args.registry, runs)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"\nWrote {len(all_rows):,} rows "
        f"({manifest['valid_fraction']:.4f} valid) to {args.output}"
    )
    if duplicates_removed or conflicting_rows_dropped:
        print(
            f"Removed {duplicates_removed:,} duplicate programs; dropped "
            f"{conflicting_rows_dropped:,} rows from {len(conflicts):,} programs "
            f"whose verdict was nondeterministic"
        )


if __name__ == "__main__":
    main()
