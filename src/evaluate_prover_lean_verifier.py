"""Check saved prover outputs with Lean and write a summary JSON.

The input is the raw outputs JSON of evaluate_prover_model_run.py: one entry per problem
with the final candidate (``lean_code``) of every sampled response. A problem is solved if
at least one of its candidates is accepted. Each candidate goes through these steps:

1. Predicted feedback blocks are removed, so they play no role in the verdict: complete
   ``/- <feedback> ... </feedback> -/`` comments (also the ``--`` line-comment form and bare
   ``<feedback> ... </feedback>`` spans), older ``/- <unsolved goals> ... -/`` blocks, and an
   unclosed block together with the rest of the candidate after it.
2. Prechecks reject the candidate before compilation (status ``precheck_failed``):
   ``too_long_to_verify`` if it is longer than 262,144 characters after step 1
   (``--max-verify-chars``, 0 disables the limit); ``contains_sorry``, ``contains_admit``,
   ``contains_axiom``, ``contains_constant``, ``contains_opaque`` or ``contains_unsafe``
   if the construct occurs outside comments and string literals; ``missing_declaration``
   if there is no theorem, lemma or example; and ``wrong_import_header`` if the candidate
   has a leading import block that differs from the benchmark's, or an import command
   outside that block. A candidate without imports gets the benchmark header;
   ``--candidate-header-mode allow`` accepts other leading imports.
3. The candidate is compiled under the benchmark header with lean-interact: Lean
   ``--lean_version`` (default v4.15.0; e.g. v4.9.0) with Mathlib at the tag of the same
   name, a limit of 180 s per command (``--timeout-per-cmd``) and of 800,000 heartbeats
   (``--max-heartbeats``). Larger or zero ``maxHeartbeats`` settings in the source are
   clamped to the limit, and the option is inserted after the imports when absent.
4. The candidate is accepted if one of its declarations has the same elaborated signature,
   as Lean prints it, as the benchmark statement elaborated under the same header (with
   twice the time limit), and Lean reports no error and no ``sorry``. A timeout, crash or
   other infrastructure failure leaves the candidate unverified, which counts as unsolved.
   If the benchmark statement itself cannot be elaborated, or contains no theorem, lemma
   or example (for example a statement written as a ``def``), no candidate of that
   problem is run and the problem counts as unsolved.

Output: ``<output-dir>/<model>_<raw outputs file stem>_lean_results.json`` with ``accuracy``
(solved problems over all problems), Lean pass counts, generated-token statistics
(``average_tokens_per_answer`` is the mean over all responses) and per-problem diagnostics
in ``per_problem_results``.
"""

import os
import json
import argparse
import re
import sys
import traceback
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from time import perf_counter
from tqdm import tqdm

from lean_interact import LeanREPLConfig, LeanServerPool, Command, TempRequireProject
from lean_interact.interface import LeanError

try:
    from utils.feedback_utils import remove_feedback_and_state_blocks
    from utils.lean_cache_utils import (
        canonical_leading_imports,
        contains_lean_import_command,
        cpu_affinity_count,
        ensure_max_heartbeats,
        forbidden_proof_construct,
        has_nonleading_lean_import,
        has_lean_declaration,
        lean_failure_kind,
        mask_lean_comments,
        split_lean_context_and_declaration,
        split_leading_import_block,
    )
    from utils.prompt_utils import LEAN4_DEFAULT_HEADER
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parent))
    from utils.feedback_utils import remove_feedback_and_state_blocks
    from utils.lean_cache_utils import (
        canonical_leading_imports,
        contains_lean_import_command,
        cpu_affinity_count,
        ensure_max_heartbeats,
        forbidden_proof_construct,
        has_nonleading_lean_import,
        has_lean_declaration,
        lean_failure_kind,
        mask_lean_comments,
        split_lean_context_and_declaration,
        split_leading_import_block,
    )
    from utils.prompt_utils import LEAN4_DEFAULT_HEADER

os.environ["TOKENIZERS_PARALLELISM"] = "false"

MAX_PROCESSES = 128
DEFAULT_TIMEOUT_PER_CMD = 180
DEFAULT_MAX_HEARTBEATS = 800_000
DEFAULT_MAX_VERIFY_CHARS = 262_144
GENERATED_TOKEN_COUNT_KEYS = (
    "generated_token_count",
    "num_generated_tokens",
    "num_tokens",
    "token_count",
    "completion_tokens",
    "output_tokens",
)
GENERATED_TOKEN_ID_KEYS = (
    "generated_token_ids",
    "token_ids",
    "completion_token_ids",
    "output_token_ids",
)


def merge_headers(primary: str, secondary: str) -> str:
    """Merge only leading imports while preserving both source bodies verbatim."""

    def split_source(source: str) -> tuple[tuple[str, ...], str]:
        split = split_leading_import_block(mask_lean_comments(source))
        if split is None:
            return (), source.strip("\r\n")
        # ``body`` blanks import-command lines to preserve diagnostics. They
        # are relocated above both bodies here, so discard only those leading
        # blank lines; indentation and duplicate body lines stay untouched.
        import_indices = set(split.import_line_indices)
        body_lines = [
            line
            for index, line in enumerate(source.splitlines(keepends=True))
            if index not in import_indices
        ]
        body = "".join(body_lines).lstrip("\r\n").rstrip("\r\n")
        return split.commands, body

    primary_imports, primary_body = split_source(primary)
    secondary_imports, secondary_body = split_source(secondary)
    imports = list(primary_imports)
    imports.extend(command for command in secondary_imports if command not in imports)
    return "\n".join(
        part for part in ("\n".join(imports), primary_body, secondary_body) if part
    )


def resolve_problem_header(problem: dict) -> str:
    """Return the benchmark-owned header, including older raw-output schemas."""
    header = problem.get("header")
    if isinstance(header, str) and header.strip():
        return header.strip()

    raw_example = problem.get("raw_example")
    if isinstance(raw_example, dict):
        header = raw_example.get("header")
        if isinstance(header, str) and header.strip():
            return header.strip()

    return LEAN4_DEFAULT_HEADER.strip()


def contains_import_command(source: str) -> bool:
    return contains_lean_import_command(source)


def evict_one_shot_environment(pool: LeanServerPool, response) -> None:
    """Remove an unused response environment from the pool replay cache.

    LeanServerPool stores every successful response environment so it can be
    replayed on another worker. Benchmark verification only reads diagnostics
    and declarations from these responses; it never sends a follow-up command
    against their environments. Keeping them would grow the replay cache by one
    full command per evaluated candidate.
    """
    env = getattr(response, "env", None)
    if not isinstance(env, int) or isinstance(env, bool) or env >= 0:
        return

    try:
        pool.session_cache.remove(env)
    except KeyError:
        # A response may already have been removed during worker recovery.
        pass
    except Exception as exc:
        print(f"Warning: failed to evict one-shot Lean environment {env}: {exc}")


def coerce_nonnegative_int(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    if isinstance(value, float) and value >= 0 and value.is_integer():
        return int(value)
    return None


def generated_token_count(output: dict) -> int | None:
    for key in GENERATED_TOKEN_COUNT_KEYS:
        count = coerce_nonnegative_int(output.get(key))
        if count is not None:
            return count

    for usage_key in ("usage", "token_usage"):
        usage = output.get(usage_key)
        if not isinstance(usage, dict):
            continue
        for key in GENERATED_TOKEN_COUNT_KEYS:
            count = coerce_nonnegative_int(usage.get(key))
            if count is not None:
                return count

    for key in GENERATED_TOKEN_ID_KEYS:
        token_ids = output.get(key)
        if isinstance(token_ids, (list, tuple)):
            return len(token_ids)

    return None


def collect_candidate_answers(problem: dict) -> tuple[list[dict], str | None]:
    outputs = problem.get("outputs", [])
    if not isinstance(outputs, list):
        return [], "problem.outputs is not a list"

    candidates = []
    for out in outputs:
        if not isinstance(out, dict):
            continue

        lean_code = out.get("lean_code", None)
        if not isinstance(lean_code, str) or not lean_code.strip():
            continue

        candidates.append(
            {
                "sample_id": out.get("sample_id", None),
                "lean_code": lean_code,
                "generated_token_count": generated_token_count(out),
            }
        )

    return candidates, None


def collect_generated_answers(problem: dict) -> tuple[list[dict], str | None]:
    outputs = problem.get("outputs", [])
    if not isinstance(outputs, list):
        return [], "problem.outputs is not a list"

    return [
        {"generated_token_count": generated_token_count(out)}
        for out in outputs
        if isinstance(out, dict)
    ], None


def answer_token_stats(candidates: list[dict], prefix: str = "") -> dict:
    counts = [
        candidate["generated_token_count"]
        for candidate in candidates
        if candidate["generated_token_count"] is not None
    ]
    num_answers = len(candidates)
    total_tokens = sum(counts)
    return {
        f"{prefix}num_answers": num_answers,
        f"{prefix}answers_with_token_count": len(counts),
        f"{prefix}answers_missing_token_count": num_answers - len(counts),
        f"{prefix}total_answer_tokens": total_tokens,
        f"{prefix}average_tokens_per_answer": (
            total_tokens / len(counts) if counts else None
        ),
    }


def build_problem_statement_sources(problem: dict) -> list[tuple[str, str]]:
    sources: list[tuple[str, str]] = []

    def add_source(label: str, statement: str | None) -> None:
        if not isinstance(statement, str):
            return
        statement = statement.strip()
        if not statement:
            return
        if any(existing == statement for _, existing in sources):
            return
        sources.append((label, statement))

    add_source("formal_statement", problem.get("formal_statement"))

    raw_example = problem.get("raw_example")
    theorem_statement = problem.get("theorem_statement")
    if isinstance(raw_example, dict):
        header = raw_example.get("header")
        if (
            isinstance(header, str)
            and header.strip()
            and isinstance(theorem_statement, str)
        ):
            theorem = theorem_statement.strip()
            if theorem:
                reconstructed = f"{header.strip()}\n\n{theorem}"
                add_source("raw_example.header+theorem_statement", reconstructed)
        add_source("raw_example.formal_statement", raw_example.get("formal_statement"))

    add_source("theorem_statement", theorem_statement)
    return sources


def write_json_atomic(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, path)


def output_model_name(model_id: str) -> str:
    """File-name part for a model: ``org_name`` for a Hub ID, the directory name of a local
    checkpoint, so that no local path ends up in result file names."""
    path = Path(model_id).expanduser()
    if path.is_absolute() or model_id.startswith((".", "~")) or path.exists():
        model_id = path.resolve().name
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id).strip("_") or "model"


def resolve_num_workers(num_candidates: int, requested_num_workers: int | None) -> int:
    if requested_num_workers is not None:
        if requested_num_workers <= 0:
            raise ValueError(
                f"--num-workers must be positive, got {requested_num_workers}."
            )
        return max(1, min(requested_num_workers, num_candidates))

    return max(1, min(MAX_PROCESSES, cpu_affinity_count(), num_candidates))


def resolve_batch_size(num_workers: int, requested_batch_size: int | None) -> int:
    if requested_batch_size is not None:
        if requested_batch_size <= 0:
            raise ValueError(
                f"--batch-size must be positive, got {requested_batch_size}."
            )
        return requested_batch_size

    return max(1, num_workers * 4)


def prepare_statement_context(
    problem_name: str,
    statement_label: str,
    theorem_statement: str,
    pool: LeanServerPool,
    timeout_per_cmd: int,
    header: str,
    max_heartbeats: int = DEFAULT_MAX_HEARTBEATS,
) -> tuple[int | None, str, bool] | tuple[None, None, None]:
    if not isinstance(theorem_statement, str) or not theorem_statement.strip():
        print(f"Warning: {problem_name}: missing {statement_label}.")
        return None, None, None

    context_code, theorem_code, found_declaration = split_lean_context_and_declaration(
        theorem_statement
    )
    if not found_declaration or not theorem_code:
        print(
            f"Warning: {problem_name}: could not locate theorem/lemma/example in {statement_label}."
        )
        return None, None, None

    # Elaborate the expected statement under the exact same authoritative
    # imports/open scopes used for candidates. This retains any statement-owned
    # context while avoiding one-sided parse/elaboration behavior.
    merged_context = merge_headers(header, context_code)
    full_theorem_code = ensure_max_heartbeats(
        f"{merged_context}\n{theorem_code}", max_heartbeats
    )
    try:
        theorem_resp = pool.run(
            Command(
                cmd=full_theorem_code,
                declarations=True,
            ),
            timeout=timeout_per_cmd * 2,
        )
    except Exception as e:
        print(
            f"Warning: {problem_name}: failed to elaborate theorem statement from {statement_label}: {e}"
        )
        return None, None, None

    try:
        if isinstance(theorem_resp, LeanError):
            print(
                f"Warning: {problem_name}: Lean rejected theorem statement from {statement_label}: {theorem_resp.message}"
            )
            return None, None, None

        declarations = getattr(theorem_resp, "declarations", []) or []
        if not declarations:
            print(
                f"Warning: {problem_name}: theorem statement from {statement_label} produced no declarations."
            )
            return None, None, None

        theorem_decl = getattr(declarations[-1].signature, "pp", None)
        if not theorem_decl:
            print(
                f"Warning: {problem_name}: could not recover theorem declaration signature from {statement_label}."
            )
            return None, None, None

        return None, theorem_decl, bool(context_code)
    finally:
        evict_one_shot_environment(pool, theorem_resp)


def prepare_problem_context(
    problem: dict,
    pool: LeanServerPool,
    timeout_per_cmd: int,
    max_heartbeats: int = DEFAULT_MAX_HEARTBEATS,
) -> tuple[int | None, str, bool] | tuple[None, None, None]:
    problem_name = problem.get("name", "unknown_problem")
    header = resolve_problem_header(problem)
    statement_sources = build_problem_statement_sources(problem)
    if not statement_sources:
        print(f"Warning: {problem_name}: no usable theorem statement fields found.")
        return None, None, None

    for statement_label, theorem_statement in statement_sources:
        context_env, theorem_decl, has_shared_context = prepare_statement_context(
            problem_name=problem_name,
            statement_label=statement_label,
            theorem_statement=theorem_statement,
            pool=pool,
            timeout_per_cmd=timeout_per_cmd,
            header=header,
            max_heartbeats=max_heartbeats,
        )
        if theorem_decl is not None:
            return context_env, theorem_decl, has_shared_context

    return None, None, None


def run_commands_with_fallback(
    commands: list[Command],
    pool: LeanServerPool,
    timeout_per_cmd: int,
    batch_size: int,
    problem_name: str,
) -> list:
    results = []
    for chunk_idx, start in enumerate(range(0, len(commands), batch_size), start=1):
        chunk = commands[start : start + batch_size]
        try:
            chunk_results = pool.run_batch(
                chunk,
                timeout_per_cmd=timeout_per_cmd,
                show_progress=False,
            )
        except Exception as e:
            print(
                f"Warning: {problem_name}: batch {chunk_idx} failed ({len(chunk)} commands): {e}. "
                "Falling back to sequential verification for this batch."
            )
            chunk_results = []
            for command in chunk:
                try:
                    chunk_results.append(pool.run(command, timeout=timeout_per_cmd))
                except Exception as command_err:
                    chunk_results.append(command_err)
        results.extend(chunk_results)
    return results


def verify_problem_candidates(
    problem: dict,
    pool: LeanServerPool,
    max_attempts: int,
    batch_size: int,
    timeout_per_cmd: int = DEFAULT_TIMEOUT_PER_CMD,
    candidate_header_mode: str = "authoritative",
    max_heartbeats: int = DEFAULT_MAX_HEARTBEATS,
    max_verify_chars: int = DEFAULT_MAX_VERIFY_CHARS,
):
    """
    Given a 'problem' entry from the raw outputs JSON, run Lean on all candidates
    and return proof/pass counts plus generated-answer token statistics.
    """

    if candidate_header_mode not in {"authoritative", "allow"}:
        raise ValueError("candidate_header_mode must be 'authoritative' or 'allow'")
    if max_heartbeats <= 0:
        raise ValueError("max_heartbeats must be positive")
    if max_verify_chars < 0:
        raise ValueError("max_verify_chars must be nonnegative")

    problem_name = problem.get("name", "unknown_problem")
    candidates, output_error = collect_candidate_answers(problem)
    generated_answers, _ = collect_generated_answers(problem)
    base_token_stats = {
        **answer_token_stats(generated_answers),
        **answer_token_stats([], prefix="verified_"),
    }
    if output_error is not None:
        return {
            **base_token_stats,
            "best_proof": None,
            "success": False,
            "attempts_used": None,
            "num_verified": 0,
            "num_compiled": 0,
            "num_passed": 0,
            "num_wrong_declared": 0,
            "num_precheck_rejected": 0,
            "precheck_reasons": {},
            "num_timeouts": 0,
            "context_wall_seconds": 0.0,
            "verification_wall_seconds": 0.0,
            "candidate_results": [],
            "error": output_error,
        }

    commands: list[Command] = []
    command_candidates: list[tuple[int, dict, int]] = []
    candidate_results: list[dict] = []
    precheck_reasons: Counter[str] = Counter()
    header = resolve_problem_header(problem)
    authoritative_imports = canonical_leading_imports(header)

    for candidate_idx, candidate in enumerate(candidates):
        sample_id = candidate["sample_id"]
        raw_lean_code = candidate["lean_code"].strip()
        lean_code = remove_feedback_and_state_blocks(raw_lean_code).strip()
        diagnostic = {
            "candidate_index": candidate_idx,
            "sample_id": sample_id,
            "valid": None,
            "status": "pending",
            "error_kind": None,
            "timed_out": False,
            "source_chars": len(lean_code),
            "raw_source_chars": len(raw_lean_code),
        }
        diagnostic_idx = len(candidate_results)
        candidate_results.append(diagnostic)

        precheck_reason = None
        if max_verify_chars > 0 and len(lean_code) > max_verify_chars:
            precheck_reason = "too_long_to_verify"
        if precheck_reason is None:
            precheck_reason = forbidden_proof_construct(lean_code)
        if precheck_reason is None and not has_lean_declaration(lean_code):
            precheck_reason = "missing_declaration"

        candidate_context, theorem_code, found_declaration = (
            split_lean_context_and_declaration(lean_code)
        )
        candidate_imports = canonical_leading_imports(candidate_context)
        has_unrecognized_import = has_nonleading_lean_import(candidate_context)
        if precheck_reason is None and (
            has_unrecognized_import
            or (
                candidate_header_mode == "authoritative"
                and candidate_imports is not None
                and candidate_imports != authoritative_imports
            )
        ):
            precheck_reason = "wrong_import_header"

        if precheck_reason is not None:
            diagnostic.update(
                {
                    "valid": False,
                    "status": "precheck_failed",
                    "error_kind": precheck_reason,
                }
            )
            precheck_reasons[precheck_reason] += 1
            continue

        # ``has_lean_declaration`` and the project splitter intentionally use
        # the same theorem/lemma/example grammar. Keep a defensive check here
        # in case that shared parser changes.
        if not found_declaration or not theorem_code:
            diagnostic.update(
                {
                    "valid": False,
                    "status": "precheck_failed",
                    "error_kind": "missing_declaration",
                }
            )
            precheck_reasons["missing_declaration"] += 1
            continue

        effective_header = header if header else LEAN4_DEFAULT_HEADER
        merged = merge_headers(effective_header, candidate_context)
        command_source = ensure_max_heartbeats(
            f"{merged}\n{theorem_code}", max_heartbeats
        )
        commands.append(
            Command(
                cmd=command_source,
                declarations=True,
            )
        )
        command_candidates.append((candidate_idx, candidate, diagnostic_idx))

    precheck_wrong_declared = precheck_reasons.get("missing_declaration", 0)
    precheck_scored = sum(precheck_reasons.values()) - precheck_wrong_declared

    if not commands:
        return {
            **base_token_stats,
            "best_proof": None,
            "success": False,
            "attempts_used": None,
            "num_verified": precheck_scored,
            "num_compiled": 0,
            "num_passed": 0,
            "num_wrong_declared": precheck_wrong_declared,
            "num_precheck_rejected": sum(precheck_reasons.values()),
            "precheck_reasons": dict(precheck_reasons),
            "num_timeouts": 0,
            "context_wall_seconds": 0.0,
            "verification_wall_seconds": 0.0,
            "candidate_results": candidate_results,
            "error": None,
        }

    context_started = perf_counter()
    _context_env, theorem_decl, _has_shared_context = prepare_problem_context(
        problem=problem,
        pool=pool,
        timeout_per_cmd=timeout_per_cmd,
        max_heartbeats=max_heartbeats,
    )
    context_wall_seconds = perf_counter() - context_started
    if theorem_decl is None:
        for diagnostic in candidate_results:
            if diagnostic["status"] == "pending":
                diagnostic.update(
                    {
                        "status": "not_run",
                        "error_kind": "problem_context_infra_or_input_failed",
                    }
                )
        return {
            **base_token_stats,
            "best_proof": None,
            "success": False,
            "attempts_used": None,
            "num_verified": precheck_scored,
            "num_compiled": 0,
            "num_passed": 0,
            "num_wrong_declared": precheck_wrong_declared,
            "num_precheck_rejected": sum(precheck_reasons.values()),
            "precheck_reasons": dict(precheck_reasons),
            "num_timeouts": 0,
            "context_wall_seconds": context_wall_seconds,
            "verification_wall_seconds": 0.0,
            "candidate_results": candidate_results,
            "error": "failed to prepare shared Lean context/theorem statement",
        }

    verification_started = perf_counter()
    results = run_commands_with_fallback(
        commands=commands,
        pool=pool,
        timeout_per_cmd=timeout_per_cmd,
        batch_size=batch_size,
        problem_name=problem_name,
    )
    verification_wall_seconds = perf_counter() - verification_started

    num_compiled = 0
    num_passed = 0
    num_wrong_declared = precheck_wrong_declared
    num_timeouts = 0
    best_proof = None
    best_attempt_idx = None
    passed_candidates = []

    for (candidate_idx, candidate, diagnostic_idx), result in zip(
        command_candidates, results
    ):
        diagnostic = candidate_results[diagnostic_idx]
        try:
            sample_id = candidate["sample_id"]
            lean_code = candidate["lean_code"]
            if isinstance(result, (Exception, LeanError)):
                kind = lean_failure_kind(result)
                diagnostic.update(
                    {
                        "valid": None,
                        "status": "exception",
                        "error_kind": kind,
                        "timed_out": kind == "timeout",
                    }
                )
                if kind == "timeout":
                    num_timeouts += 1
                continue

            declarations = getattr(result, "declarations", [])
            if not any(
                getattr(getattr(decl, "signature", None), "pp", None) == theorem_decl
                for decl in declarations
            ):
                num_wrong_declared += 1
                diagnostic.update(
                    {
                        "valid": False,
                        "status": "wrong_declaration",
                        "error_kind": "wrong_declaration",
                    }
                )
                continue

            success = result.lean_code_is_valid(allow_sorry=False)
            num_compiled += 1
            diagnostic.update(
                {
                    "valid": bool(success),
                    "status": "passed" if success else "failed",
                    "error_kind": None if success else "lean_error",
                }
            )

            if success:
                num_passed += 1
                passed_candidates.append(candidate)
                if best_proof is None:
                    best_proof = lean_code
                    best_attempt_idx = (
                        sample_id if isinstance(sample_id, int) else candidate_idx
                    )
        except Exception as e:
            kind = lean_failure_kind(e)
            diagnostic.update(
                {
                    "valid": None,
                    "status": "exception",
                    "error_kind": kind,
                    "timed_out": kind == "timeout",
                }
            )
            if kind == "timeout":
                num_timeouts += 1
            print(f"Warning: error processing Lean result: {e}")
            print(traceback.format_exc())
            continue
        finally:
            evict_one_shot_environment(pool, result)

    return {
        **base_token_stats,
        **answer_token_stats(passed_candidates, prefix="verified_"),
        "best_proof": best_proof,
        "success": best_proof is not None and best_attempt_idx is not None,
        "attempts_used": (
            best_attempt_idx + 1 if best_attempt_idx is not None else None
        ),
        "num_verified": num_compiled + precheck_scored,
        "num_compiled": num_compiled,
        "num_passed": num_passed,
        "num_wrong_declared": num_wrong_declared,
        "num_precheck_rejected": sum(precheck_reasons.values()),
        "precheck_reasons": dict(precheck_reasons),
        "num_timeouts": num_timeouts,
        "context_wall_seconds": context_wall_seconds,
        "verification_wall_seconds": verification_wall_seconds,
        "candidate_results": candidate_results,
        "error": None,
    }


def iter_problem_verifications(
    problems: list,
    pool: LeanServerPool,
    num_workers: int,
    batch_size: int,
    done_names: set[str],
    **verification_kwargs,
):
    """Keep a bounded buffer of questions using the same Lean worker pool.

    Charge each question for its candidate count, capped at one batch: large
    questions already chunk their candidates inside verify_problem_candidates.
    Small questions can share the buffer, including statement preparation.
    Yield completed questions immediately so a slow question does not delay
    refilling the buffer or checkpointing the others.
    """
    jobs = iter(
        (idx, problem)
        for idx, problem in enumerate(problems)
        if not isinstance(problem, dict)
        or problem.get("name", f"problem_{idx}") not in done_names
    )
    next_job = next(jobs, None)
    pending = {}
    buffered_candidates = 0
    completed = []

    def verify_one(idx, problem):
        if not isinstance(problem, dict):
            raise TypeError(f"Problem at index {idx} is not a dict: {type(problem)}")
        return verify_problem_candidates(
            problem, pool, batch_size=batch_size, **verification_kwargs
        )

    executor = ThreadPoolExecutor(max_workers=min(num_workers, batch_size))
    try:
        while next_job is not None or pending or completed:
            while next_job is not None:
                idx, problem = next_job
                candidates = (
                    collect_candidate_answers(problem)[0]
                    if isinstance(problem, dict)
                    else []
                )
                cost = min(batch_size, max(1, len(candidates)))
                if buffered_candidates + cost > batch_size:
                    break
                future = executor.submit(verify_one, idx, problem)
                pending[future] = (idx, problem, cost)
                buffered_candidates += cost
                next_job = next(jobs, None)

            # Refill before yielding: JSON/proof writes stay on the caller's
            # thread while verification continues on the shared pool.
            yield from completed
            completed = []
            if not pending:
                break

            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                idx, problem, cost = pending.pop(future)
                buffered_candidates -= cost
                try:
                    result = future.result()
                except Exception as exc:
                    result = exc
                completed.append((idx, problem, result))
    finally:
        # Never close the Lean pool while question tasks are still using it.
        executor.shutdown(wait=True, cancel_futures=True)


def benchmark_from_raw_outputs(
    raw_outputs_path: str,
    lean_version: str,
    save_proofs: bool = False,
    resume: bool = False,
    num_workers: int | None = None,
    batch_size: int | None = None,
    timeout_per_cmd: int = DEFAULT_TIMEOUT_PER_CMD,
    memory_hard_limit_mb: int | None = None,
    max_total_memory: float = 0.8,
    max_process_memory: float | None = 0.8,
    max_restart_attempts: int = 5,
    enable_incremental_optimization: bool = True,
    enable_parallel_elaboration: bool = False,
    candidate_header_mode: str = "authoritative",
    max_heartbeats: int = DEFAULT_MAX_HEARTBEATS,
    max_verify_chars: int = DEFAULT_MAX_VERIFY_CHARS,
    output_dir: str = "results",
):
    """
    Load raw LLM outputs, run Lean verification, compute metrics,
    and save final benchmark results to a JSON file.
    """

    if timeout_per_cmd <= 0:
        raise ValueError("timeout_per_cmd must be positive")
    if max_heartbeats <= 0:
        raise ValueError("max_heartbeats must be positive")
    if max_verify_chars < 0:
        raise ValueError("max_verify_chars must be nonnegative")
    if candidate_header_mode not in {"authoritative", "allow"}:
        raise ValueError("candidate_header_mode must be 'authoritative' or 'allow'")

    try:
        with open(raw_outputs_path, "r") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Failed to load raw outputs from {raw_outputs_path}: {e}")
        print(traceback.format_exc())
        return {
            "error": "failed_to_load_raw_outputs",
            "raw_outputs_path": raw_outputs_path,
            "exception": str(e),
        }

    model_id = data.get("model_id", "unknown_model")
    max_attempts = data.get("max_attempts", 1)
    problems = data.get("problems", [])
    if not isinstance(problems, list):
        print("Warning: data['problems'] is not a list. Continuing with empty list.")
        problems = []

    if not isinstance(max_attempts, int) or max_attempts <= 0:
        print(f"Warning: invalid max_attempts={max_attempts!r}. Falling back to 1.")
        max_attempts = 1

    num_problems = data.get("num_problems", len(problems))

    safe_model_id = output_model_name(model_id)
    bench_name = Path(raw_outputs_path).stem

    output_file = str(Path(output_dir) / f"{safe_model_id}_{bench_name}_lean_results.json")
    partial_file = output_file + ".partial"

    num_candidates = sum(
        len(collect_candidate_answers(problem)[0])
        for problem in problems
        if isinstance(problem, dict)
    )
    resolved_num_workers = resolve_num_workers(num_candidates, num_workers)
    resolved_batch_size = resolve_batch_size(resolved_num_workers, batch_size)

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Setup Lean server pool
    cache_strategy = (
        "incremental_full" if enable_incremental_optimization else "fresh_full"
    )
    print(
        f"Initializing Lean server pool (version {lean_version}, workers={resolved_num_workers}, "
        f"batch_size={resolved_batch_size}, timeout={timeout_per_cmd}s, "
        f"cache_strategy={cache_strategy}, max_heartbeats={max_heartbeats}, "
        f"candidate_header_mode={candidate_header_mode})..."
    )
    if num_workers is None and resolved_num_workers > 1:
        print(
            f"Worker count defaulted to min(cpu_affinity_count, total_candidates, {MAX_PROCESSES}). "
            "If you run several verifier jobs in parallel, lower --num-workers per job."
        )
    if enable_parallel_elaboration and resolved_num_workers > 1:
        print(
            "Lean parallel elaboration is enabled. If throughput is unstable across multiple jobs, "
            "try --disable-parallel-elaboration."
        )

    pool = None
    try:
        project = TempRequireProject(lean_version=lean_version, require="mathlib")
        config = LeanREPLConfig(
            project=project,
            memory_hard_limit_mb=memory_hard_limit_mb,
            enable_incremental_optimization=enable_incremental_optimization,
            enable_parallel_elaboration=enable_parallel_elaboration,
        )
        pool = LeanServerPool(
            config,
            num_workers=resolved_num_workers,
            max_total_memory=max_total_memory,
            max_process_memory=max_process_memory,
            max_restart_attempts=max_restart_attempts,
        )
    except Exception as e:
        print(f"Failed to initialize Lean server pool: {e}")
        print(traceback.format_exc())
        return {
            "error": "failed_to_initialize_lean_pool",
            "raw_outputs_path": raw_outputs_path,
            "lean_version": lean_version,
            "exception": str(e),
        }

    verification_jobs = None
    try:
        solved_count = 0
        total_attempts = 0
        total_verified = 0
        total_compiled = 0
        total_passed = 0
        total_wrong_declared = 0
        total_precheck_rejected = 0
        total_timeouts = 0
        total_context_wall_seconds = 0.0
        total_verification_wall_seconds = 0.0
        total_answers = 0
        answers_with_token_count = 0
        answers_missing_token_count = 0
        total_answer_tokens = 0
        verified_answers_with_token_count = 0
        verified_answers_missing_token_count = 0
        verified_answer_tokens = 0
        per_problem_results = []
        done_names: set[str] = set()
        problems_by_name = {
            problem.get("name", f"problem_{idx}"): problem
            for idx, problem in enumerate(problems)
            if isinstance(problem, dict)
        }

        if resume and os.path.exists(partial_file):
            try:
                with open(partial_file, "r") as f:
                    existing = json.load(f)
                per_problem_results = existing.get("per_problem_results", [])
                errored = []
                for r in per_problem_results:
                    if r.get("error") is not None:
                        # Will be retried — don't count its stats or mark as done
                        errored.append(r["name"])
                        continue
                    done_names.add(r["name"])
                    if r.get("success"):
                        solved_count += 1
                        if isinstance(r.get("attempts_used"), int):
                            total_attempts += r["attempts_used"]
                    total_verified += r.get("num_verified", 0)
                    total_compiled += r.get("num_compiled", r.get("num_verified", 0))
                    total_passed += r.get("num_passed", 0)
                    total_wrong_declared += r.get("num_wrong_declared", 0)
                    total_precheck_rejected += r.get("num_precheck_rejected", 0)
                    total_timeouts += r.get("num_timeouts", 0)
                    total_context_wall_seconds += r.get("context_wall_seconds", 0.0)
                    total_verification_wall_seconds += r.get(
                        "verification_wall_seconds", 0.0
                    )
                    if "answers_with_token_count" in r:
                        total_answers += r.get("num_answers", 0)
                        answers_with_token_count += r.get("answers_with_token_count", 0)
                        answers_missing_token_count += r.get(
                            "answers_missing_token_count", 0
                        )
                        total_answer_tokens += r.get("total_answer_tokens", 0)
                    else:
                        problem_for_tokens = problems_by_name.get(r["name"])
                        if problem_for_tokens is not None:
                            generated_answers, output_error = collect_generated_answers(
                                problem_for_tokens
                            )
                            if output_error is None:
                                stats = answer_token_stats(generated_answers)
                                total_answers += stats["num_answers"]
                                answers_with_token_count += stats[
                                    "answers_with_token_count"
                                ]
                                answers_missing_token_count += stats[
                                    "answers_missing_token_count"
                                ]
                                total_answer_tokens += stats["total_answer_tokens"]

                    if "verified_answers_with_token_count" in r:
                        verified_answers_with_token_count += r.get(
                            "verified_answers_with_token_count", 0
                        )
                        verified_answers_missing_token_count += r.get(
                            "verified_answers_missing_token_count", 0
                        )
                        verified_answer_tokens += r.get(
                            "verified_total_answer_tokens", 0
                        )
                    else:
                        verified_answers_missing_token_count += r.get("num_passed", 0)
                # Drop errored entries so they get re-appended after retry
                per_problem_results = [
                    r for r in per_problem_results if r.get("error") is None
                ]
                print(
                    f"Resuming from {partial_file}: {len(per_problem_results)} problems already done"
                    + (
                        f", {len(errored)} errored will be retried: {errored}"
                        if errored
                        else ""
                    )
                    + "."
                )
            except (json.JSONDecodeError, KeyError) as e:
                print(
                    f"Warning: could not resume from {partial_file}: {e}. Starting fresh."
                )
                per_problem_results = []
                done_names = set()
                total_answers = 0
                answers_with_token_count = 0
                answers_missing_token_count = 0
                total_answer_tokens = 0
                verified_answers_with_token_count = 0
                verified_answers_missing_token_count = 0
                verified_answer_tokens = 0

        print(f"\nModel: {model_id}")
        print(f"Benchmark: {bench_name}")
        print(f"Benchmarking Lean verification on {num_problems} problems...")
        print(f"Max attempts per problem (generation): {max_attempts}\n")

        verification_jobs = iter_problem_verifications(
            problems,
            pool,
            num_workers=resolved_num_workers,
            batch_size=resolved_batch_size,
            done_names=done_names,
            max_attempts=max_attempts,
            timeout_per_cmd=timeout_per_cmd,
            candidate_header_mode=candidate_header_mode,
            max_heartbeats=max_heartbeats,
            max_verify_chars=max_verify_chars,
        )
        pbar = tqdm(
            verification_jobs,
            total=len(problems),
            initial=len(per_problem_results),
            desc="Problems",
            unit="prob",
        )

        for idx, problem, verification in pbar:
            try:
                if isinstance(verification, Exception):
                    raise verification

                problem_name = problem.get("name", f"problem_{idx}")

                print(f"[{idx + 1}/{len(problems)}] {problem_name}")
                num_answers = verification.get("num_answers", 0)
                problem_answers_with_token_count = verification.get(
                    "answers_with_token_count", 0
                )
                problem_answers_missing_token_count = verification.get(
                    "answers_missing_token_count", 0
                )
                problem_total_answer_tokens = verification.get("total_answer_tokens", 0)
                problem_average_tokens_per_answer = verification.get(
                    "average_tokens_per_answer"
                )

                total_answers += num_answers
                answers_with_token_count += problem_answers_with_token_count
                answers_missing_token_count += problem_answers_missing_token_count
                total_answer_tokens += problem_total_answer_tokens

                if verification["error"] is not None:
                    print(f"  ERROR: {verification['error']}")
                    problem_precheck_rejected = verification.get(
                        "num_precheck_rejected", 0
                    )
                    problem_timeouts = verification.get("num_timeouts", 0)
                    problem_context_wall_seconds = verification.get(
                        "context_wall_seconds", 0.0
                    )
                    problem_verification_wall_seconds = verification.get(
                        "verification_wall_seconds", 0.0
                    )
                    per_problem_results.append(
                        {
                            "index": idx,
                            "name": problem_name,
                            "success": False,
                            "attempts_used": None,
                            "num_verified": 0,
                            "num_compiled": 0,
                            "num_passed": 0,
                            "num_wrong_declared": 0,
                            "num_precheck_rejected": problem_precheck_rejected,
                            "precheck_reasons": verification.get(
                                "precheck_reasons", {}
                            ),
                            "num_timeouts": problem_timeouts,
                            "context_wall_seconds": (problem_context_wall_seconds),
                            "verification_wall_seconds": (
                                problem_verification_wall_seconds
                            ),
                            "candidate_results": verification.get(
                                "candidate_results", []
                            ),
                            "pass_rate": 0.0,
                            "num_answers": num_answers,
                            "answers_with_token_count": (
                                problem_answers_with_token_count
                            ),
                            "answers_missing_token_count": (
                                problem_answers_missing_token_count
                            ),
                            "total_answer_tokens": problem_total_answer_tokens,
                            "average_tokens_per_answer": (
                                problem_average_tokens_per_answer
                            ),
                            "verified_num_answers": 0,
                            "verified_answers_with_token_count": 0,
                            "verified_answers_missing_token_count": 0,
                            "verified_total_answer_tokens": 0,
                            "verified_average_tokens_per_answer": None,
                            "error": verification["error"],
                        }
                    )
                    per_problem_results.sort(key=lambda result: result["index"])
                    write_json_atomic(
                        partial_file, {"per_problem_results": per_problem_results}
                    )
                    continue

                proof = verification["best_proof"]
                success = verification["success"]
                attempts_used = verification["attempts_used"]
                num_verified = verification["num_verified"]
                num_compiled = verification.get("num_compiled", num_verified)
                num_passed = verification["num_passed"]
                num_wrong_declared = verification["num_wrong_declared"]
                num_precheck_rejected = verification.get("num_precheck_rejected", 0)
                num_timeouts = verification.get("num_timeouts", 0)
                context_wall_seconds = verification.get("context_wall_seconds", 0.0)
                verification_wall_seconds = verification.get(
                    "verification_wall_seconds", 0.0
                )
                problem_verified_answers_with_token_count = verification.get(
                    "verified_answers_with_token_count", 0
                )
                problem_verified_answers_missing_token_count = verification.get(
                    "verified_answers_missing_token_count", 0
                )
                problem_verified_answer_tokens = verification.get(
                    "verified_total_answer_tokens", 0
                )
                problem_verified_average_tokens_per_answer = verification.get(
                    "verified_average_tokens_per_answer"
                )

                total_verified += num_verified
                total_compiled += num_compiled
                total_passed += num_passed
                total_wrong_declared += num_wrong_declared
                total_precheck_rejected += num_precheck_rejected
                total_timeouts += num_timeouts
                total_context_wall_seconds += context_wall_seconds
                total_verification_wall_seconds += verification_wall_seconds
                verified_answers_with_token_count += (
                    problem_verified_answers_with_token_count
                )
                verified_answers_missing_token_count += (
                    problem_verified_answers_missing_token_count
                )
                verified_answer_tokens += problem_verified_answer_tokens
                pass_rate = (
                    (num_passed / num_verified * 100) if num_verified > 0 else 0.0
                )

                if success:
                    solved_count += 1
                    if isinstance(attempts_used, int):
                        total_attempts += attempts_used
                    print(
                        f"  SOLVED (first pass at attempt {attempts_used}/{max_attempts}) | "
                        f"pass rate: {num_passed}/{num_verified} ({pass_rate:.1f}%) | "
                        f"wrong declared: {num_wrong_declared}"
                    )

                    if save_proofs and proof:
                        original_bench_name = Path(
                            data.get("input_path", "dataset")
                        ).stem
                        proof_dir = (
                            Path(output_dir)
                            / original_bench_name
                            / problem_name
                        )
                        proof_dir.mkdir(parents=True, exist_ok=True)
                        proof_path = proof_dir / f"{safe_model_id}.lean"
                        proof_path.write_text(proof)
                        print(f"  Proof saved to {proof_path}")
                else:
                    print(
                        f"  FAILED (all {max_attempts} attempts) | "
                        f"pass rate: {num_passed}/{num_verified} ({pass_rate:.1f}%) | "
                        f"wrong declared: {num_wrong_declared}"
                    )

                pbar.set_postfix(
                    {
                        "solved": f"{solved_count}/{len(per_problem_results) + 1}",
                        "acc": f"{solved_count / (len(per_problem_results) + 1):.1%}",
                        "lean_pass": f"{total_passed}/{total_verified}",
                        "wrong_decl": total_wrong_declared,
                        "avg_tok": (
                            f"{total_answer_tokens / answers_with_token_count:.1f}"
                            if answers_with_token_count > 0
                            else "n/a"
                        ),
                    }
                )

                per_problem_results.append(
                    {
                        "index": idx,
                        "name": problem_name,
                        "success": success,
                        "attempts_used": attempts_used if success else None,
                        "num_verified": num_verified,
                        "num_compiled": num_compiled,
                        "num_passed": num_passed,
                        "num_wrong_declared": num_wrong_declared,
                        "num_precheck_rejected": num_precheck_rejected,
                        "precheck_reasons": verification.get("precheck_reasons", {}),
                        "num_timeouts": num_timeouts,
                        "context_wall_seconds": context_wall_seconds,
                        "verification_wall_seconds": verification_wall_seconds,
                        "candidate_results": verification.get("candidate_results", []),
                        "pass_rate": pass_rate,
                        "num_answers": num_answers,
                        "answers_with_token_count": (problem_answers_with_token_count),
                        "answers_missing_token_count": (
                            problem_answers_missing_token_count
                        ),
                        "total_answer_tokens": problem_total_answer_tokens,
                        "average_tokens_per_answer": (
                            problem_average_tokens_per_answer
                        ),
                        "verified_num_answers": verification.get(
                            "verified_num_answers", 0
                        ),
                        "verified_answers_with_token_count": (
                            problem_verified_answers_with_token_count
                        ),
                        "verified_answers_missing_token_count": (
                            problem_verified_answers_missing_token_count
                        ),
                        "verified_total_answer_tokens": (
                            problem_verified_answer_tokens
                        ),
                        "verified_average_tokens_per_answer": (
                            problem_verified_average_tokens_per_answer
                        ),
                        "error": None,
                    }
                )
                per_problem_results.sort(key=lambda result: result["index"])
                write_json_atomic(
                    partial_file, {"per_problem_results": per_problem_results}
                )
            except Exception as e:
                print(f"Error while processing problem index {idx}: {e}")
                print(traceback.format_exc())

                problem_name = (
                    problem.get("name", f"problem_{idx}")
                    if isinstance(problem, dict)
                    else f"problem_{idx}"
                )
                per_problem_results.append(
                    {
                        "index": idx,
                        "name": problem_name,
                        "success": False,
                        "attempts_used": None,
                        "num_verified": 0,
                        "num_compiled": 0,
                        "num_passed": 0,
                        "num_wrong_declared": 0,
                        "num_precheck_rejected": 0,
                        "precheck_reasons": {},
                        "num_timeouts": 0,
                        "context_wall_seconds": 0.0,
                        "verification_wall_seconds": 0.0,
                        "candidate_results": [],
                        "pass_rate": 0.0,
                        "num_answers": 0,
                        "answers_with_token_count": 0,
                        "answers_missing_token_count": 0,
                        "total_answer_tokens": 0,
                        "average_tokens_per_answer": None,
                        "verified_num_answers": 0,
                        "verified_answers_with_token_count": 0,
                        "verified_answers_missing_token_count": 0,
                        "verified_total_answer_tokens": 0,
                        "verified_average_tokens_per_answer": None,
                        "error": str(e),
                    }
                )
                per_problem_results.sort(key=lambda result: result["index"])
                try:
                    write_json_atomic(
                        partial_file, {"per_problem_results": per_problem_results}
                    )
                except Exception as save_err:
                    print(f"Warning: failed to save partial results: {save_err}")
                continue

        total_problems = len(problems)
        accuracy = solved_count / total_problems if total_problems > 0 else 0.0
        overall_pass_rate = (
            (total_passed / total_verified) if total_verified > 0 else 0.0
        )
        average_tokens_per_answer = (
            total_answer_tokens / answers_with_token_count
            if answers_with_token_count > 0
            else None
        )
        average_tokens_per_verified_answer = (
            verified_answer_tokens / verified_answers_with_token_count
            if verified_answers_with_token_count > 0
            else None
        )

        results = {
            "model_id": model_id,
            "max_attempts": max_attempts,
            "lean_version": lean_version,
            "timestamp": datetime.now().isoformat(),
            "total_problems": total_problems,
            "num_correct": solved_count,
            "accuracy": accuracy,
            "average_attempts_to_solve": (
                total_attempts / solved_count if solved_count > 0 else None
            ),
            "total_verified": total_verified,
            "total_compiled": total_compiled,
            "total_passed": total_passed,
            "total_wrong_declared": total_wrong_declared,
            "total_precheck_rejected": total_precheck_rejected,
            "total_timeouts": total_timeouts,
            "total_context_wall_seconds": total_context_wall_seconds,
            "total_verification_wall_seconds": (total_verification_wall_seconds),
            "overall_pass_rate": overall_pass_rate,
            "num_answers": total_answers,
            "answers_with_token_count": answers_with_token_count,
            "answers_missing_token_count": answers_missing_token_count,
            "total_answer_tokens": total_answer_tokens,
            "average_tokens_per_answer": average_tokens_per_answer,
            "verified_answers_with_token_count": verified_answers_with_token_count,
            "verified_answers_missing_token_count": (
                verified_answers_missing_token_count
            ),
            "verified_total_answer_tokens": verified_answer_tokens,
            "average_tokens_per_verified_answer": (average_tokens_per_verified_answer),
            "raw_outputs_path": raw_outputs_path,
            "num_workers": resolved_num_workers,
            "batch_size": resolved_batch_size,
            "timeout_per_cmd": timeout_per_cmd,
            "max_heartbeats": max_heartbeats,
            "max_verify_chars": max_verify_chars,
            "candidate_header_mode": candidate_header_mode,
            "memory_hard_limit_mb": memory_hard_limit_mb,
            "max_total_memory": max_total_memory,
            "max_process_memory": max_process_memory,
            "max_restart_attempts": max_restart_attempts,
            "lean_cache_strategy": cache_strategy,
            "enable_incremental_optimization": enable_incremental_optimization,
            "enable_parallel_elaboration": enable_parallel_elaboration,
            "per_problem_results": per_problem_results,
        }

        try:
            write_json_atomic(output_file, results)
            if os.path.exists(partial_file):
                os.remove(partial_file)
        except Exception as e:
            print(f"Failed to write results to {output_file}: {e}")
            print(traceback.format_exc())

        print("\n" + "=" * 60)
        print("BENCHMARK SUMMARY (LEAN VERIFICATION)")
        print("=" * 60)
        print(f"Model: {model_id}")
        print(f"Total problems: {total_problems}")
        print(f"Num correct: {solved_count}")
        print(f"Accuracy: {accuracy:.2%}")
        if solved_count > 0:
            print(f"Average attempts to solve: {total_attempts / solved_count:.2f}")
        print(
            f"Overall pass rate: {total_passed}/{total_verified} "
            f"({overall_pass_rate * 100:.1f}%)"
        )
        if average_tokens_per_verified_answer is not None:
            print(
                "Average tokens per verified answer: "
                f"{average_tokens_per_verified_answer:.1f} "
                f"({verified_answer_tokens} tokens / "
                f"{verified_answers_with_token_count} answers)"
            )
        else:
            print("Average tokens per verified answer: n/a")
        if average_tokens_per_answer is not None:
            print(
                f"Average tokens per answer: {average_tokens_per_answer:.1f} "
                f"({total_answer_tokens} tokens / "
                f"{answers_with_token_count} answers)"
            )
        else:
            print("Average tokens per answer: n/a")
        if answers_missing_token_count or verified_answers_missing_token_count:
            print(
                "Missing token counts: "
                f"{answers_missing_token_count}/{total_answers} answers, "
                f"{verified_answers_missing_token_count}/{total_passed} verified."
            )
        print(f"Wrong declared (total): {total_wrong_declared}")
        print(f"Precheck rejected (total): {total_precheck_rejected}")
        print(f"Timeout candidates (total): {total_timeouts}")
        print(
            "Lean wall time (summed across overlapping questions): "
            f"context={total_context_wall_seconds:.1f}s, "
            f"candidate_batches={total_verification_wall_seconds:.1f}s"
        )
        print(f"Results saved to: {output_file}")
        print("=" * 60)

        return results
    finally:
        if verification_jobs is not None:
            verification_jobs.close()
        if pool is not None:
            try:
                pool.close()
            except Exception as e:
                print(f"Warning: failed to close Lean server pool cleanly: {e}")
                print(traceback.format_exc())


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run Lean verification on previously generated LLM outputs "
            "(from evaluate_prover_model_run.py)."
        )
    )
    parser.add_argument(
        "--input_path",
        "-i",
        type=str,
        required=True,
        help="Path to the raw outputs JSON produced by evaluate_prover_model_run.py.",
    )
    parser.add_argument(
        "--lean_version",
        "-lv",
        type=str,
        default="v4.15.0",
        help="Version of Lean to use; Mathlib is used at the tag of the same name.",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        type=str,
        default="results",
        help="Directory for the results JSON and saved proofs (default: results).",
    )
    parser.add_argument(
        "--save-proofs",
        "-sp",
        action="store_true",
        default=False,
        help=(
            "Save successful proofs to {output-dir}/{bench}/{problem}/{model}.lean"
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume from partial results file if it exists.",
    )
    parser.add_argument(
        "--num-workers",
        "-nw",
        type=int,
        default=None,
        help=(
            "Number of Lean workers to use in this job. Defaults to "
            f"min(cpu_affinity_count, total_candidates, {MAX_PROCESSES}) across all questions. "
            "Lower this when running several jobs in parallel."
        ),
    )
    parser.add_argument(
        "--batch-size",
        "-bs",
        type=int,
        default=None,
        help=(
            "Candidate buffer shared across questions, and maximum candidates per "
            "Lean batch within a question. Defaults to 4 * num_workers."
        ),
    )
    parser.add_argument(
        "--timeout-per-cmd",
        "-t",
        type=int,
        default=DEFAULT_TIMEOUT_PER_CMD,
        help="Timeout in seconds per Lean command.",
    )
    parser.add_argument(
        "--max-heartbeats",
        type=int,
        default=DEFAULT_MAX_HEARTBEATS,
        help=(
            "Maximum Lean heartbeats per source. Explicit 0 or larger settings "
            "in model output are clamped. Default: 800000."
        ),
    )
    parser.add_argument(
        "--max-verify-chars",
        type=int,
        default=DEFAULT_MAX_VERIFY_CHARS,
        help=(
            "Reject larger Lean candidates before compilation. Set 0 to disable. "
            "Default: 262144."
        ),
    )
    parser.add_argument(
        "--candidate-header-mode",
        choices=("authoritative", "allow"),
        default="authoritative",
        help=(
            "Reject model-emitted imports that differ from the benchmark import "
            "block (default), or explicitly allow them."
        ),
    )
    parser.add_argument(
        "--memory-hard-limit-mb",
        type=int,
        default=16384,
        help=(
            "Optional OS-level per-server memory cap in MB (Linux only). "
            "Useful for preventing OOM kills when many jobs run concurrently."
        ),
    )
    parser.add_argument(
        "--max-total-memory",
        type=float,
        default=0.8,
        help="Restart Lean workers when total system memory usage exceeds this fraction.",
    )
    parser.add_argument(
        "--max-process-memory",
        type=float,
        default=0.8,
        help="Restart Lean workers when per-process memory usage exceeds this fraction.",
    )
    parser.add_argument(
        "--max-restart-attempts",
        type=int,
        default=5,
        help="Maximum AutoLeanServer restart attempts per command.",
    )
    parser.add_argument(
        "--disable-incremental-optimization",
        action="store_true",
        default=False,
        help="Disable Lean REPL incremental optimization.",
    )
    parallel_elaboration = parser.add_mutually_exclusive_group()
    parallel_elaboration.add_argument(
        "--enable-parallel-elaboration",
        dest="enable_parallel_elaboration",
        action="store_true",
        help=(
            "Enable Lean's internal parallel elaboration. Disabled by default: with many "
            "workers per machine it oversubscribes the CPUs, which is less stable."
        ),
    )
    parallel_elaboration.add_argument(
        "--disable-parallel-elaboration",
        dest="enable_parallel_elaboration",
        action="store_false",
        help=argparse.SUPPRESS,
    )
    parser.set_defaults(enable_parallel_elaboration=False)

    args = parser.parse_args()

    benchmark_from_raw_outputs(
        raw_outputs_path=args.input_path,
        lean_version=args.lean_version,
        save_proofs=args.save_proofs,
        resume=args.resume,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        timeout_per_cmd=args.timeout_per_cmd,
        memory_hard_limit_mb=args.memory_hard_limit_mb,
        max_total_memory=args.max_total_memory,
        max_process_memory=args.max_process_memory,
        max_restart_attempts=args.max_restart_attempts,
        enable_incremental_optimization=not args.disable_incremental_optimization,
        enable_parallel_elaboration=args.enable_parallel_elaboration,
        candidate_header_mode=args.candidate_header_mode,
        max_heartbeats=args.max_heartbeats,
        max_verify_chars=args.max_verify_chars,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
