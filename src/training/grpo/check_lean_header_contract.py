#!/usr/bin/env python3
"""Fail fast when GRPO train data cannot use its promised Lean import cache."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import os
from pathlib import Path
import re
import sys
from typing import Any, Iterable

import pandas as pd

try:
    from utils.lean_cache_utils import (
        canonical_import_header,
        split_leading_import_block,
        strip_lean_comments,
    )
    from utils.feedback_utils import remove_feedback_and_state_blocks
    from utils.prompt_utils import extract_lean_code, split_context_and_command
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from utils.lean_cache_utils import (
        canonical_import_header,
        split_leading_import_block,
        strip_lean_comments,
    )
    from utils.feedback_utils import remove_feedback_and_state_blocks
    from utils.prompt_utils import extract_lean_code, split_context_and_command


SORRY_RE = re.compile(r"(?<![A-Za-z0-9_'])sorry(?![A-Za-z0-9_'])", re.IGNORECASE)
MAX_HEARTBEATS_RE = re.compile(
    r"(?m)^(\s*set_option\s+maxHeartbeats\s+)(\d+)(\b.*)$"
)


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def runtime_normalize(
    source: str,
    max_heartbeats: int,
    *,
    strip_comments: bool = True,
) -> str:
    def replace(match: re.Match[str]) -> str:
        value = int(match.group(2))
        if max_heartbeats > 0 and (value == 0 or value > max_heartbeats):
            return f"{match.group(1)}{max_heartbeats}{match.group(3)}"
        return match.group(0)

    clean = remove_feedback_and_state_blocks(source)
    if strip_comments:
        clean = strip_lean_comments(clean)
    return MAX_HEARTBEATS_RE.sub(replace, clean).strip()


def expand_paths(values: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for value in values:
        stripped = value.strip()
        if stripped.startswith("["):
            parsed = ast.literal_eval(stripped)
            if not isinstance(parsed, (list, tuple)):
                raise ValueError(f"Expected a path list, got {value!r}")
            paths.extend(Path(str(item)) for item in parsed)
        else:
            paths.append(Path(stripped))
    return paths


def question_from_extra_info(extra: Any) -> str:
    if isinstance(extra, dict):
        question = extra.get("question", "")
        return question if isinstance(question, str) else ""
    return ""


def inspect_paths(
    paths: list[Path],
    max_heartbeats: int,
    *,
    strip_comments: bool = True,
) -> dict[str, Any]:
    header_counts: Counter[str] = Counter()
    context_counts: Counter[str] = Counter()
    rows = 0
    missing_question = 0
    missing_declaration = 0
    unsafe_context = 0

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Train parquet does not exist: {path}")
        frame = pd.read_parquet(path, columns=["extra_info"])
        for extra in frame["extra_info"]:
            rows += 1
            question = question_from_extra_info(extra)
            if not question.strip():
                missing_question += 1
                header_counts["<missing>"] += 1
                continue
            lean_source = runtime_normalize(
                extract_lean_code(question) or question,
                max_heartbeats,
                strip_comments=strip_comments,
            )
            split = split_leading_import_block(lean_source)
            header_counts[split.canonical if split is not None else "<missing>"] += 1

            context, _, found = split_context_and_command(lean_source)
            if not found:
                missing_declaration += 1
            if SORRY_RE.search(context):
                unsafe_context += 1
            digest = hashlib.sha256(context.encode("utf-8")).hexdigest()
            context_counts[digest] += 1

    return {
        "rows": rows,
        "header_counts": header_counts,
        "unique_contexts": len(context_counts),
        "missing_question": missing_question,
        "missing_declaration": missing_declaration,
        "unsafe_context": unsafe_context,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the normalized Lean import header in GRPO train parquet."
    )
    parser.add_argument("paths", nargs="+", help="Train parquet path(s).")
    parser.add_argument(
        "--expected-imports",
        default="Mathlib,Aesop",
        help="Comma-separated modules, in their required order.",
    )
    parser.add_argument(
        "--max-heartbeats",
        type=int,
        default=int(os.environ.get("LEAN_MAX_HEARTBEATS", "800000")),
        help="Runtime heartbeat cap used when computing context-cache cardinality.",
    )
    parser.add_argument(
        "--strip-comments",
        action=argparse.BooleanOptionalAction,
        default=env_bool("LEAN_STRIP_COMMENTS", True),
        help="Mirror LEAN_STRIP_COMMENTS while normalizing runtime contexts.",
    )
    parser.add_argument(
        "--max-unique-headers",
        type=int,
        default=int(os.environ.get("LEAN_MAX_DATA_HEADERS", "64")),
        help="Fail if the combined input has more canonical import headers.",
    )
    parser.add_argument(
        "--max-unique-contexts",
        type=int,
        default=int(os.environ.get("LEAN_MAX_DATA_CONTEXTS", "4096")),
        help="Fail if the combined input has more normalized problem contexts.",
    )
    parser.add_argument(
        "--allow-mixed-headers",
        action="store_true",
        help=(
            "Audit rows/context cardinality without requiring --expected-imports. "
            "Use for heterogeneous validation data, not GRPO train data."
        ),
    )
    args = parser.parse_args()

    paths = expand_paths(args.paths)
    expected = canonical_import_header(args.expected_imports)
    if args.max_unique_headers <= 0:
        parser.error("--max-unique-headers must be positive")
    if args.max_unique_contexts <= 0:
        parser.error("--max-unique-contexts must be positive")
    stats = inspect_paths(
        paths,
        args.max_heartbeats,
        strip_comments=args.strip_comments,
    )
    counts: Counter[str] = stats["header_counts"]

    print(
        "Lean train cache preflight: "
        f"rows={stats['rows']}, header_variants={len(counts)}, "
        f"unique_contexts={stats['unique_contexts']}, "
        f"missing_declaration={stats['missing_declaration']}, "
        f"unsafe_helper_context={stats['unsafe_context']}"
    )
    for header, count in counts.most_common():
        print(f"  {count:>8}  {header!r}")

    if stats["rows"] == 0:
        raise SystemExit("Lean train cache preflight failed: input contains zero rows.")
    if not args.allow_mixed_headers and counts != Counter({expected: stats["rows"]}):
        raise SystemExit(
            "Lean train cache preflight failed: every row must begin with "
            f"{expected!r}; observed {dict(counts)!r}."
        )
    if len(counts) > args.max_unique_headers:
        raise SystemExit(
            "Lean train cache preflight failed: canonical header cardinality "
            f"{len(counts)} exceeds --max-unique-headers "
            f"{args.max_unique_headers}."
        )
    if stats["unique_contexts"] > args.max_unique_contexts:
        raise SystemExit(
            "Lean train cache preflight failed: normalized context cardinality "
            f"{stats['unique_contexts']} exceeds --max-unique-contexts "
            f"{args.max_unique_contexts}."
        )
    if args.allow_mixed_headers:
        print(
            "Lean validation cache audit passed: mixed headers are allowed and "
            "context cardinality is bounded."
        )
    else:
        print(f"Lean train cache contract passed: all rows begin with {expected!r}.")


if __name__ == "__main__":
    main()
