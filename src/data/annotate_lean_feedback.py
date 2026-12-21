#!/usr/bin/env python3
"""Annotate Lean proofs with Lean's proof states and diagnostics (feedback blocks).

Each proof is compiled once through lean-interact with tactic traces (Lean
--lean_version with Mathlib at the tag of the same name, --timeout seconds per proof),
and Lean's feedback is inserted into the code as compact feedback blocks, Lean comments
of the form /- <feedback> ... </feedback> -/ (the format of Section 4.2 and Appendix C of the paper):

- A state block ("-- proof state:") before each tactic line gives the state in which
  the tactic starts; tactics on the same source line share one block. Within a proof,
  it lists only new or changed hypotheses ("name : type"; a changed type is followed by
  "(was <old type>)"), then the case labels and goals ("⊢ ...").
- A diagnostic block after the line where a message ends holds Lean's errors and
  informational messages ("-- type: error, msg: ..." or "-- type: info, msg: ...");
  warnings are dropped.
- Annotation stops at the first error: the output ends with the diagnostic block of the
  first line that has an error, and later code is omitted. A proof without errors is
  annotated in full. A timeout or other failure appends one error block instead.

One-line tactic proofs (theorem t : P := by tac) are first moved to their own line.
Rows whose proof already contains feedback blocks are copied unchanged unless
--replace_feedback is given, in which case the old blocks are removed first.

Input: a .jsonl or .json file (--input_path) or a Hugging Face dataset (--hf_dataset);
the proof is the first nonempty field among --proof_keys, either text with a fenced
Lean block or plain Lean code. Output: the input rows as JSONL, with the annotated
proof (the text with its Lean block replaced) in --answer_feedback_key, the verdict in
--validity_key (True if Lean reports no error and no sorry, None if the check failed)
and, with --feedback_key, Lean's messages.

Example:
  python src/data/annotate_lean_feedback.py --input_path proofs.jsonl \\
      --output_path proofs_annotated.jsonl --proof_keys lean_code --resume
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

from lean_interact import Command, LeanREPLConfig, LeanServer, LeanServerPool, TempRequireProject
import datasets

try:
    from utils.feedback_utils import (
        FEEDBACK_BLOCK_RE,
        append_proof_state_feedback,
        exception_feedback_block,
        feedback_messages,
        remove_feedback_and_state_blocks,
    )
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from utils.feedback_utils import (
        FEEDBACK_BLOCK_RE,
        append_proof_state_feedback,
        exception_feedback_block,
        feedback_messages,
        remove_feedback_and_state_blocks,
    )


FENCED_LEAN_RE = re.compile(r"```(lean4?|Lean4?)\s*\n([\s\S]*?)```", re.MULTILINE)
FENCED_ANY_RE = re.compile(r"```\s*\n([\s\S]*?)```", re.MULTILINE)
INLINE_DECLARATION_PROOF_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)"
    r"(?P<head>(?:theorem|lemma|example|def|instance)\b[^\n]*?:=\s*by)"
    r"[ \t]+(?P<body>\S[^\n]*)$"
)


def expand_inline_declaration_proofs(code: str) -> str:
    """Put one-line declaration tactics on their own indented line.

    Lean reports the first tactic in ``theorem t : P := by exact h`` on the
    declaration's line. The feedback renderer is line-oriented, so leaving the
    proof inline would place its proof state before ``theorem``. Normalizing to
    a multiline proof gives the tactic its own source line and therefore a
    semantically correct feedback insertion point.
    """

    def replace(match: re.Match[str]) -> str:
        indent = match.group("indent")
        return (
            f"{indent}{match.group('head')}\n"
            f"{indent}  {match.group('body')}"
        )

    return INLINE_DECLARATION_PROOF_RE.sub(replace, code)


def get_nested(obj: dict[str, Any], key: str) -> Any:
    cur: Any = obj
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def set_nested(obj: dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    cur = obj
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def choose_proof_field(
    row: dict[str, Any], proof_keys: list[str]
) -> tuple[str | None, str | None]:
    for key in proof_keys:
        value = get_nested(row, key)
        if isinstance(value, str) and value.strip():
            return key, value
    return None, None


def extract_lean_code(text: str) -> str:
    m = FENCED_LEAN_RE.search(text)
    if m:
        return m.group(2).strip()
    m2 = FENCED_ANY_RE.search(text)
    if m2:
        return m2.group(1).strip()
    return text.strip()


def response_is_valid(resp: Any) -> bool:
    """Return Lean validity, preferring the library helper when available."""
    if isinstance(resp, Exception):
        return False

    lean_code_is_valid = getattr(resp, "lean_code_is_valid", None)
    if callable(lean_code_is_valid):
        try:
            return bool(lean_code_is_valid(allow_sorry=False))
        except Exception:
            pass

    messages = getattr(resp, "messages", None) or []
    sorries = getattr(resp, "sorries", None) or []
    has_errors = any(str(getattr(m, "severity", "")) == "error" for m in messages)
    has_sorries = any(str(s).strip() for s in sorries)
    return not has_errors and not has_sorries


def build_feedback_payload(resp: Any, timeout: int) -> dict[str, Any]:
    """Build a structured metadata dict from a Lean response."""
    if isinstance(resp, Exception):
        return {
            "valid": None,
            "status": "exception",
            "timeout_seconds": timeout,
            "exception": f"{type(resp).__name__}: {resp}",
            "messages": [],
            "sorries": [],
        }

    messages = getattr(resp, "messages", None) or []
    sorries = getattr(resp, "sorries", None) or []

    packed_msgs = []
    errors = 0
    warnings = 0
    infos = 0
    for m in messages:
        sev = str(getattr(m, "severity", "info"))
        data = str(getattr(m, "data", "")).strip()
        packed_msgs.append({"severity": sev, "data": data})
        if sev == "error":
            errors += 1
        elif sev == "warning":
            warnings += 1
        else:
            infos += 1

    sorries_text = [str(s).strip() for s in sorries if str(s).strip()]
    valid = response_is_valid(resp)

    return {
        "valid": valid,
        "status": "ok" if valid else "failed",
        "errors": errors,
        "warnings": warnings,
        "infos": infos,
        "sorries": sorries_text,
        "messages": packed_msgs,
    }


# ---------------------------------------------------------------------------
# Core annotation: single-pass with all_tactics=True
# ---------------------------------------------------------------------------


def _build_annotated_lean(clean: str, resp: Any) -> str:
    """Build annotated Lean code from a clean proof and a Lean response.

    Inserts /- <feedback> proof-state blocks (with hypothesis deduplication)
    before each tactic line, and message blocks after lines that produce
    messages.  Stops inserting after the first error-bearing line.
    """
    if isinstance(resp, Exception):
        fb = exception_feedback_block(resp)
        return f"{clean}\n\n{fb}"

    # Collect first tactic per start line (deduplicate)
    seen_start_lines: set[int] = set()
    tactics_by_line: dict[int, str] = {}
    for tactic in (getattr(resp, "tactics", None) or []):
        start_line = tactic.start_pos.line
        if start_line in seen_start_lines:
            continue
        seen_start_lines.add(start_line)
        tactics_by_line[start_line] = tactic.goals

    # Collect messages by end line
    messages_by_line: dict[int, list[dict]] = defaultdict(list)
    for m in (getattr(resp, "messages", None) or []):
        sev = str(getattr(m, "severity", "info"))
        data = str(getattr(m, "data", "")).strip()
        end_line = getattr(getattr(m, "end_pos", None), "line", None)
        if end_line is not None:
            messages_by_line[end_line].append({"severity": sev, "data": data})

    saved_hypotheses: dict[str, str] = {}
    cmd_lines = clean.splitlines()
    out_lines: list[str] = []
    for line_num_0, line in enumerate(cmd_lines):
        line_num = line_num_0 + 1  # 1-indexed
        indent = len(line) - len(line.lstrip())
        pad = " " * indent

        if line_num in tactics_by_line:
            append_proof_state_feedback(
                out_lines,
                tactics_by_line[line_num],
                indent=indent,
                saved_hypotheses=saved_hypotheses,
            )

        out_lines.append(line)

        if line_num in messages_by_line:
            msg, any_errors = feedback_messages(messages_by_line[line_num], offset=indent)
            if not msg:
                continue

            out_lines.append(f"{pad}/- <feedback>")
            out_lines.append(msg)
            out_lines.append(f"{pad}</feedback> -/")
            if any_errors:
                break

    return "\n".join(out_lines)


def annotate_lean_code(
    lean_code: str,
    pool: LeanServerPool,
    timeout: int,
) -> tuple[str, dict[str, Any]]:
    """Annotate a Lean proof using all_tactics=True in a single pass.

    Returns (annotated_code, payload) where payload includes a 'valid' field.
    """
    clean = expand_inline_declaration_proofs(
        remove_feedback_and_state_blocks(lean_code)
    )

    try:
        resp = pool.run(
            Command(cmd=clean, all_tactics=True),
            timeout=timeout,
        )
    except Exception as e:
        resp = e

    annotated = _build_annotated_lean(clean, resp)
    payload = build_feedback_payload(resp, timeout)
    return annotated, payload


# ---------------------------------------------------------------------------
# Text-level helpers (fence-aware wrappers)
# ---------------------------------------------------------------------------


def replace_lean_code_in_text(text: str, new_lean_code: str) -> str:
    m = FENCED_LEAN_RE.search(text)
    if m:
        lang = m.group(1)
        return text[: m.start()] + f"```{lang}\n{new_lean_code}\n```" + text[m.end() :]
    m2 = FENCED_ANY_RE.search(text)
    if m2:
        return text[: m2.start()] + f"```\n{new_lean_code}\n```" + text[m2.end() :]
    return new_lean_code


# ---------------------------------------------------------------------------
# Dataset I/O helpers
# ---------------------------------------------------------------------------


def count_jsonl_lines(path: Path) -> int:
    if not path.exists():
        return 0
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for _ in f:
            n += 1
    return n


def iter_json_like(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return

    if suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, list):
            raise ValueError("JSON input must be a list of objects.")
        for row in payload:
            yield row
        return

    raise ValueError(f"Unsupported input format: {suffix}. Use .jsonl or .json")


def iter_hf_rows(
    dataset_id: str,
    subset: str | None,
    split: str,
    revision: str | None,
    data_files: str | None,
    streaming: bool,
):
    kwargs: dict[str, Any] = {
        "path": dataset_id,
        "name": subset,
        "split": split,
        "streaming": streaming,
    }
    if revision:
        kwargs["revision"] = revision
    if data_files:
        kwargs["data_files"] = data_files
    ds = datasets.load_dataset(**kwargs)
    for row in ds:
        yield row


# ---------------------------------------------------------------------------
# Main processing loop
# ---------------------------------------------------------------------------


def process(
    input_path: Path | None,
    hf_dataset: str | None,
    hf_subset: str | None,
    hf_split: str,
    hf_revision: str | None,
    hf_data_files: str | None,
    hf_streaming: bool,
    output_path: Path,
    proof_keys: list[str],
    answer_feedback_key: str,
    feedback_key: str | None,
    validity_key: str | None,
    lean_version: str,
    require_pkg: str,
    num_workers: int,
    batch_size: int,
    timeout: int,
    replace_feedback: bool,
    from_idx: int | None,
    to_idx: int | None,
    max_rows: int | None,
    resume: bool,
) -> dict[str, Any]:
    # Determine effective row range.
    # --resume overrides from_idx by counting existing output lines.
    base_start = from_idx or 0
    if resume:
        already_done = count_jsonl_lines(output_path)
        start_row = base_start + already_done
    else:
        start_row = base_start
    end_row = to_idx  # None means no upper bound

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if resume and output_path.exists() else "w"

    project = TempRequireProject(lean_version=lean_version, require=require_pkg)
    config = LeanREPLConfig(project=project)
    pool = LeanServerPool(config, num_workers=num_workers)

    scanned = 0
    processed = 0
    missing_proof = 0
    with_feedback = 0
    valid_count = 0
    failed = 0

    rows_batch: list[dict[str, Any]] = []
    fields_batch: list[str | None] = []
    proof_text_batch: list[str | None] = []

    if input_path is not None:
        row_iter = iter_json_like(input_path)
        source_desc = str(input_path)
    else:
        row_iter = iter_hf_rows(
            dataset_id=hf_dataset or "",
            subset=hf_subset,
            split=hf_split,
            revision=hf_revision,
            data_files=hf_data_files,
            streaming=hf_streaming,
        )
        source_desc = f"hf://{hf_dataset} [{hf_split}]"

    def flush_batch(writer):
        nonlocal processed, with_feedback, valid_count, failed
        if not rows_batch:
            return

        # Separate rows that need verification from those that don't
        verify_indices = []  # indices into rows_batch that need lean checking
        lean_codes = []      # cleaned lean code for each
        raw_proofs = []      # original proof text for each

        for idx, (row, field, proof_text) in enumerate(zip(rows_batch, fields_batch, proof_text_batch)):
            if field is None or proof_text is None:
                continue
            lean_code = extract_lean_code(proof_text)
            if not replace_feedback and FEEDBACK_BLOCK_RE.search(lean_code):
                continue
            clean = expand_inline_declaration_proofs(
                remove_feedback_and_state_blocks(lean_code)
            )
            verify_indices.append(idx)
            lean_codes.append(clean)
            raw_proofs.append(proof_text)

        # Batch verify — all workers busy
        results = []
        if verify_indices:
            commands = [Command(cmd=c, all_tactics=True) for c in lean_codes]
            try:
                results = pool.run_batch(commands, timeout_per_cmd=timeout, show_progress=False)
            except Exception as e:
                results = [e] * len(commands)

        # Map results back
        result_map: dict[int, Any] = {}
        for i, batch_idx in enumerate(verify_indices):
            result_map[batch_idx] = (results[i], lean_codes[i], raw_proofs[i])

        # Write all rows
        for idx, (row, field, proof_text) in enumerate(zip(rows_batch, fields_batch, proof_text_batch)):
            if field is None or proof_text is None:
                if validity_key:
                    set_nested(row, validity_key, False)
                writer.write(json.dumps(row, ensure_ascii=False) + "\n")
                processed += 1
                continue

            if idx not in result_map:
                # Had existing feedback, not replaced
                writer.write(json.dumps(row, ensure_ascii=False) + "\n")
                processed += 1
                continue

            resp, clean, raw_proof = result_map[idx]

            annotated_lean = _build_annotated_lean(clean, resp)

            payload = build_feedback_payload(resp, timeout)
            updated_text = replace_lean_code_in_text(raw_proof, annotated_lean)

            set_nested(row, answer_feedback_key, updated_text)
            is_valid = payload.get("valid", False)
            if feedback_key:
                set_nested(row, feedback_key, payload)
            if validity_key:
                set_nested(row, validity_key, is_valid)

            if is_valid:
                valid_count += 1
            else:
                failed += 1
            with_feedback += 1

            writer.write(json.dumps(row, ensure_ascii=False) + "\n")
            processed += 1

        # Persist every completed batch. This makes --resume and partial retry
        # recovery reliable even if a later Lean worker hangs during teardown.
        writer.flush()
        rows_batch.clear()
        fields_batch.clear()
        proof_text_batch.clear()

    try:
        with open(output_path, mode, encoding="utf-8") as writer:
            for i, row in enumerate(
                tqdm(row_iter, desc="Annotating", unit="row")
            ):
                scanned += 1
                if i < start_row:
                    continue
                if end_row is not None and i >= end_row:
                    break
                if max_rows is not None and processed >= max_rows:
                    break

                if not isinstance(row, dict):
                    continue

                field, proof_text = choose_proof_field(row, proof_keys)
                if field is None or proof_text is None:
                    missing_proof += 1
                    rows_batch.append(row)
                    fields_batch.append(None)
                    proof_text_batch.append(None)
                else:
                    rows_batch.append(row)
                    fields_batch.append(field)
                    proof_text_batch.append(proof_text)

                if len(rows_batch) >= batch_size:
                    flush_batch(writer)

            flush_batch(writer)
    finally:
        pool.close()

    return {
        "input_path": str(input_path) if input_path is not None else None,
        "input_source": source_desc,
        "hf_dataset": hf_dataset,
        "hf_subset": hf_subset,
        "hf_split": hf_split,
        "hf_streaming": hf_streaming,
        "output_path": str(output_path),
        "lean_version": lean_version,
        "require": require_pkg,
        "num_workers": num_workers,
        "batch_size": batch_size,
        "timeout": timeout,
        "resume_start_row": start_row if resume else None,
        "from_idx": start_row,
        "to_idx": end_row,
        "rows_scanned": scanned,
        "rows_processed": processed,
        "rows_with_feedback": with_feedback,
        "rows_valid": valid_count,
        "rows_failed": failed,
        "rows_missing_proof": missing_proof,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Annotate Lean proofs with tactic-level proof states and verifier feedback."
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--input_path",
        type=Path,
        help="Input .jsonl or .json dataset.",
    )
    source_group.add_argument(
        "--hf_dataset",
        type=str,
        help="Hugging Face dataset id, e.g. AI-MO/NuminaMath-LEAN.",
    )
    parser.add_argument(
        "--hf_subset", type=str, default=None,
        help="Optional Hugging Face dataset config/subset name.",
    )
    parser.add_argument(
        "--hf_split", type=str, default="train",
        help="Hugging Face split name.",
    )
    parser.add_argument(
        "--hf_revision", type=str, default=None,
        help="Optional Hugging Face dataset revision.",
    )
    parser.add_argument(
        "--hf_data_files", type=str, default=None,
        help="Optional data_files argument forwarded to datasets.load_dataset.",
    )
    parser.add_argument(
        "--hf_streaming", action="store_true", default=False,
        help="Use streaming mode for Hugging Face datasets.",
    )
    parser.add_argument("--output_path", required=True, type=Path, help="Output .jsonl path.")
    parser.add_argument(
        "--proof_keys",
        type=str,
        default="lean_code,answer,proof,generated",
        help="Comma-separated candidate fields to find Lean proof text (supports dotted keys).",
    )
    parser.add_argument(
        "--answer_feedback_key",
        type=str,
        default="answer_feedback",
        help="Field name to store the annotated proof (original field is kept untouched).",
    )
    parser.add_argument(
        "--feedback_key",
        type=str,
        default="",
        help="Optional dotted field name to store structured feedback metadata.",
    )
    parser.add_argument(
        "--validity_key",
        type=str,
        default="valid",
        help="Dotted field name to store boolean validity (no errors, no sorries). Empty to disable.",
    )
    parser.add_argument("--lean_version", type=str, default="v4.15.0")
    parser.add_argument("--require", type=str, default="mathlib")
    parser.add_argument("--num_workers", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument(
        "--replace_feedback",
        action="store_true",
        default=False,
        help="Replace existing feedback/proof-state blocks if present. By default existing blocks are kept.",
    )
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument(
        "--from_idx",
        type=int,
        default=None,
        help="Start processing from this row index (0-based, inclusive). Overridden by --resume.",
    )
    parser.add_argument(
        "--to_idx",
        type=int,
        default=None,
        help="Stop processing at this row index (0-based, exclusive). If omitted, process to the end.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume from existing output JSONL by skipping its line count from input.",
    )

    args = parser.parse_args()

    proof_keys = [k.strip() for k in args.proof_keys.split(",") if k.strip()]
    if not proof_keys:
        raise ValueError("proof_keys cannot be empty.")

    if args.output_path.suffix.lower() != ".jsonl":
        raise ValueError("output_path must end with .jsonl for streaming/resume safety.")

    if args.input_path is None and not args.hf_dataset:
        raise ValueError("Provide either --input_path or --hf_dataset.")

    summary = process(
        input_path=args.input_path,
        hf_dataset=args.hf_dataset,
        hf_subset=args.hf_subset,
        hf_split=args.hf_split,
        hf_revision=args.hf_revision,
        hf_data_files=args.hf_data_files,
        hf_streaming=args.hf_streaming,
        output_path=args.output_path,
        proof_keys=proof_keys,
        answer_feedback_key=args.answer_feedback_key.strip(),
        feedback_key=args.feedback_key.strip() or None,
        validity_key=args.validity_key.strip() or None,
        lean_version=args.lean_version,
        require_pkg=args.require,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        timeout=args.timeout,
        replace_feedback=args.replace_feedback,
        from_idx=args.from_idx,
        to_idx=args.to_idx,
        max_rows=args.max_rows,
        resume=args.resume,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
