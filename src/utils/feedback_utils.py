"""Shared Lean feedback block formatting helpers.

These helpers mirror the format used by src/data/annotate_lean_feedback.py.
Keep tactic-level data, feedback modeling losses, and eval code using this
module so terminal states, hypothesis deduplication, and message formatting do
not drift into subtly different dialects.
"""

from __future__ import annotations

import re
from typing import Any


FEEDBACK_BLOCK_RE = re.compile(
    r"(--\s*<feedback>\n[\s\S]*?--\s*</feedback>\n?)|(/-\s*<feedback>\n[\s\S]*?</feedback>\s*-/\n?)",
    re.MULTILINE,
)
RAW_FEEDBACK_BLOCK_RE = re.compile(r"<feedback>\n?[\s\S]*?</feedback>\s*", re.MULTILINE)
UNCLOSED_FEEDBACK_BLOCK_RE = re.compile(
    r"(?:(?:/-|--)\s*)?<feedback>[\s\S]*\Z",
    re.MULTILINE,
)
PROOF_STATE_BLOCK_RE = re.compile(
    r"/-\s*<unsolved goals>\n[\s\S]*?</unsolved goals>\s*-/\n?",
    re.MULTILINE,
)
UNCLOSED_PROOF_STATE_BLOCK_RE = re.compile(
    r"/-\s*<unsolved goals>[\s\S]*\Z",
    re.MULTILINE,
)


def feedback_block(resp: Any, trailing_newline: bool = False) -> str:
    """Build a raw feedback block from all Lean response messages."""
    messages = getattr(resp, "messages", None) or []
    lines = ["/- <feedback>"]
    for message in messages:
        lines.append(
            f"-- type: {getattr(message, 'severity', 'info')}, "
            f"msg: {getattr(message, 'data', '')}"
        )
    lines.append("</feedback> -/")
    text = "\n".join(lines)
    return ensure_trailing_newline(text) if trailing_newline else text


def error_feedback_block(
    error_text: str,
    trailing_newline: bool = True,
    fallback: str = "Lean reported an error, but no error text was available.",
) -> str:
    """Build a standard error feedback block from already-selected text."""
    text = str(error_text or "").strip() or fallback
    block = f"/- <feedback>\n-- type: error, msg: {text}\n</feedback> -/"
    return ensure_trailing_newline(block) if trailing_newline else block


def exception_feedback_block(exc: Exception, trailing_newline: bool = False) -> str:
    block = f"/- <feedback>\n-- type: error, msg: {type(exc).__name__}: {exc}\n</feedback> -/"
    return ensure_trailing_newline(block) if trailing_newline else block


def is_no_goals_state(proof_state: str) -> bool:
    return str(proof_state or "").strip().lower() == "no goals"


def proof_state_block(proof_state: str, offset: int = 0) -> tuple[str, dict[str, str]]:
    """Parse Lean proof-state text into goal/case lines and hypotheses.

    This is intentionally the same shape used by annotate_lean_feedback.py:
    hypotheses are returned separately so consecutive feedback blocks can omit
    unchanged hypotheses, while case labels and target lines remain in order.
    """
    lines: list[str] = []
    hypotheses: dict[str, str] = {}
    pad = " " * offset

    if not proof_state or is_no_goals_state(proof_state):
        return "", {}

    proof_lines = proof_state.splitlines()
    base_indent: int | None = None
    for line in proof_lines:
        if line.strip():
            base_indent = len(line) - len(line.lstrip())
            break
    if base_indent is None:
        return "", {}

    current_hyp_names: list[str] | None = None
    current_hyp_val_parts: list[str] = []
    in_goal = False

    def flush_hyp() -> None:
        nonlocal current_hyp_names, current_hyp_val_parts
        if current_hyp_names is not None:
            value = " ".join(current_hyp_val_parts)
            for name in current_hyp_names:
                hypotheses[name] = value
            current_hyp_names = None
            current_hyp_val_parts = []

    for line in proof_lines:
        if not line.strip():
            continue
        line_indent = len(line) - len(line.lstrip())
        stripped = line.strip()

        if stripped.startswith("⊢") or stripped.startswith("|-"):
            flush_hyp()
            in_goal = True
            lines.append(f"{pad}{stripped}")
            continue

        if line_indent > base_indent:
            if current_hyp_names is not None:
                current_hyp_val_parts.append(stripped)
            elif in_goal:
                lines.append(f"{pad}{line}")
            continue

        in_goal = False
        flush_hyp()

        if ":" in stripped:
            colon_idx = stripped.index(":")
            name_part = stripped[:colon_idx].strip()
            val_part = stripped[colon_idx + 1 :].strip()
            names = [name for name in name_part.split() if name]
            if names:
                current_hyp_names = names
                current_hyp_val_parts = [val_part] if val_part else []
            else:
                lines.append(f"{pad}{stripped}")
        else:
            lines.append(f"{pad}{stripped}")

    flush_hyp()
    return "\n".join(lines), hypotheses


def proof_state_feedback_lines(
    proof_state: str,
    indent: int = 0,
    saved_hypotheses: dict[str, str] | None = None,
) -> list[str]:
    """Return lines inside a proof-state feedback block.

    The first returned line is always ``-- proof state:`` and the last one is
    ``</feedback> -/``. Empty/terminal states intentionally contain no
    synthetic ``no goals`` line.
    """
    pad = " " * indent
    state, hypotheses = proof_state_block(proof_state, offset=indent)
    saved = saved_hypotheses if saved_hypotheses is not None else {}

    lines = [f"{pad}-- proof state:"]
    for name, value in hypotheses.items():
        if name not in saved:
            lines.append(f"{pad}{name} : {value}")
        elif saved[name] != value:
            lines.append(f"{pad}{name} : {value} (was {saved[name]})")
        saved[name] = value

    if state:
        lines.append(state)
    lines.append(f"{pad}</feedback> -/")
    return lines


def append_proof_state_feedback(
    out_lines: list[str],
    proof_state: str,
    indent: int = 0,
    saved_hypotheses: dict[str, str] | None = None,
) -> None:
    """Append an annotator-compatible proof-state feedback block.

    If the previous output line is already ``</feedback> -/``, it is removed
    so consecutive feedback payloads are merged exactly as the annotation
    script does.
    """
    pad = " " * indent
    if not out_lines or not out_lines[-1].endswith("</feedback> -/"):
        out_lines.append(f"{pad}/- <feedback>")
    else:
        out_lines.pop()
    out_lines.extend(proof_state_feedback_lines(proof_state, indent, saved_hypotheses))


def proof_state_feedback_block(
    proof_state: str,
    indent: int = 0,
    saved_hypotheses: dict[str, str] | None = None,
    trailing_newline: bool = True,
    empty_as_empty: bool = True,
) -> str:
    """Build a standalone proof-state feedback block.

    ``empty_as_empty=True`` is useful for tactic transitions: when Lean reports
    a terminal state, the annotated dataset normally has no following block.
    """
    if empty_as_empty and (not str(proof_state or "").strip() or is_no_goals_state(proof_state)):
        return ""
    lines = [f"{' ' * indent}/- <feedback>"]
    lines.extend(proof_state_feedback_lines(proof_state, indent, saved_hypotheses))
    text = "\n".join(lines)
    return ensure_trailing_newline(text) if trailing_newline else text


def feedback_messages(
    messages: list[dict[str, Any]],
    offset: int = 0,
    include_warnings: bool = False,
) -> tuple[str, bool]:
    """Build annotator-style message lines for a feedback block.

    Returns ``(message_lines, any_errors)``. Warnings are skipped by default to
    match annotate_lean_feedback.py.
    """
    any_errors = any(str(message.get("severity", "")) == "error" for message in messages)
    lines: list[str] = []
    pad = " " * offset

    for message in messages:
        severity = str(message.get("severity", "info"))
        if severity == "warning" and not include_warnings:
            continue
        data_lines = [
            line
            for line in str(message.get("data", "")).splitlines()
            if not line.startswith("note: this linter can be disabled with")
        ]
        if not data_lines:
            continue
        formatted = "\n".join((pad if idx > 0 else "") + line for idx, line in enumerate(data_lines))
        lines.append(f"{pad}-- type: {severity}, msg: {formatted}")

    return "\n".join(lines), any_errors


def message_feedback_block(
    messages: list[dict[str, Any]],
    indent: int = 0,
    trailing_newline: bool = False,
    include_warnings: bool = False,
) -> tuple[str, bool]:
    msg, any_errors = feedback_messages(messages, offset=indent, include_warnings=include_warnings)
    if not msg:
        return "", any_errors
    pad = " " * indent
    block = f"{pad}/- <feedback>\n{msg}\n{pad}</feedback> -/"
    return (ensure_trailing_newline(block) if trailing_newline else block), any_errors


def remove_feedback_and_state_blocks(code: str) -> str:
    """Remove annotations without leaving their indentation on the next line.

    Feedback emitted by the annotator normally occupies one or more complete
    lines.  A plain regex substitution removes the block and its trailing
    newline but leaves the whitespace before the opening marker behind.  That
    whitespace is then joined to the following Lean line and can change its
    indentation.  Remove the complete physical lines for standalone blocks;
    retain surrounding text when a block was genuinely inline.
    """

    def remove_pattern(text: str, pattern: re.Pattern[str]) -> str:
        for match in reversed(list(pattern.finditer(text))):
            start, end = match.span()
            # Some patterns intentionally consume the newline following the
            # closing marker.  Inspect the closing-marker line rather than the
            # next Lean line in that case.
            content_end = end - 1 if end > start and text[end - 1] == "\n" else end
            line_start = text.rfind("\n", 0, start) + 1
            newline = text.find("\n", content_end)
            line_end = len(text) if newline < 0 else newline
            before = text[line_start:start]
            after = text[content_end:line_end]
            if not before.strip() and not after.strip():
                remove_end = len(text) if newline < 0 else newline + 1
                text = text[:line_start] + text[remove_end:]
            else:
                text = text[:start] + text[end:]
        return text

    text = code
    for pattern in (
        FEEDBACK_BLOCK_RE,
        RAW_FEEDBACK_BLOCK_RE,
        UNCLOSED_FEEDBACK_BLOCK_RE,
        PROOF_STATE_BLOCK_RE,
        UNCLOSED_PROOF_STATE_BLOCK_RE,
    ):
        text = remove_pattern(text, pattern)
    return text.rstrip()


def ensure_trailing_newline(text: str) -> str:
    return text if not text or text.endswith("\n") else text + "\n"
