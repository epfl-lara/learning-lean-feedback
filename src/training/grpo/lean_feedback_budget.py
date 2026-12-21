"""Building the canonical feedback annotation, and keeping it bounded.

After Lean has judged a proof, its messages and proof states are spliced back into
the model's own code as /- <feedback> ... </feedback> -/ comments. That annotated
proof is the cross-entropy target for the feedback auxiliary loss, so its size matters.

It needs bounding because Lean is not shy: a single goal state can run to tens of
thousands of characters, and a 2k-token proof has been observed producing a 1.1 MB
annotation. Left alone that blob dominates the CE target and is carried across Ray with
every reward payload.

The clamp only ever shrinks the FEEDBACK, never the Lean code around it, and elides
the middle of an oversized block rather than its tail, so the head and the trailing
compiler error both survive. An elided block keeps its "-- type: error" marker intact:
that exact substring is what marks a block as an error downstream, and losing it would
silently demote the block and discard the diagnostic with it.
"""

import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_SRC_ROOT = str(Path(__file__).resolve().parents[2])
if _SRC_ROOT not in sys.path:
    sys.path.append(_SRC_ROOT)

from utils.feedback_utils import (  # noqa: E402
    FEEDBACK_BLOCK_RE,
    append_proof_state_feedback,
    exception_feedback_block,
    feedback_messages,
)


# Lean can emit a single goal state tens of thousands of characters wide, so a
# 2k-token proof has been observed to produce a 1.1 MB annotated blob. That blob
# is carried through the reward payload and the feedback CE targets. Bound it at
# the source: keep every small block untouched, and elide only the
# middle of the oversized ones so both the head and the trailing Lean error survive.
# Measured on 3,335 real annotated samples, (4000, 16000) touches 5.4% of records.
_FEEDBACK_BODY_RE = re.compile(r"(<feedback>\n?)([\s\S]*?)(</feedback>)", re.MULTILINE)


# Worst-case width of the marker _elide_body() splices in, so the budget can pay
# for it up front instead of overshooting the advertised cap. The marker grows
# with the digit count of the elided size, so this is sized with headroom well
# past any reachable body length (65 chars at 10^16 dropped).
_ELISION_MARKER_OVERHEAD = 80


_ERROR_MARKER = "-- type: error"


def _feedback_budget_env(name: str, default: str) -> int:
    """Read a feedback char budget. 0 disables that half; negative is a config error."""
    value = int(os.environ.get(name, default))
    if value < 0:
        raise ValueError(f"{name} must be >= 0 (0 disables the limit), got {value}")
    if 0 < value < _ELISION_MARKER_OVERHEAD:
        raise ValueError(
            f"{name}={value} is below the elision marker width "
            f"({_ELISION_MARKER_OVERHEAD}); such a cap cannot be honoured. "
            "Use 0 to disable the limit or a value >= the marker width."
        )
    return value


LEAN_FEEDBACK_MAX_BLOCK_CHARS = _feedback_budget_env("LEAN_FEEDBACK_MAX_BLOCK_CHARS", "4000")


LEAN_FEEDBACK_MAX_TOTAL_CHARS = _feedback_budget_env("LEAN_FEEDBACK_MAX_TOTAL_CHARS", "16000")


def _neutralize_comment_delimiters(text: str) -> str:
    """Defuse Lean block-comment delimiters in a fragment we are about to splice.

    Feedback lives inside ``/- ... -/`` and Lean block comments nest, so keeping
    one half of a ``/-``/``-/`` pair while eliding the other would unbalance the
    comment and corrupt the annotated proof. Never observed in 72,268 real
    feedback bodies, but the cost of being certain is one replace. Both
    substitutions are length-preserving, so neutralising can never push a body
    back over the budget that was just computed for it.
    """
    return text.replace("/-", "/ ").replace("-/", " /")


def _elide_body(body: str, keep: int) -> str:
    """Keep ``keep`` characters of ``body``, dropping the middle.

    When the body carries an "-- type: error" marker the retained tail is anchored
    AT that marker, with a length floor, so it always survives intact: _feedback_spans
    classifies a block as an error only if that exact substring is still inside it, and
    a chopped marker silently demotes the block and discards the error message with it.
    """
    error_at = body.rfind(_ERROR_MARKER)
    if error_at >= 0:
        tail_len = max(keep - keep // 2, len(_ERROR_MARKER) + 8)
        tail = body[error_at : error_at + tail_len]
        head = body[: max(keep - tail_len, 0)]
    elif keep <= 0:
        return ""
    else:
        head_len = keep // 2
        tail = body[len(body) - (keep - head_len) :]
        head = body[:head_len]
    return f"{_neutralize_comment_delimiters(head)}\n{_neutralize_comment_delimiters(tail)}"


def _clamp_feedback_blocks(
    text: str,
    max_block_chars: int | None = None,
    max_total_chars: int | None = None,
) -> str:
    """Bound the feedback payload inside an annotated Lean proof.

    ``max_block_chars`` caps the rendered size of any single ``<feedback>`` body
    and ``max_total_chars`` caps their sum; the elision marker is charged against
    both. When the total is over budget a common per-block allowance is found by
    binary search, down to 0 (body replaced by the marker alone). Either limit
    may be 0 to disable that half. Surrounding Lean code is never touched, so the
    proof stays intact and the feedback spans computed afterwards stay valid.

    Best-effort only in one direction: with very many blocks the markers alone
    can exceed ``max_total_chars``. The result is still bounded by
    ``len(blocks) * _ELISION_MARKER_OVERHEAD`` rather than unbounded.
    """
    if max_block_chars is None:
        max_block_chars = LEAN_FEEDBACK_MAX_BLOCK_CHARS
    if max_total_chars is None:
        max_total_chars = LEAN_FEEDBACK_MAX_TOTAL_CHARS
    max_block_chars = max(0, max_block_chars)
    max_total_chars = max(0, max_total_chars)
    if not text or (max_block_chars == 0 and max_total_chars == 0):
        return text

    sizes = [len(match.group(2)) for match in _FEEDBACK_BODY_RE.finditer(text)]
    if not sizes:
        return text

    def rendered(size: int, keep: int) -> int:
        # Upper bound on the rendered size, and deliberately monotone in `keep`:
        # a bare `size if size <= keep else keep + OVERHEAD` dips at keep == size,
        # which breaks the binary search's invariant and makes it discard more
        # feedback than the budget requires.
        return min(size, keep + _ELISION_MARKER_OVERHEAD)

    keep = max(sizes)
    if max_block_chars:
        keep = min(keep, max(0, max_block_chars - _ELISION_MARKER_OVERHEAD))
    if max_total_chars and sum(rendered(size, keep) for size in sizes) > max_total_chars:
        low, high = 0, keep
        while low < high:
            mid = (low + high + 1) // 2
            if sum(rendered(size, mid) for size in sizes) <= max_total_chars:
                low = mid
            else:
                high = mid - 1
        keep = low
    if all(size <= keep + _ELISION_MARKER_OVERHEAD for size in sizes):
        return text

    allowance = keep

    elided = {"blocks": 0, "chars": 0}

    def _shrink(block: "re.Match[str]") -> str:
        """Elide inside one whole /- <feedback> ... </feedback> -/ block."""
        block_text = block.group(0)
        inner = _FEEDBACK_BODY_RE.search(block_text)
        if inner is None:
            return block_text
        body = inner.group(2)
        if len(body) <= allowance + _ELISION_MARKER_OVERHEAD:
            return block_text
        kept = _elide_body(body, allowance)
        elided["blocks"] += 1
        elided["chars"] += len(body) - len(kept)
        return (
            f"{block_text[: inner.start()]}{inner.group(1)}{kept}{inner.group(3)}"
            f"{block_text[inner.end() :]}"
        )

    shrunk = FEEDBACK_BLOCK_RE.sub(_shrink, text)
    if not elided["blocks"]:
        return shrunk
    # ONE summary line for the whole proof, not one per block. A per-block marker cost
    # 6,222 tokens on the worst observed record (1,013 blocks), pushing its target from
    # 28,482 to 34,704 tokens and truncating away the error span it exists to teach.
    # It sits outside every <feedback> block, so it carries CE weight 0.
    return (
        f"{shrunk.rstrip(chr(10))}\n"
        f"-- ... {elided['chars']} chars of Lean feedback elided across "
        f"{elided['blocks']} block(s) ...\n"
    )


def _build_annotated_lean(clean: str, resp: Any) -> str:
    if isinstance(resp, Exception):
        fb = exception_feedback_block(resp)
        return _clamp_feedback_blocks(f"{clean}\n\n{fb}")

    seen_start_lines: set[int] = set()
    tactics_by_line: dict[int, str] = {}
    for tactic in (getattr(resp, "tactics", None) or []):
        start_line = tactic.start_pos.line
        if start_line in seen_start_lines:
            continue
        seen_start_lines.add(start_line)
        tactics_by_line[start_line] = tactic.goals

    messages_by_line: dict[int, list[dict]] = defaultdict(list)
    for message in (getattr(resp, "messages", None) or []):
        severity = str(getattr(message, "severity", "info"))
        data = str(getattr(message, "data", "")).strip()
        end_line = getattr(getattr(message, "end_pos", None), "line", None)
        if end_line is not None:
            messages_by_line[end_line].append({"severity": severity, "data": data})

    saved_hypotheses: dict[str, str] = {}
    cmd_lines = clean.splitlines()
    out_lines: list[str] = []
    for line_num_0, line in enumerate(cmd_lines):
        line_num = line_num_0 + 1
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

    return _clamp_feedback_blocks("\n".join(out_lines))


def _feedback_spans(code: str) -> tuple[list[list[int]], list[list[int]]]:
    feedback_spans: list[list[int]] = []
    error_spans: list[list[int]] = []
    for match in FEEDBACK_BLOCK_RE.finditer(code or ""):
        span = [match.start(), match.end()]
        feedback_spans.append(span)
        if "-- type: error" in match.group(0):
            error_spans.append(span)
    return feedback_spans, error_spans
