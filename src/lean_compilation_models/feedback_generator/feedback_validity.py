"""Turn generated Lean compiler feedback into a binary validity prediction.

The feedback model (EPFL-LARA/lean-feedback-qwen3-4b) copies the input program
and inserts Lean's goal states and messages as ``/- <feedback> ... </feedback> -/``
comments. A generated trace predicts invalid when

* it contains an error marker (``-- type: error``, case-insensitive), or
* it ends with a complete feedback block containing ``-- proof state:`` and only
  whitespace after it, once the end-of-text suffix is removed (a proof state
  with no following source code).

Otherwise it predicts valid. An explicit ``\\lean4_valid{True}`` or
``\\lean4_valid{False}`` tag, if generated, overrides that verdict; when several
appear, the last one is used. Such tags are absent from the training targets.

classify_generated_feedback applies this trace rule. predict_validity adds the
generation limits: a generation stopped at the output-token limit (finish reason
``"length"``) or an input too long to submit (``"prompt_overflow"``) is invalid.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

try:
    from .feedback_utils import FEEDBACK_BLOCK_RE
except ImportError:  # Direct execution from this directory.
    from feedback_utils import FEEDBACK_BLOCK_RE


QWEN_EOF = "<|endoftext|>"
VERDICT_RE = re.compile(r"\\lean4_valid\{(True|False)\}")
TRAILING_VERDICT_RE = re.compile(
    r"\s*\\lean4_valid\{(?:True|False)\}\s*$", re.IGNORECASE
)
ERROR_RE = re.compile(r"--\s*type\s*:\s*error\b", re.IGNORECASE)
PROOF_STATE_RE = re.compile(r"--\s*proof\s+state\s*:", re.IGNORECASE)


@dataclass(frozen=True)
class FeedbackValidity:
    """The verdict and the observable signals used to produce it."""

    is_valid: bool
    method: str
    explicit_verdict_count: int
    feedback_block_count: int
    has_error_feedback: bool
    has_terminal_proof_state: bool
    explicit_verdict_conflicts_with_feedback: bool

    def to_dict(self) -> dict[str, bool | int | str]:
        return asdict(self)


def _without_generation_suffix(text: str) -> str:
    body = str(text or "").rstrip()
    if body.endswith(QWEN_EOF):
        body = body[: -len(QWEN_EOF)].rstrip()
    return TRAILING_VERDICT_RE.sub("", body).rstrip()


def _feedback_signals(text: str) -> tuple[int, bool, bool]:
    """Return block count, error presence, and terminal proof-state presence."""
    body = _without_generation_suffix(text)
    blocks = list(FEEDBACK_BLOCK_RE.finditer(body))
    has_error = ERROR_RE.search(body) is not None
    has_terminal_state = False
    if blocks:
        final_block = blocks[-1]
        has_terminal_state = (
            not body[final_block.end() :].strip()
            and PROOF_STATE_RE.search(final_block.group(0)) is not None
        )
    return len(blocks), has_error, has_terminal_state


def classify_generated_feedback(text: str) -> FeedbackValidity:
    """Classify output from the feedback-generating Qwen validator.

    The last explicit ``\\lean4_valid{True|False}`` tag is authoritative.
    Without one, an error block anywhere or a terminal unfinished proof-state
    block means invalid. Intermediate proof-state blocks are expected and
    harmless. Generation limits are applied by predict_validity.
    """
    value = str(text or "")
    verdicts = VERDICT_RE.findall(value)
    block_count, has_error, has_terminal_state = _feedback_signals(value)
    feedback_predicts_invalid = has_error or has_terminal_state

    if verdicts:
        is_valid = verdicts[-1] == "True"
        method = "explicit_verdict"
        conflict = is_valid == feedback_predicts_invalid
    else:
        is_valid = not feedback_predicts_invalid
        method = "feedback_regex"
        conflict = False

    return FeedbackValidity(
        is_valid=is_valid,
        method=method,
        explicit_verdict_count=len(verdicts),
        feedback_block_count=block_count,
        has_error_feedback=has_error,
        has_terminal_proof_state=has_terminal_state,
        explicit_verdict_conflicts_with_feedback=conflict,
    )


def predict_validity(text: str, *, finish_reason: str) -> bool:
    """Apply the paper's feedback parser and its generation-limit policy.

    Pass the generation backend's finish reason; a length-limited or oversized
    request is invalid even if its partial text has no error marker.
    """
    if finish_reason in {"length", "prompt_overflow"}:
        return False
    return classify_generated_feedback(text).is_valid


__all__ = ["FeedbackValidity", "classify_generated_feedback", "predict_validity"]
