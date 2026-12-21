"""Lean failure classification, provenance and per-run counters.

Everything here answers one question: when a Lean command does not return a clean
proof, WHOSE fault is it? That matters because the answer decides the reward.

* A candidate-phase wall-clock timeout is the policy's doing -- it chose a tactic
  that could not be checked in the budget, and it burned a full LEAN_TIMEOUT of
  verifier time. It is priced as a small negative reward.
* Everything else -- setup, signature checks, feedback fallback, replay
  materialisation, crashed workers -- is our infrastructure. Those rows are masked
  out of the objective entirely, because penalising them would teach the policy
  about the infrastructure rather than about Lean.

Attribution travels on the exception itself (see LeanInfrastructureError), which
describes the TERMINAL attempt. A cumulative per-run counter cannot do this job: it
stays set once any phase has timed out, so a later failure elsewhere would inherit
the blame.
"""

from dataclasses import dataclass
from typing import Any

from lean_interact.interface import LeanError


def _response_has_errors(response: Any) -> bool:
    if isinstance(response, (Exception, LeanError)):
        return True
    return any(
        str(getattr(message, "severity", "")) == "error"
        for message in (getattr(response, "messages", None) or [])
    )


def _exception_chain_contains(exc: BaseException, expected: type[BaseException]) -> bool:
    """Return whether an exception or its explicit chain has ``expected`` type."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, expected):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


class ReplayMaterializationError(RuntimeError):
    """A retained Lean environment could not be replayed on a restarted worker."""


class LeanCutoffError(RuntimeError):
    """The reward race ended before or during this Lean command; not a verdict."""


class LeanInfrastructureError(RuntimeError):
    """All permitted attempts for one Lean command failed.

    Carries the provenance of the TERMINAL attempt so callers can tell a
    proof-command wall-clock timeout (the policy's own doing -- it chose the
    tactic and burned the verifier) from a replay or setup failure (ours). A
    cumulative per-run counter cannot make that distinction: it stays set once
    any phase has timed out, so a later failure in a different phase would
    inherit the attribution.
    """

    def __init__(
        self,
        attempts: int,
        last_error: BaseException | None,
        *,
        phase: str = "setup",
        timed_out: bool = False,
        timed_out_typed: bool = False,
        replay_failed: bool = False,
        instrumented: bool = False,
    ):
        super().__init__(f"Lean infrastructure failed after {attempts} attempt(s)")
        self.attempts = attempts
        self.last_error = last_error
        self.phase = phase
        # A wall-clock deadline was hit on the terminal attempt.
        self.timed_out = timed_out
        # ...and it arrived as a real TimeoutError rather than being inferred from
        # an error string, which is the stronger signal. Recorded separately so the
        # contamination rate of the weaker one is measurable.
        self.timed_out_typed = timed_out_typed
        self.replay_failed = replay_failed
        # The failing command was carrying our own tactic-state instrumentation
        # (all_tactics=True), which can push a proof that verifies comfortably in
        # seconds past the wall-clock budget. A timeout under instrumentation cannot
        # be attributed to the policy's tactic choice, so it must not be priced.
        self.instrumented = instrumented


def is_policy_attributable_timeout(error: BaseException | None) -> bool:
    """Whether a terminal Lean failure is the POLICY's doing rather than ours.

    True only for a candidate-phase wall-clock timeout that is not a replay
    failure: the policy chose that tactic and burned a full LEAN_TIMEOUT of
    verifier time. Setup, signature, feedback-fallback and replay failures are
    infrastructure, and pricing them would teach the policy about the infrastructure.

    Tactic-state instrumentation is NOT treated as infrastructure here; see the note
    below the return for the measurement behind that.

    Module-level so the reward path and its tests share one definition instead of
    a copy that can drift.
    """
    # NOTE on instrumentation. This predicate used to also require
    # `not error.instrumented`, on the theory that a command collecting tactic states
    # for the feedback loss might time out because of OUR measurement rather than the
    # policy's tactic. Since feedback GRPO sets all_tactics=True on every candidate,
    # that clause made the timeout penalty unreachable and masked 5-14% of rows per
    # step instead of pricing them.
    #
    # It was measured rather than argued: 14 candidates that timed out in a live run
    # were re-verified with all_tactics=False at the same 60 s budget, and 14/14 timed
    # out again. Instrumentation was not the cause in a single case, so the clause was
    # removed. `instrumented` is still recorded on the error for observability, and if
    # a future change makes tactic collection genuinely expensive, re-measure before
    # reinstating the exemption.
    return (
        isinstance(error, LeanInfrastructureError)
        and error.timed_out
        and error.phase == "candidate"
        and not error.replay_failed
    )


@dataclass
class LeanRunMetrics:
    command_attempts: int = 0
    retries: int = 0
    timeouts: int = 0
    candidate_timeouts: int = 0
    feedback_fallback_timeouts: int = 0
    setup_timeouts: int = 0
    replay_timeouts: int = 0
    replay_failures: int = 0

    def record_timeout(self, phase: str, *, replay: bool = False) -> None:
        """Count one timeout event in exactly one causal bucket."""
        self.timeouts += 1
        if replay:
            self.replay_timeouts += 1
        elif phase == "candidate":
            self.candidate_timeouts += 1
        elif phase == "feedback_fallback":
            self.feedback_fallback_timeouts += 1
        else:
            self.setup_timeouts += 1


def _looks_like_infra_error(error: LeanError) -> bool:
    message = (getattr(error, "message", "") or "").lower()
    return any(
        marker in message
        for marker in (
            "timeout",
            "timed out",
            "did not respond",
            "server",
            "connection",
            "broken pipe",
            "killed",
        )
    )


def _looks_like_timeout_error(error: Any) -> bool:
    """Recognize timeout results and wrapped timeout exceptions."""
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, TimeoutError):
            return True
        message = " ".join(
            part
            for part in (
                str(getattr(current, "message", "") or ""),
                str(current),
            )
            if part
        ).lower()
        if any(
            marker in message
            for marker in ("timeout", "timed out", "did not respond")
        ):
            return True
        pending.extend(
            (
                getattr(current, "last_error", None),
                getattr(current, "__cause__", None),
                getattr(current, "__context__", None),
            )
        )
    return False


def _response_is_valid(resp: Any) -> bool:
    if isinstance(resp, (Exception, LeanError)):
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


def _lean_error_kind(value: Any) -> str:
    """Classify a Lean/transport failure for observability, not reward policy."""
    if value is None:
        return ""
    texts = [str(getattr(value, "message", "") or "")]
    messages = getattr(value, "messages", None) or []
    texts.extend(
        " ".join(
            (
                str(getattr(message, "severity", "") or ""),
                str(getattr(message, "data", "") or ""),
            )
        )
        for message in messages
    )
    combined = " ".join(texts).lower()
    if "heartbeat" in combined:
        return "heartbeat_exhausted"
    # A CommandResponse means the command completed, even if its diagnostic text
    # contains the word "timeout". Only transport failures and Lean's error
    # envelope can represent the verifier wall-clock timeout.
    if isinstance(value, (BaseException, LeanError)) and _looks_like_timeout_error(
        value
    ):
        return "wall_timeout"
    if isinstance(value, LeanError):
        return "lean_error"
    if any(str(getattr(message, "severity", "")) == "error" for message in messages):
        return "compiler_error"
    if isinstance(value, Exception):
        return "infrastructure_error"
    return ""


def _build_feedback_payload(resp: Any, timeout: int) -> dict[str, Any]:
    if isinstance(resp, (Exception, LeanError)):
        exception = (
            f"LeanError: {resp.message}"
            if isinstance(resp, LeanError)
            else f"{type(resp).__name__}: {resp}"
        )
        return {
            "valid": None,
            "status": "exception",
            "timeout_seconds": timeout,
            "exception": exception,
            "messages": [],
            "sorries": [],
        }

    messages = getattr(resp, "messages", None) or []
    sorries = getattr(resp, "sorries", None) or []
    packed_msgs = []
    errors = 0
    warnings = 0
    infos = 0
    for message in messages:
        severity = str(getattr(message, "severity", "info"))
        data = str(getattr(message, "data", "")).strip()
        packed_msgs.append({"severity": severity, "data": data})
        if severity == "error":
            errors += 1
        elif severity == "warning":
            warnings += 1
        else:
            infos += 1

    sorries_text = [str(s).strip() for s in sorries if str(s).strip()]
    valid = _response_is_valid(resp)
    return {
        "valid": valid,
        "status": "ok" if valid else "failed",
        "errors": errors,
        "warnings": warnings,
        "infos": infos,
        "sorries": sorries_text,
        "messages": packed_msgs,
    }
