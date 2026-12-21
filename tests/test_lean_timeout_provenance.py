"""Guards for which Lean failures may be priced as a policy timeout.

A candidate-phase wall-clock timeout is attributable to the policy: it chose the
tactic and burned a full LEAN_TIMEOUT of verifier time, so it is scored
-LEAN_TIMEOUT_PENALTY rather than masked out. Everything else -- setup, signature,
feedback-fallback, replay, and plain errors -- is an infrastructure problem and
must stay masked, because penalising it would teach the policy about the verifier's
machines rather than about Lean.

Attribution comes from the TERMINAL attempt's provenance carried on
LeanInfrastructureError, not from a cumulative per-run counter: a counter stays set
once any phase has timed out, so a later failure in a different phase would inherit
the blame.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("verl")
pytest.importorskip("lean_interact")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

_spec = importlib.util.spec_from_file_location(
    "lean_reward_under_test", REPO / "src" / "training" / "grpo" / "lean_reward.py"
)
lean_reward = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lean_reward)

LeanInfrastructureError = lean_reward.LeanInfrastructureError


def _is_penalised(exc, penalty=0.02):
    """Call the PRODUCTION predicate, not a copy of it.

    A duplicated gate here could stay green while _verify drifts, which is exactly
    the failure these tests exist to prevent.
    """
    return penalty > 0.0 and lean_reward.is_policy_attributable_timeout(exc)


def _err(**kwargs):
    kwargs.setdefault("phase", "setup")
    return LeanInfrastructureError(1, kwargs.pop("cause", TimeoutError()), **kwargs)


@pytest.mark.parametrize(
    "name,exc,expected",
    [
        ("candidate typed timeout", _err(phase="candidate", timed_out=True, timed_out_typed=True), True),
        ("candidate soft timeout", _err(phase="candidate", timed_out=True), True),
        ("candidate replay timeout", _err(phase="candidate", timed_out=True, replay_failed=True), False),
        ("setup timeout", _err(phase="setup", timed_out=True, timed_out_typed=True), False),
        ("feedback_fallback timeout", _err(phase="feedback_fallback", timed_out=True), False),
        ("signature timeout", _err(phase="signature", timed_out=True), False),
        ("candidate non-timeout", _err(phase="candidate", cause=RuntimeError("boom")), False),
    ],
)
def test_only_candidate_phase_timeouts_are_priced(name, exc, expected):
    assert _is_penalised(exc) is expected, name


def test_a_plain_exception_is_never_priced():
    assert _is_penalised(RuntimeError("boom")) is False


def test_zero_penalty_disables_the_gate():
    exc = _err(phase="candidate", timed_out=True, timed_out_typed=True)
    assert _is_penalised(exc, penalty=0.0) is False


def test_defaults_are_conservative():
    """An error built without provenance must never be priced."""
    exc = LeanInfrastructureError(1, RuntimeError("boom"))
    assert exc.phase == "setup"
    assert exc.timed_out is False
    assert exc.timed_out_typed is False
    assert exc.replay_failed is False
    assert _is_penalised(exc) is False


# --- the retry loop must describe the TERMINAL attempt, never an earlier one -------------


class _FakePool:
    def __init__(self, sequence):
        self.sequence = list(sequence)
        self.calls = 0

    def run(self, cmd, timeout=None):
        self.calls += 1
        item = self.sequence[min(self.calls - 1, len(self.sequence) - 1)]
        if callable(item):
            item = item()
        if isinstance(item, BaseException):
            raise item
        return item


def _replay_timeout():
    """A replay failure whose chain contains a TimeoutError -- the retryable timeout."""
    err = lean_reward.ReplayMaterializationError("replay stalled")
    err.__cause__ = TimeoutError("slow")
    return err


def _run(sequence, phase="candidate", attempts=3):
    import types

    manager = object.__new__(lean_reward.LeanRewardManager)
    manager.lean_retry_attempts = attempts
    manager.lean_retry_sleep = 0.0
    pool = _FakePool(sequence)
    manager._get_pool = lambda: pool
    manager._run_metrics_local = types.SimpleNamespace(current=lean_reward.LeanRunMetrics())
    with pytest.raises(LeanInfrastructureError) as caught:
        manager._run_with_retries(object(), 1, phase=phase)
    return caught.value, pool


def test_earlier_timeout_does_not_leak_into_a_later_plain_error():
    exc, pool = _run([_replay_timeout, RuntimeError("boom"), RuntimeError("boom")])
    assert pool.calls > 1, "the scenario must actually retry or it proves nothing"
    assert exc.timed_out is False
    assert exc.replay_failed is False
    assert _is_penalised(exc) is False


def test_terminal_replay_timeout_is_described_and_not_priced():
    exc, _ = _run([RuntimeError("boom"), _replay_timeout, _replay_timeout])
    assert exc.timed_out is True and exc.replay_failed is True
    assert _is_penalised(exc) is False, "replay timeouts are ours, not the policy's"


def test_a_candidate_timeout_is_not_retried_and_is_penalised():
    exc, pool = _run([TimeoutError("slow"), RuntimeError("boom"), RuntimeError("boom")])
    assert pool.calls == 1, "retrying a proof-command timeout only doubles the tail"
    assert exc.timed_out is True and exc.timed_out_typed is True
    assert _is_penalised(exc) is True


@pytest.mark.parametrize("phase", ["candidate", "setup", "feedback_fallback", "signature"])
def test_phase_is_carried_onto_the_exception(phase):
    exc, _ = _run([TimeoutError("slow")] * 3, phase=phase)
    assert exc.phase == phase
    assert _is_penalised(exc) is (phase == "candidate")


# --- instrumentation is not an excuse ---------------------------------------------------


def test_instrumented_candidate_timeouts_are_priced_not_masked():
    """Feedback GRPO instruments every candidate, so exempting them disabled the penalty.

    The exemption existed in case tactic-state collection was itself causing the
    timeout. It was measured: 14 candidates that timed out in a live run were
    re-verified with all_tactics=False at the same 60 s budget and 14/14 timed out
    again. Instrumentation caused none of them, so an instrumented candidate timeout
    is the policy's doing and must be priced.
    """
    exc = _err(phase="candidate", timed_out=True, instrumented=True)
    assert _is_penalised(exc, 0.02) is True


@pytest.mark.parametrize("phase", ["setup", "signature", "feedback_fallback"])
def test_infrastructure_phases_are_still_masked_when_instrumented(phase):
    """Removing the exemption must not start pricing our own setup failures."""
    exc = _err(phase=phase, timed_out=True, instrumented=True)
    assert _is_penalised(exc, 0.02) is False


def test_replay_failures_are_still_masked_when_instrumented():
    exc = _err(phase="candidate", timed_out=True, replay_failed=True, instrumented=True)
    assert _is_penalised(exc, 0.02) is False
