"""HybridCascadeRewardManager: the merge rule, the cutoff, validation isolation and the
evaluator protocol, all with no Lean and no model server behind them.

The contract these pin:

* a row Lean judged keeps Lean's verdict whatever the evaluator said;
* a row Lean could not judge (cut, timed out, our infrastructure) takes the evaluator's
  verdict at the ladder's own 1.0 / 0.0 and COUNTS (valid_reward=True);
* a row that failed the text gates is final before either labeller runs;
* validation batches are never filled and run Lean at the validation budget;
* every row carries the same extra-info key set (verl indexes row N by row 0's keys).
"""

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verl")
pytest.importorskip("lean_interact")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from training.grpo.lean_reward import LeanRewardManager, RewardResult  # noqa: E402
from training.grpo.lean_errors import LeanCutoffError  # noqa: E402
from training.grpo.lean_reward_hybrid import (  # noqa: E402
    VERDICT_STOPS,
    EvalOutcome,
    EvaluatorRequestError,
    HybridCascadeRewardManager,
    feedback_prediction_is_valid,
    gate_probability_from_top_logprobs,
    statement_text_match,
)

QUESTION = "```lean4\nimport Mathlib\n\ntheorem foo (x : Nat) : x = x := by\n  sorry\n```\n"
PROOF = "Here is the proof.\n```lean4\nimport Mathlib\n\ntheorem foo (x : Nat) : x = x := by\n  rfl\n```\n"
NO_CODE = "I could not find a proof.\n"


class _Tokenizer:
    def __init__(self, texts):
        self._texts = texts
        self.eos_token_id = 7

    def decode(self, ids, skip_special_tokens=True):
        return self._texts[int(ids[0])]

    def get_vocab(self):
        return {}

    def encode(self, text, add_special_tokens=False):
        return [0] * max(1, len(text) // 4)


class _Data:
    def __init__(self, items, meta_info=None):
        self._items = items
        self.meta_info = meta_info or {}

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        return self._items[index]


def _item(row: int, uid: str, *, response_length: int = 16):
    responses = torch.zeros(response_length, dtype=torch.long)
    responses[0] = row  # the fake tokenizer decodes row -> text
    responses[3] = 7  # eos at valid_len - 1
    prompt_len = 2
    mask = torch.zeros(prompt_len + response_length, dtype=torch.long)
    mask[: prompt_len + 4] = 1
    return SimpleNamespace(
        batch={"responses": responses, "attention_mask": mask},
        non_tensor_batch={"extra_info": {"uuid": uid, "question": QUESTION}},
    )


def _make_manager(texts, env=None, *, mode="cascade"):
    base = {
        "LEAN_EAGER_INIT": "0",
        "LEAN_EXECUTOR_WORKERS": "8",
        "LEAN_TIMEOUT": "17",
        "LEAN_RETRY_ATTEMPTS": "1",
        "HYBRID_EVAL_MODE": mode,
        "HYBRID_GATE_MODEL_NAME": "/models/gate",
        "HYBRID_FEEDBACK_MODEL_NAME": "/models/feedback",
    }
    base.update(env or {})
    with patch.dict(os.environ, base, clear=True):
        manager = HybridCascadeRewardManager(
            SimpleNamespace(),
            _Tokenizer(texts),
            None,
            reward_router_addresses={"primary": "fb:1", "gate": "gate:1"},
        )
    manager.loop = asyncio.new_event_loop()
    manager._gate_tokenizer = _Tokenizer([])
    manager._feedback_tokenizer = _Tokenizer([])
    manager._gate_label_keys = (("true",), ("false",))
    # run_batch now completes pool bootstrap before inference. These protocol /
    # merge fixtures must never construct a real Lean process.
    manager._get_pool = lambda: SimpleNamespace(cancel=lambda event: 0)
    return manager


def _pin_single_worker_executor(manager):
    """One Lean thread. The manager sizes (and re-validates) the class-level executor from
    LEAN_EXECUTOR_WORKERS / lean_num_workers at first use, after the patched construction
    environment is gone, so both the pool and the manager's own count are pinned."""
    from concurrent.futures import ThreadPoolExecutor

    manager.lean_num_workers = 1
    LeanRewardManager._executor = ThreadPoolExecutor(max_workers=1)
    LeanRewardManager._executor_workers = 1


def _run(manager, coro):
    try:
        return manager.loop.run_until_complete(coro)
    finally:
        pass


class _Base(unittest.TestCase):
    def tearDown(self):
        executor = LeanRewardManager._executor
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        LeanRewardManager._executor = None
        LeanRewardManager._executor_workers = None


class MergeRuleTests(_Base):
    def _batch(self, statuses, verdicts, *, validate=False, texts=None):
        """statuses: Lean status per row; verdicts: evaluator verdict per row (None = error)."""
        texts = texts or [PROOF] * len(statuses)
        manager = _make_manager(texts)
        seen = {}

        def fake_verify(response_str, uid, question):
            seen[uid] = (manager.lean_timeout, manager.lean_retry_attempts)
            status = statuses[int(uid)]
            score = {"verified": 1.0, "lean_timeout": -0.02}.get(status, 0.0)
            valid = status not in {"lean_cutoff", "lean_infra_failed", "problem_context_failed"}
            return RewardResult(score=score, valid_reward=valid, status=status)

        async def fake_evaluate(source):
            idx = source_index[source]
            verdict = verdicts[idx]
            if verdict is None:
                return EvalOutcome(available=False, verdict=False, stage="error", error="boom")
            return EvalOutcome(
                available=True, verdict=verdict, stage="feedback", gate_ran=True,
                gate_prob=0.9, gate_pass=True, latency_s=0.01, gen_tokens=5,
            )

        # sources are identical text per row here, so key the fake by call order
        source_index = {}
        calls = []

        async def evaluate_by_order(source):
            calls.append(source)
            idx = eval_rows[len(calls) - 1]
            verdict = verdicts[idx]
            if verdict is None:
                return EvalOutcome(available=False, verdict=False, stage="error", error="boom")
            return EvalOutcome(
                available=True, verdict=verdict, stage="feedback", gate_ran=True,
                gate_prob=0.9, gate_pass=True, latency_s=0.01, gen_tokens=5,
            )

        eval_rows = [i for i, t in enumerate(texts) if t == PROOF]
        manager._verify = fake_verify
        manager._evaluate = evaluate_by_order
        data = _Data([_item(i, str(i)) for i in range(len(statuses))],
                     meta_info={"validate": validate})
        try:
            outputs = _run(manager, manager.run_batch(data))
        finally:
            manager.loop.close()
        return outputs, seen, calls

    def test_lean_verdict_always_wins_when_definitive(self):
        outputs, _, _ = self._batch(
            ["verified", "invalid_proof", "lean_rejected", "wrong_declaration"],
            [False, True, True, True],
        )
        for out, status, score in zip(outputs, ["verified", "invalid_proof", "lean_rejected", "wrong_declaration"], [1.0, 0.0, 0.0, 0.0]):
            info = out["reward_extra_info"]
            self.assertEqual(info["hybrid_label_source"], "lean")
            self.assertEqual(info["lean_status"], status)
            self.assertEqual(info["lean_status_raw"], status)
            self.assertEqual(info["lean_base_score"], score)
            self.assertEqual(info["hybrid_eval_comparable"], 1.0)
            self.assertEqual(info["hybrid_filled"], 0.0)

    def test_unjudged_rows_take_the_evaluator_verdict_and_count(self):
        outputs, _, _ = self._batch(
            ["lean_cutoff", "lean_timeout", "lean_infra_failed", "lean_cutoff"],
            [True, True, False, False],
        )
        for out, raw, expected_status, score in zip(
            outputs,
            ["lean_cutoff", "lean_timeout", "lean_infra_failed", "lean_cutoff"],
            ["verified", "verified", "invalid_proof", "invalid_proof"],
            [1.0, 1.0, 0.0, 0.0],
        ):
            info = out["reward_extra_info"]
            self.assertEqual(info["hybrid_label_source"], "evaluator")
            self.assertEqual(info["lean_status_raw"], raw)
            self.assertEqual(info["lean_status"], expected_status)
            self.assertEqual(info["lean_verified"], float(expected_status == "verified"))
            self.assertEqual(info["lean_base_score"], score)
            self.assertTrue(info["lean_valid_reward"])
            self.assertEqual(info["hybrid_filled"], 1.0)
            self.assertEqual(info["hybrid_eval_comparable"], 0.0)

    def test_priced_timeouts_stay_priced_when_filling_is_off(self):
        texts = [PROOF]
        manager = _make_manager(texts, {"HYBRID_FILL_TIMEOUTS": "0"})
        manager._verify = lambda r, u, q: RewardResult(score=-0.02, valid_reward=True, status="lean_timeout")

        async def fake_evaluate(source):
            return EvalOutcome(available=True, verdict=True, stage="feedback")

        manager._evaluate = fake_evaluate
        try:
            out = _run(manager, manager.run_batch(_Data([_item(0, "0")])))[0]
        finally:
            manager.loop.close()
        info = out["reward_extra_info"]
        self.assertEqual(info["hybrid_label_source"], "lean_unfilled")
        self.assertEqual(info["lean_status"], "lean_timeout")
        self.assertEqual(info["lean_base_score"], -0.02)

    def test_evaluator_failure_leaves_the_row_to_lean(self):
        outputs, _, _ = self._batch(["lean_cutoff", "lean_infra_failed"], [None, None])
        for out in outputs:
            info = out["reward_extra_info"]
            self.assertEqual(info["hybrid_label_source"], "lean_unfilled")
            self.assertFalse(info["lean_valid_reward"])
            self.assertEqual(info["hybrid_eval_available"], 0.0)
            self.assertEqual(info["hybrid_eval_stage"], "error")

    def test_text_gate_rows_are_final_and_never_evaluated(self):
        outputs, _, calls = self._batch(
            ["verified", "no_lean_code"], [True, True], texts=[PROOF, NO_CODE]
        )
        self.assertEqual(len(calls), 1)
        info = outputs[1]["reward_extra_info"]
        self.assertEqual(info["hybrid_label_source"], "precheck")
        self.assertEqual(info["lean_status"], "no_lean_code")
        self.assertEqual(info["hybrid_eval_ran"], 0.0)

    def test_validation_never_fills_and_uses_the_validation_budget(self):
        outputs, seen, calls = self._batch(
            ["lean_timeout", "lean_cutoff", "verified"], [True, True, False], validate=True
        )
        self.assertEqual({v for v in seen.values()}, {(60, 2)})
        self.assertEqual(len(calls), 3, "the evaluator still audits validation rows")
        for out, raw in zip(outputs, ["lean_timeout", "lean_cutoff", "verified"]):
            info = out["reward_extra_info"]
            self.assertEqual(info["hybrid_label_source"], "lean")
            self.assertEqual(info["lean_status"], raw)
            self.assertEqual(info["hybrid_filled"], 0.0)
            self.assertEqual(info["hybrid_validate"], 1.0)

    def test_every_row_carries_the_same_key_set(self):
        outputs, _, _ = self._batch(
            ["verified", "lean_cutoff", "lean_infra_failed", "no_lean_code"],
            [True, True, None, True],
            texts=[PROOF, PROOF, PROOF, NO_CODE],
        )
        key_sets = {tuple(sorted(o["reward_extra_info"])) for o in outputs}
        self.assertEqual(len(key_sets), 1)
        self.assertIn("hybrid_label_source", key_sets.pop())

    def test_training_budget_is_restored_after_a_validation_batch(self):
        manager = _make_manager([PROOF])
        manager._verify = lambda r, u, q: RewardResult(score=1.0, valid_reward=True, status="verified")

        async def fake_evaluate(source):
            return EvalOutcome(available=True, verdict=True, stage="feedback")

        manager._evaluate = fake_evaluate
        try:
            _run(manager, manager.run_batch(_Data([_item(0, "0")], meta_info={"validate": True})))
        finally:
            manager.loop.close()
        self.assertEqual((manager.lean_timeout, manager.lean_retry_attempts), (17, 1))
        self.assertFalse(manager._lean_cutoff_active())


class CutoffTests(_Base):
    def test_evaluator_failure_still_stops_lean_and_masks_unfinished_rows(self):
        manager = _make_manager([PROOF] * 2)
        _pin_single_worker_executor(manager)
        observed = []

        def verify(response, uid, question):
            observed.append(manager._lean_cutoff_active())
            if manager._cutoff_event.wait(0.2):
                return RewardResult(score=0.0, valid_reward=False, status="lean_cutoff")
            return RewardResult(score=1.0, valid_reward=True, status="verified")

        async def evaluate(source):
            return EvalOutcome(available=False, verdict=False, stage="error")

        manager._verify = verify
        manager._evaluate = evaluate
        try:
            outputs = _run(manager, manager.run_batch(_Data([_item(i, str(i)) for i in range(2)])))
        finally:
            manager.loop.close()
        self.assertTrue(all(not o["reward_extra_info"]["lean_valid_reward"] for o in outputs))
        self.assertTrue(all(o["reward_extra_info"]["hybrid_label_source"] == "lean_unfilled" for o in outputs))
        self.assertGreaterEqual(outputs[0]["reward_extra_info"]["hybrid_lean_cutoff_s"], 0.0)

    def test_cancel_cutoff_returns_without_waiting_for_command_timeout_and_next_batch_is_clean(self):
        manager = _make_manager([PROOF, PROOF])
        _pin_single_worker_executor(manager)
        busy = threading.Event()
        tokens = []

        def verify(response, uid, question):
            if uid == "0":
                return RewardResult(score=1.0, valid_reward=True, status="verified")
            busy.set()
            if manager._cutoff_event.wait(5):
                return RewardResult(score=0.0, valid_reward=False, status="lean_cutoff")
            raise AssertionError("verifier was not interrupted")

        def cancel(event):
            tokens.append(event)
            self.assertTrue(event.is_set())
            return 1

        async def evaluate(source):
            while not busy.is_set():
                await asyncio.sleep(0.001)
            return EvalOutcome(available=True, verdict=False, stage="feedback_only")

        manager._get_pool = lambda: SimpleNamespace(cancel=cancel)
        manager._verify = verify
        manager._evaluate = evaluate
        try:
            started = time.monotonic()
            outputs = _run(manager, manager.run_batch(_Data([_item(0, "0"), _item(1, "1")])))
            self.assertLess(time.monotonic() - started, 2)
            self.assertEqual(outputs[0]["reward_extra_info"]["hybrid_label_source"], "lean")
            self.assertEqual(outputs[1]["reward_extra_info"]["hybrid_label_source"], "evaluator")
            self.assertEqual(outputs[0]["reward_extra_info"]["hybrid_lean_stopped_workers"], 1)
            self.assertLess(outputs[0]["reward_extra_info"]["hybrid_lean_stop_tail_s"], 1)
            self.assertIsNot(manager._cutoff_event, tokens[0])
            self.assertFalse(manager._lean_cutoff_active())
            manager._verify = lambda *args: RewardResult(score=1.0, valid_reward=True, status="verified")
            next_outputs = _run(manager, manager.run_batch(_Data([_item(0, "0")], meta_info={"validate": True})))
            self.assertEqual(next_outputs[0]["reward_extra_info"]["hybrid_label_source"], "lean")
            self.assertEqual(len(tokens), 1, "validation must not cancel a pool")
        finally:
            manager.loop.close()

    def test_running_pool_cancellation_is_not_retried_or_wrapped_as_infrastructure_failure(self):
        manager = _make_manager([PROOF], {"LEAN_RETRY_ATTEMPTS": "2"})
        manager._batch_validate = False
        try:
            with patch.object(manager, "_run_lean_command", side_effect=LeanCutoffError("cut")) as run:
                with self.assertRaises(LeanCutoffError):
                    manager._run_with_retries(None, 30, phase="candidate")
                self.assertEqual(run.call_count, 1)
        finally:
            manager.loop.close()

    def test_aborting_batch_drains_owned_threads_before_clearing_cutoff(self):
        manager = _make_manager([PROOF])
        _pin_single_worker_executor(manager)
        busy, exited = threading.Event(), threading.Event()

        def verify(*args):
            busy.set()
            manager._cutoff_event.wait(5)
            exited.set()
            return RewardResult(score=0.0, valid_reward=False, status="lean_cutoff")

        async def evaluate(source):
            await asyncio.Event().wait()

        async def abort():
            task = asyncio.create_task(manager.run_batch(_Data([_item(0, "0")])))
            while not busy.is_set():
                await asyncio.sleep(0.001)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertTrue(exited.is_set())
            self.assertFalse(manager._lean_cutoff_active())

        manager._verify, manager._evaluate = verify, evaluate
        try:
            _run(manager, asyncio.wait_for(abort(), timeout=2))
        finally:
            manager.loop.close()

    def test_unexpected_verifier_error_does_not_leave_other_threads_running(self):
        manager = _make_manager([PROOF, PROOF])
        _pin_single_worker_executor(manager)
        busy, exited = threading.Event(), threading.Event()

        def verify(response, uid, question):
            if uid == "0":
                raise RuntimeError("unexpected verifier failure")
            busy.set()
            manager._cutoff_event.wait(5)
            exited.set()
            return RewardResult(score=0.0, valid_reward=False, status="lean_cutoff")

        async def evaluate(source):
            while not busy.is_set():
                await asyncio.sleep(0.001)
            return EvalOutcome(available=True, verdict=False, stage="feedback_only")

        manager._verify, manager._evaluate = verify, evaluate
        try:
            with self.assertRaisesRegex(RuntimeError, "unexpected verifier failure"):
                _run(manager, asyncio.wait_for(manager.run_batch(_Data([_item(0, "0"), _item(1, "1")])), timeout=2))
            self.assertTrue(exited.is_set())
            self.assertFalse(manager._lean_cutoff_active())
        finally:
            manager.loop.close()

    def test_setup_and_signature_commands_observe_cutoff_without_poisoning_caches(self):
        from lean_interact import Command

        manager = _make_manager([PROOF])
        manager._cutoff_event.set()
        try:
            with patch.object(manager, "_get_pool", side_effect=AssertionError("must not start Lean")):
                for phase in ("header", "context", "problem", "candidate", "signature"):
                    with self.subTest(phase=phase), self.assertRaises(LeanCutoffError):
                        manager._run_with_retries(Command(cmd="example : True := by trivial"), 34, phase=phase)
                manager.lean_header_cache_mode = "adaptive"
                header = "import CutoffRegressionOnly"
                with self.assertRaises(LeanCutoffError):
                    manager._get_or_build_header(header)
                self.assertNotIn(header, LeanRewardManager._header_failures)
        finally:
            manager.loop.close()

    def test_training_caps_setup_commands_but_validation_keeps_its_budget(self):
        manager = _make_manager([PROOF])
        try:
            with patch.object(LeanRewardManager, "_run_with_retries", return_value=(None, 1)) as run:
                manager._batch_validate = False
                manager._run_with_retries(None, 34, phase="context")
                self.assertEqual(run.call_args.args[1], 17)
                manager._batch_validate = True
                manager._run_with_retries(None, 120, phase="context")
                self.assertEqual(run.call_args.args[1], 120)
        finally:
            manager.loop.close()

    def test_queued_lean_work_is_dropped_once_the_evaluator_is_done(self):
        # One Lean worker: row 0 occupies it while the evaluator finishes, so rows 1 and 2
        # only reach the (fake) verifier after the cutoff and must observe it. The executor
        # is pinned directly: the manager sizes it from the environment at first use, which
        # is after the patched construction environment is gone.
        manager = _make_manager([PROOF] * 3)
        _pin_single_worker_executor(manager)
        observed = {}

        def fake_verify(response_str, uid, question):
            # Sampled at ENTRY, as the real _verify does before it touches Lean: row 0
            # starts before the cutoff and keeps running through it, exactly like an
            # in-flight command that is never interrupted.
            observed[uid] = manager._lean_cutoff_active()
            if uid == "0":
                time.sleep(0.3)
            if observed[uid]:
                return RewardResult(score=0.0, valid_reward=False, status="lean_cutoff")
            return RewardResult(score=1.0, valid_reward=True, status="verified")

        async def fake_evaluate(source):
            await asyncio.sleep(0.05)
            return EvalOutcome(available=True, verdict=False, stage="gate_reject", gate_ran=True, gate_prob=0.1)

        manager._verify = fake_verify
        manager._evaluate = fake_evaluate
        try:
            outputs = _run(manager, manager.run_batch(_Data([_item(i, str(i)) for i in range(3)])))
        finally:
            manager.loop.close()
        self.assertEqual(observed, {"0": False, "1": True, "2": True})
        self.assertEqual(outputs[0]["reward_extra_info"]["hybrid_label_source"], "lean")
        for out in outputs[1:]:
            info = out["reward_extra_info"]
            self.assertEqual(info["lean_status_raw"], "lean_cutoff")
            self.assertEqual(info["hybrid_label_source"], "evaluator")
            self.assertEqual(info["lean_status"], "invalid_proof")
            self.assertEqual(info["hybrid_lean_cutoff"], 1.0)
        self.assertGreater(outputs[0]["reward_extra_info"]["hybrid_lean_cutoff_s"], 0.0)

    def test_cutoff_none_lets_lean_finish(self):
        manager = _make_manager([PROOF] * 2, {"HYBRID_LEAN_CUTOFF": "none"})
        _pin_single_worker_executor(manager)
        observed = {}

        def fake_verify(response_str, uid, question):
            observed[uid] = manager._lean_cutoff_active()
            if uid == "0":
                time.sleep(0.2)
            return RewardResult(score=1.0, valid_reward=True, status="verified")

        async def fake_evaluate(source):
            return EvalOutcome(available=True, verdict=False, stage="gate_reject")

        manager._verify = fake_verify
        manager._evaluate = fake_evaluate
        try:
            outputs = _run(manager, manager.run_batch(_Data([_item(i, str(i)) for i in range(2)])))
        finally:
            manager.loop.close()
        self.assertEqual(observed, {"0": False, "1": False})
        self.assertEqual(outputs[1]["reward_extra_info"]["hybrid_lean_cutoff_s"], -1.0)


class EvaluatorProtocolTests(_Base):
    def _manager_with_server(self, responses, mode="cascade", env=None):
        manager = _make_manager([PROOF], env, mode=mode)
        calls = []

        async def fake_post(address, endpoint, payload):
            calls.append((address, endpoint, payload))
            reply = responses[address]
            if isinstance(reply, Exception):
                raise reply
            return reply

        manager._post_json = fake_post
        return manager, calls

    @staticmethod
    def _gate_reply(p_true_logprob, p_false_logprob):
        return {"choices": [{"logprobs": {"top_logprobs": [{"true": p_true_logprob, "false": p_false_logprob, ",": -9.0}]}}]}

    @staticmethod
    def _feedback_reply(text, finish_reason="stop", tokens=12):
        return {"choices": [{"text": text, "finish_reason": finish_reason}], "usage": {"completion_tokens": tokens}}

    def test_gate_rejects_without_calling_the_feedback_model(self):
        manager, calls = self._manager_with_server({"gate:1": self._gate_reply(-3.0, -0.05)})
        try:
            outcome = _run(manager, manager._evaluate("theorem foo : True := by trivial"))
        finally:
            manager.loop.close()
        self.assertTrue(outcome.available)
        self.assertFalse(outcome.verdict)
        self.assertEqual(outcome.stage, "gate_reject")
        self.assertLess(outcome.gate_prob, 0.5)
        self.assertEqual([c[0] for c in calls], ["gate:1"])
        payload = calls[0][2]
        self.assertEqual(payload["max_tokens"], 1)
        self.assertEqual(payload["endpoint"] if "endpoint" in payload else calls[0][1], "v1/completions")

    def test_gate_pass_then_feedback_decides(self):
        manager, calls = self._manager_with_server({
            "gate:1": self._gate_reply(-0.05, -3.0),
            "fb:1": self._feedback_reply("theorem foo : True := by\n  trivial\n"),
        })
        try:
            outcome = _run(manager, manager._evaluate("theorem foo : True := by trivial"))
        finally:
            manager.loop.close()
        self.assertTrue(outcome.verdict)
        self.assertEqual(outcome.stage, "feedback")
        self.assertEqual([c[0] for c in calls], ["gate:1", "fb:1"])
        fb_payload = calls[1][2]
        self.assertEqual(fb_payload["temperature"], 0.0)
        self.assertEqual(fb_payload["stop"], list(VERDICT_STOPS))
        self.assertTrue(fb_payload["include_stop_str_in_output"])
        self.assertFalse(fb_payload["add_special_tokens"])
        self.assertTrue(fb_payload["prompt"].endswith("\n\n"))

    def test_error_feedback_and_token_cap_are_invalid(self):
        error_trace = "theorem foo : True := by\n  /- <feedback>\n  -- type: error, msg: unknown tactic\n  </feedback> -/\n  bogus\n"
        manager, _ = self._manager_with_server({
            "gate:1": self._gate_reply(-0.05, -3.0), "fb:1": self._feedback_reply(error_trace),
        })
        try:
            self.assertFalse(_run(manager, manager._evaluate("x")).verdict)
        finally:
            manager.loop.close()
        manager, _ = self._manager_with_server({
            "gate:1": self._gate_reply(-0.05, -3.0),
            "fb:1": self._feedback_reply("theorem foo : True := by\n  trivial\n", finish_reason="length"),
        })
        try:
            outcome = _run(manager, manager._evaluate("x"))
        finally:
            manager.loop.close()
        self.assertFalse(outcome.verdict)
        self.assertEqual(outcome.finish_reason, "length")

    def test_server_error_is_unavailable_not_a_verdict(self):
        manager, _ = self._manager_with_server({"gate:1": EvaluatorRequestError("HTTP 500")})
        try:
            outcome = _run(manager, manager._evaluate("x"))
        finally:
            manager.loop.close()
        self.assertFalse(outcome.available)
        self.assertEqual(outcome.stage, "error")
        self.assertIn("HTTP 500", outcome.error)

    def test_feedback_only_and_gate_only_modes(self):
        manager, calls = self._manager_with_server(
            {"fb:1": self._feedback_reply("theorem foo : True := by\n  trivial\n")}, mode="feedback"
        )
        try:
            outcome = _run(manager, manager._evaluate("x"))
        finally:
            manager.loop.close()
        self.assertEqual(outcome.stage, "feedback_only")
        self.assertTrue(outcome.verdict)
        self.assertFalse(outcome.gate_ran)
        self.assertEqual([c[0] for c in calls], ["fb:1"])

        manager, calls = self._manager_with_server({"gate:1": self._gate_reply(-0.05, -3.0)}, mode="gate")
        try:
            outcome = _run(manager, manager._evaluate("x"))
        finally:
            manager.loop.close()
        self.assertEqual(outcome.stage, "gate_only")
        self.assertTrue(outcome.verdict)
        self.assertEqual([c[0] for c in calls], ["gate:1"])

    def test_feedback_mode_works_with_only_the_primary_router(self):
        model = "/models/feedback"
        config = SimpleNamespace(reward=SimpleNamespace(reward_model=SimpleNamespace(model_path=model)))
        tokenizer = _Tokenizer([])
        with patch.dict(os.environ, {"LEAN_EAGER_INIT": "0", "HYBRID_EVAL_MODE": "feedback"}, clear=True):
            manager = HybridCascadeRewardManager(
                config, tokenizer, None,
                reward_router_address="fb:1", reward_model_tokenizer=tokenizer,
            )
        self.assertIsNone(manager.gate_address)
        self.assertEqual(manager.gate_model_name, "")
        self.assertIs(manager._feedback_tokenizer, tokenizer)

        async def post(address, endpoint, payload):
            self.assertEqual(address, "fb:1")
            self.assertEqual(payload["model"], model)
            return self._feedback_reply("theorem foo : True := by trivial")

        manager._post_json = post
        manager.loop = asyncio.new_event_loop()
        try:
            outcome = _run(manager, manager._evaluate("theorem foo : True := by trivial"))
        finally:
            manager.loop.close()
        self.assertTrue(outcome.available)
        self.assertTrue(outcome.verdict)
        self.assertEqual(outcome.stage, "feedback_only")
        self.assertFalse(outcome.gate_ran)

    def test_missing_routers_fail_at_construction(self):
        env = {
            "LEAN_EAGER_INIT": "0", "HYBRID_EVAL_MODE": "cascade",
            "HYBRID_GATE_MODEL_NAME": "/models/gate", "HYBRID_FEEDBACK_MODEL_NAME": "/models/feedback",
        }
        with patch.dict(os.environ, env, clear=True):
            with self.assertRaises(ValueError):
                HybridCascadeRewardManager(SimpleNamespace(), _Tokenizer([]), None,
                                           reward_router_addresses={"primary": "fb:1"})
            with self.assertRaises(ValueError):
                HybridCascadeRewardManager(SimpleNamespace(), _Tokenizer([]), None,
                                           reward_router_address=None,
                                           reward_router_addresses={"gate": "gate:1"})


class PureHelperTests(unittest.TestCase):
    def test_paper_feedback_rule_and_completion_status(self):
        error = "/- <feedback> -- type: error, msg: failed </feedback> -/"
        self.assertFalse(feedback_prediction_is_valid(error + "\nTrue", "stop"))
        self.assertFalse(feedback_prediction_is_valid("-- type: error outside a feedback block", "stop"))
        state = "theorem foo : True := by\n  /- <feedback>\n  -- proof state:\n  ⊢ True\n  </feedback> -/\n"
        self.assertFalse(feedback_prediction_is_valid(state, "stop"))
        self.assertFalse(feedback_prediction_is_valid(state + "<|endoftext|>", "stop"))
        self.assertTrue(feedback_prediction_is_valid(state + "  trivial\n", "stop"))
        self.assertTrue(feedback_prediction_is_valid(error + "\n\\lean4_valid{True}", "stop"))
        self.assertFalse(feedback_prediction_is_valid(
            "theorem foo : True := by trivial\n\\lean4_valid{True}\n\\lean4_valid{False}", "stop"))
        self.assertFalse(feedback_prediction_is_valid("theorem foo : True := by trivial", "length"))
        for text, reason in (("", "stop"), ("some text", ""), ("some text", "abort")):
            with self.assertRaises(EvaluatorRequestError):
                feedback_prediction_is_valid(text, reason)

    def test_gate_probability_reads_both_labels(self):
        prob, both = gate_probability_from_top_logprobs({"true": -0.1, "false": -2.4}, ("true",), ("false",))
        self.assertTrue(both)
        self.assertAlmostEqual(prob, 1 / (1 + 2.718281828 ** (-2.3)), places=6)

    def test_missing_or_nonfinite_gate_labels_are_errors(self):
        for table in ({}, {"true": -0.01, ",": -6.0}, {"true": float("nan"), "false": -2.0}):
            with self.subTest(table=table), self.assertRaises(EvaluatorRequestError):
                gate_probability_from_top_logprobs(table, ("true",), ("false",))

    def test_statement_text_match(self):
        problem = "theorem foo (x : Nat) : x = x := by\n  sorry"
        self.assertEqual(statement_text_match("theorem foo (x:Nat) :\n x = x := by rfl", problem, "foo"), 1)
        self.assertEqual(statement_text_match("theorem foo (x : Nat) : x = 1 := by rfl", problem, "foo"), 0)
        self.assertEqual(statement_text_match("lemma bar : True := by trivial", problem, "foo"), -1)
        self.assertEqual(statement_text_match("theorem foo : True := by trivial", problem, ""), -1)
        problem_with_let = "theorem foo : let x := 1; x = 1 := by rfl"
        self.assertEqual(statement_text_match("theorem foo : let x := 1; True := by trivial", problem_with_let, "foo"), 0)
        self.assertEqual(statement_text_match("theorem foo' : True := by trivial", "theorem foo' : True := by sorry", "foo'"), 1)


class LauncherTests(unittest.TestCase):
    GRPO = REPO / "src" / "training" / "grpo"
    ENV_NAMES = (
        "MODEL_PATH", "QUESTION_FIELD", "FEEDBACK_AUX", "LEAN_FEEDBACK_AUX",
        "FEEDBACK_LOSS_LAMBDA", "THEOREM_STATEMENT_CE_ENABLED", "SFT_REPLAY_ENABLED",
        "HYBRID_EVAL_MODE", "HYBRID_GATE_THRESHOLD", "HYBRID_LEAN_CUTOFF", "HYBRID_LEAN_STOP",
        "HYBRID_FILL_TIMEOUTS", "LEAN_TIMEOUT", "LEAN_RETRY_ATTEMPTS", "LEAN_TIMEOUT_VAL",
        "LEAN_RETRY_ATTEMPTS_VAL", "LEAN_NUM_WORKERS", "LEAN_EAGER_INIT", "LEAN_VERSION",
        "REWARD_NUM_WORKERS", "REWARD_MANAGER_NAME", "REWARD_MANAGER_PATH", "EXPERIMENT_NAME",
        "TRAIN_BATCH_SIZE", "ROLLOUT_N", "TOTAL_EPOCHS", "ACTOR_LR", "LR_WARMUP_STEPS",
        "KL_LOSS_COEF", "ROLLOUT_TOP_P", "DATA_SEED", "ACTOR_PACKING", "MAX_PROMPT_LENGTH",
        "MAX_RESPONSE_LENGTH", "MAX_MODEL_LEN", "LEAN_CONSTRUCTION_PENALTY",
        "LEAN_NO_TERMINATION_PENALTY", "LEAN_TIMEOUT_PENALTY", "LEAN_GIBBERISH_PENALTY",
        "LEAN_GIVE_UP_PENALTY", "HF_DATASET", "HF_DATASET_REVISION", "HF_TRAIN_SPLIT",
        "HF_VAL_SPLIT",
    )

    def _record(self, launcher, env=None, args=()):
        """Run a launcher of a scratch copy of src/training/grpo whose grpo.sh only records
        the environment and arguments it was given: no data, Lean, Ray or model."""
        with tempfile.TemporaryDirectory() as tmp:
            grpo = Path(tmp) / "project" / "src" / "training" / "grpo"
            grpo.mkdir(parents=True)
            for name in ("run_lean_grpo.sh", "run_hybrid_grpo.sh", "run_cascade_only_grpo.sh",
                         "run_hybrid_classifier_grpo.sh"):
                shutil.copy2(self.GRPO / name, grpo / name)
            recorder = grpo / "grpo.sh"
            recorder.write_text(
                f"#!{sys.executable}\nimport json, os, sys\n"
                f"print(json.dumps({{'env': {{k: os.environ.get(k) for k in {self.ENV_NAMES!r}}}, "
                "'args': sys.argv[1:]}))\n"
            )
            recorder.chmod(0o755)
            base = {"PATH": os.environ["PATH"], "CUDA_VISIBLE_DEVICES": "", "MODEL_PATH": "/models/policy"}
            base.update(env or {})
            result = subprocess.run(
                ["bash", str(grpo / launcher), *args],
                env=base, check=True, capture_output=True, text=True, timeout=10,
            )
            recorded = json.loads(result.stdout)
            recorded["grpo"] = str(grpo)
        return recorded

    def test_hybrid_launcher_passes_the_paper_settings_through_the_lean_launcher(self):
        recorded = self._record("run_hybrid_grpo.sh", args=("trainer.val_before_train=False",))
        settings, args = recorded["env"], recorded["args"]
        expected = {
            "MODEL_PATH": "/models/policy", "QUESTION_FIELD": "question",
            "FEEDBACK_AUX": "0", "LEAN_FEEDBACK_AUX": "0", "SFT_REPLAY_ENABLED": "0",
            "FEEDBACK_LOSS_LAMBDA": "0.0", "THEOREM_STATEMENT_CE_ENABLED": "false",
            "HYBRID_EVAL_MODE": "cascade", "HYBRID_GATE_THRESHOLD": "0.5",
            "HYBRID_LEAN_CUTOFF": "evaluator", "HYBRID_LEAN_STOP": "cancel", "HYBRID_FILL_TIMEOUTS": "1",
            "LEAN_TIMEOUT": "60", "LEAN_RETRY_ATTEMPTS": "1", "LEAN_TIMEOUT_VAL": "60",
            "LEAN_RETRY_ATTEMPTS_VAL": "2", "LEAN_NUM_WORKERS": "64", "LEAN_VERSION": "v4.15.0",
            "REWARD_NUM_WORKERS": "1", "REWARD_MANAGER_NAME": "HybridCascadeRewardManager",
            "REWARD_MANAGER_PATH": str(Path(recorded["grpo"]) / "lean_reward_hybrid.py"),
            "EXPERIMENT_NAME": "hybrid-grpo", "TRAIN_BATCH_SIZE": "128", "ROLLOUT_N": "8",
            "TOTAL_EPOCHS": "1", "ACTOR_LR": "3e-6", "LR_WARMUP_STEPS": "25", "KL_LOSS_COEF": "0.01",
            "ROLLOUT_TOP_P": "0.95", "DATA_SEED": "1234", "ACTOR_PACKING": "baseline",
            "MAX_PROMPT_LENGTH": "2048", "MAX_RESPONSE_LENGTH": "30720", "MAX_MODEL_LEN": "32768",
            "LEAN_CONSTRUCTION_PENALTY": "0.1", "LEAN_NO_TERMINATION_PENALTY": "0.15",
            "LEAN_TIMEOUT_PENALTY": "0.02", "LEAN_GIBBERISH_PENALTY": "0.5", "LEAN_GIVE_UP_PENALTY": "0.0",
            "HF_DATASET": "formalmathatepfl/rl_data",
            "HF_DATASET_REVISION": "bf88d7c94c37924ae52dc7dee1fd5791300ba29b",
            "HF_TRAIN_SPLIT": "train_filtered_qwen3_8b", "HF_VAL_SPLIT": "validation",
        }
        self.assertEqual({k: settings[k] for k in expected}, expected)
        for override in (
            "reward.reward_model.model_path=EPFL-LARA/lean-feedback-qwen3-4b",
            "+reward.reward_model.extra_models.gate.model_path=EPFL-LARA/lean-one-token-qwen3-8b",
            "reward.reward_model.routing_policy=round_robin",
            "+reward.reward_model.rollout.engine_kwargs.vllm.speculative_config.method=ngram",
            "actor_rollout_ref.actor.use_dynamic_bsz=False",
            "actor_rollout_ref.rollout.temperature=1.0",
            "actor_rollout_ref.actor.optim.betas=[0.9,0.999]",
            "actor_rollout_ref.actor.optim.weight_decay=0.01",
            "actor_rollout_ref.actor.optim.clip_grad=1.0",
            "actor_rollout_ref.actor.grad_clip=1.0",
            "actor_rollout_ref.actor.optim.lr_scheduler_type=cosine",
            "actor_rollout_ref.actor.optim.min_lr_ratio=0.1",
            "actor_rollout_ref.actor.policy_loss.loss_mode=vanilla",
            "actor_rollout_ref.actor.clip_ratio_low=0.2",
            "actor_rollout_ref.actor.clip_ratio_high=0.2",
            "actor_rollout_ref.actor.ppo_epochs=1",
        ):
            self.assertIn(override, args)
        self.assertEqual(args[-1], "trainer.val_before_train=False")

    def test_every_value_is_overridable_from_the_environment(self):
        settings = self._record("run_hybrid_grpo.sh", env={
            "LEAN_TIMEOUT": "13", "HYBRID_GATE_THRESHOLD": "0.6", "TOTAL_EPOCHS": "2",
            "DATA_SEED": "7", "FEEDBACK_AUX": "1",
        })["env"]
        self.assertEqual(
            [settings[k] for k in ("LEAN_TIMEOUT", "HYBRID_GATE_THRESHOLD", "TOTAL_EPOCHS", "DATA_SEED", "FEEDBACK_AUX")],
            ["13", "0.6", "2", "7", "1"],
        )

    def test_cascade_only_launcher_selects_the_llm_only_manager(self):
        recorded = self._record("run_cascade_only_grpo.sh")
        settings = recorded["env"]
        self.assertEqual(settings["REWARD_MANAGER_NAME"], "LLMOnlyFeedbackRewardManager")
        self.assertEqual(settings["REWARD_MANAGER_PATH"], str(Path(recorded["grpo"]) / "lean_reward_llm_only.py"))
        self.assertEqual(settings["HYBRID_EVAL_MODE"], "cascade")
        self.assertEqual(settings["LEAN_EAGER_INIT"], "0")
        self.assertEqual(settings["LEAN_FEEDBACK_AUX"], "0")
        self.assertEqual(settings["EXPERIMENT_NAME"], "cascade-only-grpo")
        self.assertEqual(settings["TOTAL_EPOCHS"], "1")
        self.assertEqual(settings["LEAN_TIMEOUT_VAL"], "60")
        self.assertIn("+reward.reward_model.extra_models.gate.model_path=EPFL-LARA/lean-one-token-qwen3-8b",
                      recorded["args"])

    def test_classifier_launcher_sets_each_classifier(self):
        for classifier, model, threshold in (
            ("one-token", "EPFL-LARA/lean-one-token-qwen3-8b", "0.86"),
            ("modernbert", "EPFL-LARA/lean-encoder-modernbert-large", "0.5"),
        ):
            with self.subTest(classifier=classifier):
                recorded = self._record("run_hybrid_classifier_grpo.sh", env={"CLASSIFIER": classifier})
                settings, args = recorded["env"], recorded["args"]
                self.assertEqual(settings["REWARD_MANAGER_NAME"], "HybridClassifierRewardManager")
                self.assertEqual(settings["HYBRID_EVAL_MODE"], "gate")
                self.assertEqual(settings["HYBRID_GATE_THRESHOLD"], threshold)
                self.assertEqual(settings["LEAN_TIMEOUT"], "60")
                self.assertEqual(settings["EXPERIMENT_NAME"], f"hybrid-{classifier}-grpo")
                self.assertIn(f"reward.reward_model.model_path={model}", args)
                self.assertIn("reward.reward_model.extra_models={}", args)

    def test_lean_launcher_requires_a_start_checkpoint(self):
        env = {"PATH": os.environ["PATH"], "CUDA_VISIBLE_DEVICES": ""}
        result = subprocess.run(
            ["bash", str(self.GRPO / "run_lean_grpo.sh")],
            env=env, capture_output=True, text=True, timeout=10,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("MODEL_PATH is required", result.stderr)

    def test_print_config_names_the_released_evaluators_without_entering_training(self):
        env = {"PATH": os.environ["PATH"], "CUDA_VISIBLE_DEVICES": ""}
        result = subprocess.run(
            ["bash", str(self.GRPO / "run_hybrid_grpo.sh"), "--print-config"],
            env=env, check=True, capture_output=True, text=True, timeout=10,
        )
        self.assertIn("reward.reward_model.model_path=EPFL-LARA/lean-feedback-qwen3-4b", result.stdout)
        self.assertIn("gate.model_path=EPFL-LARA/lean-one-token-qwen3-8b", result.stdout)
        self.assertIn("routing_policy=round_robin", result.stdout)
        self.assertIn("speculative_config.num_speculative_tokens=8", result.stdout)
        result = subprocess.run(
            ["bash", str(self.GRPO / "run_hybrid_grpo.sh"), "--print-config"],
            env={**env, "HYBRID_NGRAM_SPEC": "0"}, check=True, capture_output=True, text=True, timeout=10,
        )
        self.assertNotIn("speculative_config", result.stdout)

    def test_hybrid_launcher_pins_the_race_budget_and_manager(self):
        text = (self.GRPO / "run_hybrid_grpo.sh").read_text()
        self.assertRegex(text, r"(?m)^export LEAN_TIMEOUT=\$\{LEAN_TIMEOUT:-60\}")
        self.assertRegex(text, r"(?m)^export LEAN_RETRY_ATTEMPTS=\$\{LEAN_RETRY_ATTEMPTS:-1\}")
        self.assertRegex(text, r"(?m)^export LEAN_TIMEOUT_VAL=\$\{LEAN_TIMEOUT_VAL:-60\}")
        self.assertRegex(text, r"(?m)^export REWARD_MANAGER_NAME=\$\{REWARD_MANAGER_NAME:-HybridCascadeRewardManager\}")
        self.assertIn("lean_reward_hybrid.py", text)
        self.assertRegex(text, r'exec "\$\{SCRIPT_DIR\}/run_lean_grpo.sh"')

    def test_hybrid_launchers_never_repeat_a_grpo_sh_key(self):
        grpo = (self.GRPO / "grpo.sh").read_text()
        grpo_keys = set()
        for line in grpo.splitlines():
            stripped = line.strip().rstrip("\\").strip()
            m = re.match(r'^[+~]{0,2}([A-Za-z0-9_.]+)="?\$', stripped)
            if m:
                grpo_keys.add(m.group(1).lstrip("+~"))
        for name in ("run_hybrid_grpo.sh", "run_hybrid_classifier_grpo.sh"):
            with self.subTest(launcher=name):
                launcher = (self.GRPO / name).read_text()
                launcher_keys = {
                    m.group(1).lstrip("+~")
                    for m in re.finditer(r"(?m)^\s*([+~]{0,2}reward\.[A-Za-z0-9_.]+)=", launcher)
                }
                self.assertTrue(launcher_keys, "parser lost the launcher's overrides")
                self.assertFalse(launcher_keys & grpo_keys, launcher_keys & grpo_keys)

    def test_grpo_sh_manager_is_overridable(self):
        grpo = (self.GRPO / "grpo.sh").read_text()
        self.assertRegex(grpo, r"(?m)^REWARD_MANAGER_NAME=\$\{REWARD_MANAGER_NAME:-LeanRewardManager\}")
        self.assertIn('reward.reward_manager.name="${REWARD_MANAGER_NAME}"', grpo)


if __name__ == "__main__":
    unittest.main()
