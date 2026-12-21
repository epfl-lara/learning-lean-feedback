import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("torch")
pytest.importorskip("verl")
pytest.importorskip("lean_interact")

from lean_interact.interface import CommandResponse
from lean_interact.sessioncache import ReplaySessionState


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from training.grpo import lean_reward as reward_module  # noqa: E402
from training.grpo.lean_reward import LeanRewardManager  # noqa: E402


EXPECTED_DECLARATION = "theorem target : True"


class FakeSessionCache:
    def __init__(self):
        self.removed: list[int] = []

    def remove(self, env: int) -> None:
        self.removed.append(env)


class FakePool:
    def __init__(self, results):
        self.results = list(results)
        self.requests = []
        self.timeouts = []
        self.session_cache = FakeSessionCache()

    def run(self, request, timeout=None):
        self.requests.append(request)
        self.timeouts.append(timeout)
        if not self.results:
            raise AssertionError(f"Unexpected Lean request: {request!r}")
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


def fake_response(
    env: int,
    *,
    declaration: str | None = None,
    valid: bool = True,
    tactics=None,
    messages=None,
):
    declarations = (
        [SimpleNamespace(signature=SimpleNamespace(pp=declaration))]
        if declaration is not None
        else []
    )
    return SimpleNamespace(
        env=env,
        declarations=declarations,
        # Mirrors CommandResponse.lean_code_is_valid, which the reward path now calls
        # with end_pos to scope validity to the candidate's own lines.
        lean_code_is_valid=lambda start_pos=None, end_pos=None, allow_sorry=True: valid,
        messages=list(messages or []),
        sorries=[],
        tactics=list(tactics or []),
    )


def make_manager(
    *,
    feedback: bool = False,
    lean_workers: int = 8,
    env_overrides: dict[str, str] | None = None,
):
    env = {
        "LEAN_EAGER_INIT": "0",
        "LEAN_FEEDBACK_AUX": "1" if feedback else "0",
        "LEAN_HEADER_CACHE_MODE": "adaptive",
        "LEAN_NUM_WORKERS": str(lean_workers),
        "LEAN_RETRY_ATTEMPTS": "1",
    }
    env.update(env_overrides or {})
    with patch.dict(os.environ, env, clear=False):
        return LeanRewardManager(SimpleNamespace(), SimpleNamespace(), None)


class LeanRewardCacheTests(unittest.TestCase):
    def setUp(self):
        self._reset_class_state()

    def tearDown(self):
        self._reset_class_state()

    @staticmethod
    def _reset_class_state():
        executor = LeanRewardManager._executor
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        LeanRewardManager._executor = None
        LeanRewardManager._executor_workers = None
        LeanRewardManager._pool = None
        LeanRewardManager._pool_signature = None
        LeanRewardManager._header_cache.clear()
        LeanRewardManager._header_failures.clear()
        LeanRewardManager._materialized_headers.clear()
        LeanRewardManager._context_cache.clear()
        LeanRewardManager._context_failures.clear()
        LeanRewardManager._problem_cache.clear()
        LeanRewardManager._candidate_signature_cache.clear()
        LeanRewardManager._dump_count = 0

    def _install_pool(self, *results):
        pool = FakePool(results)
        LeanRewardManager._pool = pool
        LeanRewardManager._pool_signature = None
        return pool

    def test_manager_defaults_to_safe_incremental_without_explicit_cache(self):
        with patch.dict(os.environ, {"LEAN_EAGER_INIT": "0"}, clear=True):
            manager = LeanRewardManager(SimpleNamespace(), SimpleNamespace(), None)

        self.assertEqual(manager.lean_header_cache_mode, "off")
        self.assertTrue(manager.lean_incremental_optimization)
        self.assertFalse(manager.lean_warm_primary_header)
        self.assertFalse(manager.lean_parallel_elaboration)

    def test_primary_header_warmup_primes_workers_without_session_cache(self):
        class Worker:
            def __init__(self, env):
                self.env = env
                self.calls = []

            def run(self, command, **kwargs):
                self.calls.append((command, kwargs))
                return fake_response(self.env)

        manager = make_manager(
            env_overrides={
                "LEAN_HEADER_CACHE_MODE": "off",
                "LEAN_WARM_PRIMARY_HEADER": "1",
            }
        )
        workers = [Worker(1), Worker(2), Worker(3)]
        replay_cache = reward_module.TimedReplaySessionCache(
            replay_timeout=9,
            warmup_command=manager.lean_primary_header,
            warmup_timeout=manager.lean_timeout * 2,
        )
        pool = SimpleNamespace(_workers=workers, session_cache=replay_cache)

        manager._warm_primary_header_on_all_workers(pool, replay_cache)

        self.assertEqual(pool._primary_header_warmup["attempts"], 3)
        self.assertEqual(pool._primary_header_warmup["successes"], 3)
        self.assertEqual(pool._primary_header_warmup["failures"], 0)
        self.assertEqual(pool._primary_header_warmup["initial_attempts"], 3)
        self.assertEqual(pool._primary_header_warmup["restart_attempts"], 0)
        for worker in workers:
            self.assertEqual(len(worker.calls), 1)
            command, kwargs = worker.calls[0]
            self.assertEqual(command.cmd, "import Mathlib\nimport Aesop")
            self.assertEqual(kwargs["timeout"], manager.lean_timeout * 2)
            self.assertFalse(kwargs["add_to_session_cache"])

    def test_restarted_worker_is_warmed_without_retaining_environment(self):
        class Server:
            def __init__(self):
                self.calls = []

            def run(self, command, **kwargs):
                self.calls.append((command, kwargs))
                return fake_response(7)

            def is_alive(self):
                return True

        cache = reward_module.TimedReplaySessionCache(
            replay_timeout=9,
            warmup_command="import Mathlib\nimport Aesop",
            warmup_timeout=17,
        )
        server = Server()

        cache.reload(server, timeout_per_state=9)

        self.assertEqual(cache.warmup_stats["restart_attempts"], 1)
        self.assertEqual(cache.warmup_stats["restart_successes"], 1)
        self.assertEqual(cache.warmup_stats["restart_failures"], 0)
        command, kwargs = server.calls[0]
        self.assertEqual(command.cmd, "import Mathlib\nimport Aesop")
        self.assertEqual(kwargs["timeout"], 17)
        self.assertFalse(kwargs["add_to_session_cache"])

    def test_failed_restart_warmup_falls_back_to_live_fresh_worker(self):
        class Server:
            def __init__(self):
                self.alive = False
                self.starts = 0

            def run(self, command, **kwargs):
                del command, kwargs
                raise TimeoutError("warm-up timed out and killed worker")

            def is_alive(self):
                return self.alive

            def start(self):
                self.starts += 1
                self.alive = True

        cache = reward_module.TimedReplaySessionCache(
            replay_timeout=9,
            warmup_command="import Mathlib",
            warmup_timeout=17,
        )
        server = Server()

        cache.reload(server, timeout_per_state=9)

        self.assertEqual(cache.warmup_stats["restart_failures"], 1)
        self.assertEqual(server.starts, 1)
        self.assertTrue(server.is_alive())

    def test_primary_header_warmup_requires_incrementality(self):
        with (
            patch.dict(
                os.environ,
                {
                    "LEAN_EAGER_INIT": "0",
                    "LEAN_INCREMENTAL_OPTIMIZATION": "0",
                    "LEAN_WARM_PRIMARY_HEADER": "1",
                },
                clear=True,
            ),
            self.assertRaisesRegex(ValueError, "requires"),
        ):
            LeanRewardManager(SimpleNamespace(), SimpleNamespace(), None)

    def test_primary_header_warmup_rejects_adaptive_header_cache(self):
        with (
            patch.dict(
                os.environ,
                {
                    "LEAN_EAGER_INIT": "0",
                    "LEAN_HEADER_CACHE_MODE": "adaptive",
                    "LEAN_WARM_PRIMARY_HEADER": "1",
                },
                clear=True,
            ),
            self.assertRaisesRegex(ValueError, "already materializes"),
        ):
            LeanRewardManager(SimpleNamespace(), SimpleNamespace(), None)

    def test_failed_initial_warmup_restarts_dead_worker_immediately(self):
        class Worker:
            def __init__(self):
                self.alive = False
                self.starts = 0

            def run(self, command, **kwargs):
                del command, kwargs
                raise TimeoutError("initial warm-up timed out")

            def is_alive(self):
                return self.alive

            def start(self):
                self.starts += 1
                self.alive = True

        manager = make_manager(
            env_overrides={
                "LEAN_HEADER_CACHE_MODE": "off",
                "LEAN_WARM_PRIMARY_HEADER": "1",
            }
        )
        worker = Worker()
        replay_cache = reward_module.TimedReplaySessionCache(
            replay_timeout=9,
            warmup_command=manager.lean_primary_header,
            warmup_timeout=17,
        )
        pool = SimpleNamespace(_workers=[worker], session_cache=replay_cache)

        manager._warm_primary_header_on_all_workers(pool, replay_cache)

        self.assertEqual(replay_cache.warmup_stats["initial_failures"], 1)
        self.assertEqual(worker.starts, 1)
        self.assertTrue(worker.is_alive())

    def test_lean_error_kind_distinguishes_wall_and_heartbeat_limits(self):
        heartbeat = CommandResponse.model_validate(
            {
                "env": 1,
                "messages": [
                    {
                        "pos": {"line": 1, "column": 1},
                        "severity": "error",
                        "data": (
                            "(deterministic) timeout at `whnf`, maximum number "
                            "of heartbeats (800000) has been reached"
                        ),
                    }
                ],
            }
        )
        compile_error = CommandResponse.model_validate(
            {
                "env": 2,
                "messages": [
                    {
                        "pos": {"line": 1, "column": 1},
                        "severity": "error",
                        "data": "unknown identifier 'timeout'",
                    }
                ],
            }
        )

        self.assertEqual(
            reward_module._lean_error_kind(TimeoutError("worker timed out")),
            "wall_timeout",
        )
        self.assertEqual(
            reward_module._lean_error_kind(heartbeat),
            "heartbeat_exhausted",
        )
        self.assertEqual(
            reward_module._lean_error_kind(compile_error),
            "compiler_error",
        )

    def test_lazy_replay_materialization_has_a_hard_timeout(self):
        cache = reward_module.TimedReplaySessionCache(replay_timeout=9)
        cache._cache[-1] = ReplaySessionState(
            session_id=-1,
            is_proof_state=False,
            request=reward_module.Command(cmd="import Mathlib"),
        )
        class FakeServer:
            pass

        server = FakeServer()

        with (
            patch.object(
                cache,
                "_materialize_state",
                side_effect=TimeoutError("wedged replay"),
            ) as materialize,
            self.assertRaises(reward_module.ReplayMaterializationError),
        ):
            cache.get_repl_id(-1, server)

        self.assertEqual(materialize.call_args.kwargs["timeout"], 9)

    def test_exact_context_environment_is_shared_across_distinct_problems(self):
        manager = make_manager()
        pool = self._install_pool(
            fake_response(-1),
            fake_response(-2),
            fake_response(-3, declaration="theorem first : True"),
            fake_response(-4, declaration="theorem second : True"),
        )
        shared_context = (
            "import Mathlib\n"
            "import Aesop\n\n"
            "set_option maxHeartbeats 0\n"
            "open Nat\n"
        )
        first_source = shared_context + "theorem first : True := by sorry"
        second_source = shared_context + "theorem second : True := by sorry"

        first = manager._get_or_build_problem("first", first_source)
        second = manager._get_or_build_problem("second", second_source)
        first_again = manager._get_or_build_problem("first", first_source)

        self.assertEqual(first.context.env, -2)
        self.assertEqual(second.context.env, -2)
        self.assertFalse(first.context_cache_hit)
        self.assertTrue(second.context_cache_hit)
        self.assertTrue(first_again.cache_hit)
        self.assertEqual(len(pool.requests), 4)
        self.assertEqual(
            [request.env for request in pool.requests],
            [None, -1, -2, -2],
        )
        self.assertEqual(pool.requests[0].cmd, "import Mathlib\nimport Aesop")
        self.assertNotIn("import Mathlib", pool.requests[1].cmd)
        self.assertIn("set_option maxHeartbeats 800000", pool.requests[1].cmd)
        self.assertEqual(set(LeanRewardManager._header_cache.values()), {-1})
        self.assertEqual(set(LeanRewardManager._context_cache.values()), {-2})
        self.assertEqual(pool.session_cache.removed, [-3, -4])
        self.assertEqual(pool.results, [])

    def test_transient_context_failure_is_suppressed_then_retried_after_ttl(self):
        manager = make_manager()
        pool = self._install_pool(
            fake_response(-1),
            RuntimeError("temporary worker restart"),
            fake_response(-2),
        )
        context = (
            "import Mathlib\n"
            "import Aesop\n\n"
            "set_option maxHeartbeats 0\n"
            "open Nat\n"
        )

        failed = manager._get_or_build_context(context)
        suppressed = manager._get_or_build_context(context)
        for key in LeanRewardManager._context_failures:
            LeanRewardManager._context_failures[key] = 0
        recovered = manager._get_or_build_context(context)

        self.assertIsNone(failed.env)
        self.assertIsNone(suppressed.env)
        self.assertEqual(recovered.env, -2)
        self.assertFalse(recovered.cache_hit)
        self.assertEqual(len(pool.requests), 3)
        self.assertEqual(pool.requests[1].env, -1)
        self.assertEqual(pool.requests[2].env, -1)
        self.assertEqual(set(LeanRewardManager._header_cache.values()), {-1})
        self.assertEqual(set(LeanRewardManager._context_cache.values()), {-2})
        self.assertEqual(pool.results, [])

    def test_context_cache_cap_falls_back_without_creating_more_states(self):
        manager = make_manager(
            env_overrides={"LEAN_MAX_CONTEXT_CACHE_ENTRIES": "1"}
        )
        pool = self._install_pool(fake_response(-1), fake_response(-2))
        first = "import Mathlib\nimport Aesop\nopen Nat"
        second = "import Mathlib\nimport Aesop\nopen Real"

        first_lookup = manager._get_or_build_context(first)
        second_lookup = manager._get_or_build_context(second)

        self.assertEqual(first_lookup.env, -2)
        self.assertIsNone(second_lookup.env)
        self.assertEqual(len(LeanRewardManager._context_cache), 1)
        self.assertEqual(len(pool.requests), 2)

    def test_header_cache_cap_falls_back_without_retaining_more_states(self):
        manager = make_manager(
            env_overrides={"LEAN_MAX_HEADER_CACHE_ENTRIES": "1"}
        )
        pool = self._install_pool(fake_response(-1))

        first_lookup = manager._get_or_build_header("import Mathlib")
        second_lookup = manager._get_or_build_header("import Aesop")

        self.assertEqual(first_lookup.env, -1)
        self.assertIsNone(second_lookup.env)
        self.assertEqual(len(LeanRewardManager._header_cache), 1)
        self.assertEqual(len(pool.requests), 1)

    def test_helper_sorry_uses_full_candidate_fallback_without_retaining_it(self):
        manager = make_manager()
        pool = self._install_pool(
            fake_response(-11, declaration=EXPECTED_DECLARATION),
            fake_response(-12),
            fake_response(-13, declaration=EXPECTED_DECLARATION),
        )
        question = (
            "```lean4\n"
            "import Mathlib\n"
            "import Aesop\n\n"
            "def helper : True := by sorry\n\n"
            "theorem target : True := by exact helper\n"
            "```"
        )
        candidate = (
            "```lean4\n"
            "import Mathlib\n"
            "import Aesop\n\n"
            "def helper : True := by trivial\n\n"
            "theorem target : True := by exact helper\n"
            "```"
        )

        reward = manager._verify(candidate, "helper-problem", question)

        self.assertEqual(reward.status, "verified")
        self.assertEqual(reward.score, 1.0)
        self.assertIsNone(next(iter(LeanRewardManager._problem_cache.values())).env)
        self.assertEqual(LeanRewardManager._context_cache, {})
        self.assertEqual(len(pool.requests), 3)
        self.assertIsNone(pool.requests[0].env)
        self.assertIn("def helper : True := by sorry", pool.requests[0].cmd)
        self.assertEqual(pool.requests[1].cmd, "import Mathlib\nimport Aesop")
        self.assertEqual(pool.requests[2].env, -12)
        self.assertNotIn("import Mathlib", pool.requests[2].cmd)
        self.assertIn("def helper : True := by trivial", pool.requests[2].cmd)
        self.assertEqual(set(LeanRewardManager._header_cache.values()), {-12})
        self.assertEqual(pool.session_cache.removed, [-11, -13])
        self.assertEqual(pool.results, [])

    def test_changed_authoritative_context_is_rejected_before_candidate_run(self):
        manager = make_manager()
        pool = self._install_pool(
            fake_response(-51),
            fake_response(-52),
            fake_response(-53, declaration=EXPECTED_DECLARATION),
        )
        question = (
            "```lean4\n"
            "import Mathlib\n"
            "import Aesop\n\n"
            "set_option maxHeartbeats 0\n"
            "theorem target : True := by sorry\n"
            "```"
        )
        candidate = question.replace("import Aesop", "import Aensop").replace(
            "by sorry", "by trivial"
        )

        reward = manager._verify(candidate, "changed-context", question)

        self.assertEqual(reward.status, "wrong_context")
        self.assertEqual(reward.score, 0.0)
        self.assertEqual(len(pool.requests), 3)
        self.assertEqual(pool.session_cache.removed, [-53])
        self.assertEqual(pool.results, [])

    def test_problem_owned_helper_omission_reuses_expected_context(self):
        manager = make_manager()
        pool = self._install_pool(
            fake_response(-81),
            fake_response(-82),
            fake_response(-83, declaration=EXPECTED_DECLARATION),
            fake_response(-84, declaration=EXPECTED_DECLARATION),
        )
        question = (
            "```lean4\n"
            "import Mathlib\nimport Aesop\n\n"
            "open Nat\n"
            "def helper : True := by trivial\n\n"
            "theorem target : True := by sorry\n"
            "```"
        )
        candidate = (
            "```lean4\n"
            "import Mathlib\nimport Aesop\n\n"
            "open Nat\n\n"
            "theorem target : True := by exact helper\n"
            "```"
        )

        reward = manager._verify(candidate, "omitted-problem-helper", question)

        self.assertEqual(reward.status, "verified")
        self.assertEqual(pool.requests[-1].env, -82)
        self.assertNotIn("def helper", pool.requests[-1].cmd)

    def test_signature_check_environment_is_one_shot_and_result_is_cached(self):
        manager = make_manager()
        pool = self._install_pool(
            fake_response(-31, declaration=EXPECTED_DECLARATION),
        )
        candidate = "theorem target : True := by trivial"

        self.assertTrue(
            manager._candidate_statement_matches_expected(
                candidate,
                -30,
                EXPECTED_DECLARATION,
                "shared-context",
            )
        )
        self.assertTrue(
            manager._candidate_statement_matches_expected(
                candidate,
                -30,
                EXPECTED_DECLARATION,
                "shared-context",
            )
        )

        self.assertEqual(len(pool.requests), 1)
        self.assertEqual(pool.requests[0].env, -30)
        self.assertTrue(pool.requests[0].declarations)
        self.assertEqual(pool.session_cache.removed, [-31])
        self.assertEqual(pool.results, [])

    def test_signature_cache_is_scoped_to_the_actual_environment(self):
        manager = make_manager()
        pool = self._install_pool(
            fake_response(-31, declaration=EXPECTED_DECLARATION),
            fake_response(-32),
        )
        candidate = "theorem target : True := by trivial"

        self.assertTrue(
            manager._candidate_statement_matches_expected(
                candidate, -30, EXPECTED_DECLARATION, "shared-context"
            )
        )
        self.assertFalse(
            manager._candidate_statement_matches_expected(
                candidate, -40, EXPECTED_DECLARATION, "shared-context"
            )
        )

        self.assertEqual([request.env for request in pool.requests], [-30, -40])

    def test_signature_fallback_preserves_candidate_owned_scope(self):
        manager = make_manager()
        pool = self._install_pool(
            fake_response(-31, declaration=EXPECTED_DECLARATION),
        )
        candidate = (
            "import Mathlib\nopen CandidateLocal\n\n"
            "theorem target : True := by trivial"
        )

        self.assertTrue(
            manager._candidate_statement_matches_expected(
                candidate,
                -30,
                EXPECTED_DECLARATION,
                "shared-context",
                use_candidate_context=True,
            )
        )

        self.assertEqual(pool.requests[0].env, -30)
        self.assertIn("open CandidateLocal", pool.requests[0].cmd)
        self.assertNotIn("import Mathlib", pool.requests[0].cmd)

    def test_feedback_is_fused_into_candidate_declaration_run(self):
        manager = make_manager(feedback=True)
        tactic = SimpleNamespace(
            start_pos=SimpleNamespace(line=1),
            goals="case intro\n\u22a2 True",
        )
        pool = self._install_pool(
            fake_response(-21),
            fake_response(-22, declaration=EXPECTED_DECLARATION),
            fake_response(
                -23,
                declaration=EXPECTED_DECLARATION,
                tactics=[tactic],
            ),
        )
        question = (
            "```lean4\n"
            "import Mathlib\n"
            "import Aesop\n\n"
            "theorem target : True := by sorry\n"
            "```"
        )
        candidate = (
            "```lean4\n"
            "import Mathlib\n"
            "import Aesop\n\n"
            "theorem target : True := by trivial\n"
            "```"
        )

        reward = manager._verify(candidate, "feedback-problem", question)

        self.assertEqual(reward.status, "verified")
        self.assertEqual(len(pool.requests), 3)
        candidate_request = pool.requests[-1]
        self.assertTrue(candidate_request.declarations)
        self.assertTrue(candidate_request.all_tactics)
        self.assertEqual(candidate_request.env, -21)
        self.assertNotIn("import Mathlib", candidate_request.cmd)
        self.assertEqual(reward.canonical_feedback_status, "ok")
        self.assertTrue(reward.has_canonical_feedback)
        self.assertTrue(reward.feedback_spans)
        self.assertIn("/- <feedback>", reward.canonical_annotated_code)
        self.assertEqual(pool.session_cache.removed, [-22, -23])
        self.assertEqual(pool.results, [])

    def test_feedback_timeout_retries_correctness_without_all_tactics(self):
        manager = make_manager(
            feedback=True,
            env_overrides={"LEAN_FEEDBACK_FALLBACK_ON_TIMEOUT": "1"},
        )
        pool = self._install_pool(
            fake_response(-41),
            fake_response(-42, declaration=EXPECTED_DECLARATION),
            RuntimeError("all-tactics timeout"),
            fake_response(-43, declaration=EXPECTED_DECLARATION),
        )
        question = (
            "```lean4\n"
            "import Mathlib\n"
            "import Aesop\n\n"
            "theorem target : True := by sorry\n"
            "```"
        )
        candidate = question.replace("by sorry", "by trivial")

        reward = manager._verify(candidate, "feedback-timeout", question)

        self.assertEqual(reward.status, "verified")
        self.assertEqual(reward.score, 1.0)
        self.assertFalse(reward.has_canonical_feedback)
        self.assertEqual(
            reward.canonical_feedback_status,
            "infra_failed:RuntimeError",
        )
        self.assertEqual(len(pool.requests), 4)
        self.assertTrue(pool.requests[-2].all_tactics)
        self.assertFalse(pool.requests[-1].all_tactics)
        self.assertEqual(pool.timeouts[-2:], [60, 5])
        self.assertEqual(pool.session_cache.removed, [-42, -43])
        self.assertEqual(pool.results, [])

    def test_feedback_proof_timeout_uses_bounded_correctness_fallback(self):
        manager = make_manager(
            feedback=True,
            env_overrides={
                "LEAN_FEEDBACK_FALLBACK_TIMEOUT": "17",
                "LEAN_FEEDBACK_FALLBACK_ON_TIMEOUT": "1",
            },
        )
        pool = self._install_pool(
            fake_response(-61),
            fake_response(-62, declaration=EXPECTED_DECLARATION),
            TimeoutError("all-tactics timeout"),
            fake_response(-63, declaration=EXPECTED_DECLARATION),
        )
        question = (
            "```lean4\nimport Mathlib\nimport Aesop\n\n"
            "theorem target : True := by sorry\n```"
        )

        reward = manager._verify(
            question.replace("by sorry", "by trivial"),
            "bounded-feedback-timeout",
            question,
        )

        self.assertEqual(reward.status, "verified")
        self.assertTrue(reward.feedback_fallback)
        self.assertEqual(reward.lean_timeouts, 1)
        self.assertEqual(reward.lean_candidate_timeouts, 1)
        self.assertEqual(reward.lean_feedback_fallback_timeouts, 0)
        self.assertEqual(reward.lean_setup_timeouts, 0)
        self.assertEqual(reward.lean_replay_timeouts, 0)
        self.assertEqual(pool.timeouts[-2:], [60, 17])

    def test_feedback_proof_timeout_can_skip_unproductive_fallback(self):
        # Timeouts unpriced (LEAN_TIMEOUT_PENALTY=0), so the row is dropped as an
        # infrastructure failure instead of scored as a policy timeout.
        manager = make_manager(
            feedback=True,
            env_overrides={
                "LEAN_FEEDBACK_FALLBACK_ON_TIMEOUT": "0",
                "LEAN_TIMEOUT_PENALTY": "0",
            },
        )
        pool = self._install_pool(
            fake_response(-81),
            fake_response(-82, declaration=EXPECTED_DECLARATION),
            TimeoutError("all-tactics timeout"),
            fake_response(-83, declaration=EXPECTED_DECLARATION),
        )
        question = (
            "```lean4\nimport Mathlib\nimport Aesop\n\n"
            "theorem target : True := by sorry\n```"
        )

        reward = manager._verify(
            question.replace("by sorry", "by trivial"),
            "no-feedback-timeout-fallback",
            question,
        )

        self.assertEqual(reward.status, "lean_infra_failed")
        self.assertFalse(reward.feedback_fallback)
        self.assertEqual(reward.lean_timeouts, 1)
        self.assertEqual(reward.lean_candidate_timeouts, 1)
        self.assertEqual(reward.lean_feedback_fallback_timeouts, 0)
        self.assertEqual(len(pool.requests), 3)
        self.assertEqual(pool.timeouts[-1], 60)
        self.assertEqual(len(pool.results), 1)

    def test_direct_proof_timeout_is_not_retried(self):
        manager = make_manager(env_overrides={"LEAN_RETRY_ATTEMPTS": "2"})
        pool = self._install_pool(
            TimeoutError("deterministic proof timeout"),
            fake_response(-72),
        )

        with self.assertRaises(reward_module.LeanInfrastructureError) as caught:
            manager._run_with_retries(
                reward_module.Command(cmd="theorem t : True := by trivial"),
                timeout=11,
            )

        self.assertEqual(caught.exception.attempts, 1)
        self.assertEqual(len(pool.requests), 1)
        self.assertEqual(len(pool.results), 1)

    def test_problem_and_signature_caches_are_bounded(self):
        manager = make_manager(
            env_overrides={
                "LEAN_MAX_PROBLEM_CACHE_ENTRIES": "2",
                "LEAN_MAX_SIGNATURE_CACHE_ENTRIES": "2",
            }
        )
        for index in range(3):
            manager._cache_problem(
                str(index),
                reward_module.ProblemContext(None, f"theorem t{index} : True", None),
            )
            manager._cache_candidate_signature(str(index), True)

        self.assertEqual(list(LeanRewardManager._problem_cache), ["1", "2"])
        self.assertEqual(
            list(LeanRewardManager._candidate_signature_cache), ["1", "2"]
        )

    def test_transient_problem_failure_is_shared_then_expires(self):
        manager = make_manager(env_overrides={"LEAN_CACHE_FAILURE_TTL": "60"})
        pool = self._install_pool(TimeoutError("problem elaboration timeout"))
        statement = "theorem target : True := by sorry"

        first = manager._get_or_build_problem("failed-problem", statement)
        second = manager._get_or_build_problem("failed-problem", statement)

        self.assertIsNone(first.context.theorem_decl)
        self.assertFalse(first.cache_hit)
        self.assertIsNone(second.context.theorem_decl)
        self.assertTrue(second.cache_hit)
        self.assertEqual(len(pool.requests), 1)
        self.assertGreater(second.context.transient_failure_until_s, 0)

    def test_concurrent_rollouts_share_one_transient_problem_failure(self):
        manager = make_manager(env_overrides={"LEAN_CACHE_FAILURE_TTL": "60"})
        pool = self._install_pool(TimeoutError("problem elaboration timeout"))
        statement = "theorem target : True := by sorry"

        with ThreadPoolExecutor(max_workers=16) as executor:
            lookups = list(
                executor.map(
                    lambda _: manager._get_or_build_problem(
                        "shared-failed-problem", statement
                    ),
                    range(64),
                )
            )

        self.assertTrue(all(item.context.theorem_decl is None for item in lookups))
        self.assertEqual(len(pool.requests), 1)

    def test_dedicated_executor_matches_pool_capacity_but_respects_affinity(self):
        manager = make_manager(lean_workers=64)

        with (
            patch.dict(os.environ, {"LEAN_EXECUTOR_WORKERS": "64"}, clear=False),
            patch.object(reward_module, "_cpu_affinity_count", return_value=12),
        ):
            executor = manager._get_executor()
            again = manager._get_executor()

        self.assertIs(executor, again)
        self.assertEqual(executor._max_workers, 12)
        self.assertEqual(LeanRewardManager._executor_workers, 12)


if __name__ == "__main__":
    unittest.main()


class AxiomProbeTests(unittest.TestCase):
    """The `#print axioms` probe must ride along without disturbing anything else.

    It is appended to the command that was going to be sent regardless, so it costs no
    extra Lean call and cannot invalidate a cached environment -- cache keys derive from
    the PROBLEM context, never from model output. What it does change is the shape of the
    command, so the reported line bound has to keep the probe's own output from being
    read as a diagnostic about the proof.
    """

    def _build(self, code, name="tgt"):
        manager = make_manager()
        context = reward_module.ProblemContext(None, None, name)
        return manager._candidate_command(code, code, context)

    def test_probe_is_appended_and_the_line_bound_excludes_it(self):
        code = "theorem tgt : True := by\n  trivial"
        cmd, _, _, _, _, proof_end_line = self._build(code)
        self.assertTrue(cmd.cmd.endswith("\n#print axioms tgt"))
        self.assertEqual(proof_end_line, 2, "bound must be the last line the model wrote")
        # everything up to the bound is exactly the candidate's own code
        self.assertEqual("\n".join(cmd.cmd.split("\n")[:proof_end_line]), code)

    def test_no_probe_without_a_target_name(self):
        """Nothing to ask about, so the command is left exactly as it was."""
        code = "theorem tgt : True := by trivial"
        cmd, _, _, _, _, proof_end_line = self._build(code, name=None)
        self.assertEqual(cmd.cmd, code)
        self.assertIsNone(proof_end_line, "no bound means the validity check stays unscoped")

    def test_the_annotation_target_never_carries_the_probe(self):
        """The annotated code is a cross-entropy target; a probe line would be trained on."""
        code = "theorem tgt : True := by trivial"
        cmd, annotation_code, _, _, _, _ = self._build(code)
        self.assertIn("#print axioms", cmd.cmd)
        self.assertNotIn("#print axioms", annotation_code)
