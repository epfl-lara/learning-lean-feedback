import json
import os
import re
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from threading import Event, Lock
from time import sleep
from types import SimpleNamespace
from unittest.mock import patch


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from evaluate_prover_lean_verifier import (  # noqa: E402
    LEAN4_DEFAULT_HEADER,
    benchmark_from_raw_outputs,
    contains_import_command,
    evict_one_shot_environment,
    iter_problem_verifications,
    main,
    merge_headers,
    output_model_name,
    prepare_statement_context,
    resolve_problem_header,
    resolve_num_workers,
    verify_problem_candidates,
    write_json_atomic,
)


class FakeSessionCache:
    def __init__(self):
        self.removed = []

    def remove(self, env):
        self.removed.append(env)


class FakePool:
    def __init__(self, response=None, batch_responses=None):
        self.response = response
        self.batch_responses = list(batch_responses or [])
        self.requests = []
        self.batch_requests = []
        self.session_cache = FakeSessionCache()

    def run(self, request, timeout):
        self.requests.append((request, timeout))
        return self.response

    def run_batch(self, requests, timeout_per_cmd, show_progress):
        self.batch_requests.append((list(requests), timeout_per_cmd, show_progress))
        return list(self.batch_responses)

    def close(self):
        return None


def fake_response(env=-7, declaration="theorem sample : True", valid=True):
    return SimpleNamespace(
        env=env,
        declarations=[SimpleNamespace(signature=SimpleNamespace(pp=declaration))],
        lean_code_is_valid=lambda allow_sorry: valid,
        messages=[],
        sorries=[],
    )


def sample_problem(lean_code, **overrides):
    problem = {
        "name": "sample",
        "header": "import Mathlib\nimport Aesop",
        "formal_statement": "theorem sample : True := by sorry",
        "outputs": [{"sample_id": 0, "lean_code": lean_code}],
    }
    problem.update(overrides)
    return problem


class VerifierCacheTests(unittest.TestCase):
    def test_resolve_problem_header_supports_both_raw_schemas(self):
        self.assertEqual(
            resolve_problem_header({"header": "\nimport Direct\n"}),
            "import Direct",
        )
        self.assertEqual(
            resolve_problem_header(
                {"raw_example": {"header": "\nimport FromRawExample\n"}}
            ),
            "import FromRawExample",
        )
        self.assertEqual(resolve_problem_header({}), LEAN4_DEFAULT_HEADER.strip())

    def test_contains_import_command_only_matches_commands(self):
        self.assertTrue(contains_import_command("  import Mathlib\ntheorem t : True"))
        self.assertFalse(contains_import_command("-- import Mathlib\ntheorem t : True"))

    def test_merge_headers_only_deduplicates_imports_and_preserves_body(self):
        merged = merge_headers(
            "import Mathlib\nopen Authoritative",
            (
                "import Mathlib\nimport Aesop\n"
                "  repeat' first | assumption | rfl\n"
                "  repeat' first | assumption | rfl"
            ),
        )

        self.assertEqual(
            merged,
            (
                "import Mathlib\nimport Aesop\nopen Authoritative\n"
                "  repeat' first | assumption | rfl\n"
                "  repeat' first | assumption | rfl"
            ),
        )

    def test_merge_headers_recognizes_imports_after_leading_comments(self):
        merged = merge_headers(
            "import Mathlib\nopen Authoritative",
            (
                "/-- generated module note -/\n"
                "import Mathlib\nimport Aesop\n"
                "theorem sample : True := by trivial"
            ),
        )

        self.assertEqual(
            merged,
            (
                "import Mathlib\nimport Aesop\nopen Authoritative\n"
                "/-- generated module note -/\n"
                "theorem sample : True := by trivial"
            ),
        )

    def test_merge_headers_recognizes_imports_separated_by_comments(self):
        merged = merge_headers(
            "import Mathlib\nimport Aesop\nopen Authoritative",
            (
                "import Mathlib\n-- generated note\nimport Aesop\n"
                "open Nat\ntheorem sample : True := by trivial"
            ),
        )

        self.assertEqual(merged.count("import Mathlib"), 1)
        self.assertEqual(merged.count("import Aesop"), 1)
        self.assertIn("-- generated note", merged)
        self.assertIn("theorem sample : True := by trivial", merged)

    def test_statement_with_header_is_not_prefixed_twice_and_env_is_evicted(self):
        response = SimpleNamespace(
            env=-7,
            declarations=[
                SimpleNamespace(signature=SimpleNamespace(pp="theorem sample : True"))
            ],
        )
        pool = FakePool(response)

        _env, declaration, has_context = prepare_statement_context(
            problem_name="sample",
            statement_label="formal_statement",
            theorem_statement="import Mathlib\n\ntheorem sample : True := by trivial",
            pool=pool,
            timeout_per_cmd=10,
            header="import Mathlib",
        )

        self.assertEqual(declaration, "theorem sample : True")
        self.assertTrue(has_context)
        self.assertEqual(
            pool.requests[0][0].cmd,
            "import Mathlib\nset_option maxHeartbeats 800000\n"
            "theorem sample : True := by trivial",
        )
        self.assertEqual(pool.session_cache.removed, [-7])

    def test_statement_and_candidates_share_authoritative_open_scope(self):
        response = SimpleNamespace(
            env=-8,
            declarations=[
                SimpleNamespace(signature=SimpleNamespace(pp="theorem sample : True"))
            ],
        )
        pool = FakePool(response)

        prepare_statement_context(
            problem_name="sample",
            statement_label="formal_statement",
            theorem_statement=(
                "import Mathlib\nopen CandidateLocal\n\n"
                "theorem sample : True := by trivial"
            ),
            pool=pool,
            timeout_per_cmd=10,
            header="import Mathlib\nopen Authoritative",
        )

        self.assertEqual(
            pool.requests[0][0].cmd,
            "import Mathlib\nset_option maxHeartbeats 800000\n"
            "open Authoritative\nopen CandidateLocal\n"
            "theorem sample : True := by trivial",
        )

    def test_evict_ignores_non_cached_environment_ids(self):
        pool = FakePool()
        evict_one_shot_environment(pool, SimpleNamespace(env=3))
        evict_one_shot_environment(pool, RuntimeError("failed"))
        self.assertEqual(pool.session_cache.removed, [])


class VerifierSafetyTests(unittest.TestCase):
    def test_escape_hatches_are_rejected_before_lean(self):
        for source, expected in {
            "theorem sample : True := by admit": "contains_admit",
            "axiom sample : True": "contains_axiom",
            "constant sample : True": "contains_constant",
            "opaque sample : True := True.intro": "contains_opaque",
            "unsafe theorem sample : True := by trivial": "contains_unsafe",
        }.items():
            with self.subTest(source=source):
                pool = FakePool()
                result = verify_problem_candidates(
                    sample_problem(source),
                    pool,
                    max_attempts=1,
                    batch_size=1,
                )
                self.assertEqual(result["num_precheck_rejected"], 1)
                self.assertEqual(result["precheck_reasons"], {expected: 1})
                self.assertEqual(pool.requests, [])
                self.assertEqual(pool.batch_requests, [])

    def test_changed_candidate_imports_are_rejected_by_default(self):
        candidate = (
            "import Mathlib.Data.Nat.Prime.Basic\ntheorem sample : True := by trivial"
        )
        pool = FakePool()

        result = verify_problem_candidates(
            sample_problem(candidate),
            pool,
            max_attempts=1,
            batch_size=1,
        )

        self.assertEqual(result["precheck_reasons"], {"wrong_import_header": 1})
        self.assertEqual(pool.requests, [])
        self.assertEqual(pool.batch_requests, [])

    def test_authoritative_import_contract_rejects_subset(self):
        candidate = "import Mathlib\ntheorem sample : True := by trivial"
        result = verify_problem_candidates(
            sample_problem(candidate),
            FakePool(),
            max_attempts=1,
            batch_size=1,
        )
        self.assertEqual(result["precheck_reasons"], {"wrong_import_header": 1})

    def test_changed_candidate_imports_can_be_explicitly_allowed(self):
        candidate = (
            "import Mathlib.Data.Nat.Prime.Basic\ntheorem sample : True := by trivial"
        )
        pool = FakePool(
            response=fake_response(-11),
            batch_responses=[fake_response(-12)],
        )

        result = verify_problem_candidates(
            sample_problem(candidate),
            pool,
            max_attempts=1,
            batch_size=1,
            candidate_header_mode="allow",
        )

        self.assertTrue(result["success"])
        request = pool.batch_requests[0][0][0]
        self.assertIn("import Mathlib.Data.Nat.Prime.Basic", request.cmd)
        self.assertEqual(pool.session_cache.removed, [-11, -12])

    def test_comment_declaration_cannot_hide_candidate_imports_from_split(self):
        candidate = (
            "/- theorem fake : False := by sorry -/\n"
            "import Mathlib\nimport Aesop\n"
            "theorem sample : True := by trivial"
        )
        pool = FakePool(
            response=fake_response(-13),
            batch_responses=[fake_response(-14)],
        )

        result = verify_problem_candidates(
            sample_problem(candidate),
            pool,
            max_attempts=1,
            batch_size=1,
        )

        self.assertTrue(result["success"])
        request = pool.batch_requests[0][0][0]
        self.assertEqual(request.cmd.count("import Mathlib\n"), 1)
        self.assertEqual(request.cmd.count("import Aesop\n"), 1)

    def test_invalid_expected_statement_never_compiles_candidate(self):
        pool = FakePool(
            response=SimpleNamespace(env=-21, declarations=[]),
            batch_responses=[fake_response(-22)],
        )

        result = verify_problem_candidates(
            sample_problem("theorem unrelated : True := by trivial"),
            pool,
            max_attempts=1,
            batch_size=1,
        )

        self.assertIsNotNone(result["error"])
        self.assertEqual(pool.batch_requests, [])
        self.assertEqual(result["candidate_results"][0]["status"], "not_run")

    def test_heartbeat_is_clamped_in_verified_source(self):
        candidate = "set_option maxHeartbeats 0\ntheorem sample : True := by trivial"
        pool = FakePool(
            response=fake_response(-31),
            batch_responses=[fake_response(-32)],
        )

        result = verify_problem_candidates(
            sample_problem(
                candidate,
                header="import Mathlib\nset_option maxHeartbeats 0",
            ),
            pool,
            max_attempts=1,
            batch_size=1,
            max_heartbeats=1234,
        )

        self.assertTrue(result["success"])
        self.assertNotIn("maxHeartbeats 0", pool.requests[0][0].cmd)
        request = pool.batch_requests[0][0][0]
        self.assertNotIn("maxHeartbeats 0", request.cmd)
        self.assertIsNone(request.set_options)

    def test_feedback_blocks_are_removed_before_candidate_compilation(self):
        candidate = (
            "theorem sample : True := by\n"
            "  /- <feedback>\n"
            "  -- proof state:\n"
            "  -- axiom unsafe sorry\n"
            "  </feedback> -/\n"
            "  trivial"
        )
        pool = FakePool(
            response=fake_response(-35),
            batch_responses=[fake_response(-36)],
        )

        result = verify_problem_candidates(
            sample_problem(candidate),
            pool,
            max_attempts=1,
            batch_size=1,
        )

        self.assertTrue(result["success"])
        request = pool.batch_requests[0][0][0]
        self.assertNotIn("<feedback>", request.cmd)
        self.assertIn("theorem sample : True := by\n  trivial", request.cmd)
        self.assertGreater(
            result["candidate_results"][0]["raw_source_chars"],
            result["candidate_results"][0]["source_chars"],
        )

    def test_timeout_is_counted_and_attributed(self):
        pool = FakePool(
            response=fake_response(-41),
            batch_responses=[TimeoutError("Lean command timed out")],
        )

        result = verify_problem_candidates(
            sample_problem("theorem sample : True := by trivial"),
            pool,
            max_attempts=1,
            batch_size=1,
        )

        self.assertEqual(result["num_timeouts"], 1)
        self.assertEqual(result["candidate_results"][0]["error_kind"], "timeout")
        self.assertTrue(result["candidate_results"][0]["timed_out"])

    def test_policy_rejections_remain_in_pass_rate_denominator(self):
        problem = sample_problem("theorem sample : True := by trivial")
        problem["outputs"].extend(
            [
                {"sample_id": 1, "lean_code": "axiom sample : True"},
                {"sample_id": 2, "lean_code": "import Mathlib"},
            ]
        )
        pool = FakePool(
            response=fake_response(-45),
            batch_responses=[fake_response(-46)],
        )

        result = verify_problem_candidates(
            problem,
            pool,
            max_attempts=3,
            batch_size=3,
        )

        self.assertEqual(result["num_compiled"], 1)
        self.assertEqual(result["num_verified"], 2)
        self.assertEqual(result["num_passed"], 1)
        self.assertEqual(result["num_wrong_declared"], 1)


class BenchmarkIntegrationTests(unittest.TestCase):
    def test_additive_diagnostics_are_written_end_to_end(self):
        pool = FakePool(
            response=fake_response(-51),
            batch_responses=[fake_response(-52)],
        )
        payload = {
            "model_id": "test/model",
            "max_attempts": 1,
            "num_problems": 1,
            "problems": [sample_problem("theorem sample : True := by trivial")],
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            input_path = Path(tmp_dir) / "raw.json"
            input_path.write_text(json.dumps(payload))
            old_cwd = os.getcwd()
            try:
                os.chdir(tmp_dir)
                with (
                    patch(
                        "evaluate_prover_lean_verifier.TempRequireProject",
                        return_value=object(),
                    ),
                    patch(
                        "evaluate_prover_lean_verifier.LeanREPLConfig",
                        return_value=object(),
                    ),
                    patch(
                        "evaluate_prover_lean_verifier.LeanServerPool",
                        return_value=pool,
                    ),
                ):
                    result = benchmark_from_raw_outputs(
                        str(input_path),
                        lean_version="v4.15.0",
                        num_workers=1,
                        batch_size=1,
                        timeout_per_cmd=10,
                    )
            finally:
                os.chdir(old_cwd)

            self.assertEqual(result["total_verified"], 1)
            self.assertEqual(result["total_compiled"], 1)
            self.assertEqual(result["total_passed"], 1)
            self.assertEqual(result["total_timeouts"], 0)
            self.assertEqual(result["total_precheck_rejected"], 0)
            self.assertEqual(result["max_heartbeats"], 800000)
            per_problem = result["per_problem_results"][0]
            self.assertEqual(per_problem["candidate_results"][0]["status"], "passed")
            output_path = (
                Path(tmp_dir) / "results/test_model_raw_lean_results.json"
            )
            self.assertTrue(output_path.exists())

    def test_result_names_never_contain_local_checkpoint_paths(self):
        self.assertEqual(
            output_model_name("EPFL-LARA/lean-world-model-qwen3-8b-grpo"),
            "EPFL-LARA_lean-world-model-qwen3-8b-grpo",
        )
        self.assertEqual(output_model_name("/ckpts/run 1/global_step_170/"), "global_step_170")
        self.assertEqual(output_model_name("./runs/wm8 final"), "wm8_final")

        pool = FakePool(
            response=fake_response(-61),
            batch_responses=[fake_response(-62)],
        )
        payload = {
            "model_id": "/ckpts/private_run/wm8_step170",
            "max_attempts": 1,
            "num_problems": 1,
            "problems": [sample_problem("theorem sample : True := by trivial")],
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            input_path = Path(tmp_dir) / "raw.json"
            input_path.write_text(json.dumps(payload))
            output_dir = Path(tmp_dir) / "verified"
            with (
                patch(
                    "evaluate_prover_lean_verifier.TempRequireProject",
                    return_value=object(),
                ),
                patch(
                    "evaluate_prover_lean_verifier.LeanREPLConfig",
                    return_value=object(),
                ),
                patch(
                    "evaluate_prover_lean_verifier.LeanServerPool",
                    return_value=pool,
                ),
            ):
                result = benchmark_from_raw_outputs(
                    str(input_path),
                    lean_version="v4.15.0",
                    num_workers=1,
                    batch_size=1,
                    timeout_per_cmd=10,
                    output_dir=str(output_dir),
                )

            self.assertEqual(result["num_correct"], 1)
            self.assertEqual(
                [p.name for p in output_dir.iterdir()],
                ["wm8_step170_raw_lean_results.json"],
            )


class BufferedVerificationTests(unittest.TestCase):
    def test_workers_use_total_candidates_and_respect_limits(self):
        with patch(
            "evaluate_prover_lean_verifier.cpu_affinity_count", return_value=128
        ):
            self.assertEqual(resolve_num_workers(488, None), 128)
            self.assertEqual(resolve_num_workers(488, 128), 128)
            self.assertEqual(resolve_num_workers(3, 128), 3)
            self.assertEqual(resolve_num_workers(3, None), 3)
            self.assertEqual(resolve_num_workers(0, None), 1)
            with self.assertRaises(ValueError):
                resolve_num_workers(488, 0)
        with patch("evaluate_prover_lean_verifier.cpu_affinity_count", return_value=4):
            self.assertEqual(resolve_num_workers(488, None), 4)
        with patch(
            "evaluate_prover_lean_verifier.cpu_affinity_count", return_value=256
        ):
            self.assertEqual(resolve_num_workers(488, None), 128)

    def test_input_path_only_cli_uses_parallel_defaults(self):
        pool = FakePool(
            response=fake_response(-51),
            batch_responses=[fake_response(-52)],
        )
        payload = {
            "model_id": "test/model",
            "max_attempts": 1,
            "num_problems": 8,
            "problems": [
                sample_problem("theorem sample : True := by trivial", name=f"p{i}")
                for i in range(8)
            ],
        }
        with tempfile.TemporaryDirectory() as tmp_dir, ExitStack() as stack:
            input_path = Path(tmp_dir) / "raw.json"
            input_path.write_text(json.dumps(payload))
            stack.callback(os.chdir, os.getcwd())
            os.chdir(tmp_dir)
            for target in ("TempRequireProject", "LeanREPLConfig"):
                stack.enter_context(patch(f"evaluate_prover_lean_verifier.{target}"))
            pool_factory = stack.enter_context(
                patch("evaluate_prover_lean_verifier.LeanServerPool", return_value=pool)
            )
            stack.enter_context(
                patch(
                    "evaluate_prover_lean_verifier.cpu_affinity_count", return_value=4
                )
            )
            stack.enter_context(
                patch.object(sys, "argv", ["verifier", "--input_path", str(input_path)])
            )

            main()

            output_path = Path("results/test_model_raw_lean_results.json")
            result = json.loads(output_path.read_text())
            self.assertEqual(pool_factory.call_args.kwargs["num_workers"], 4)
            self.assertEqual(result["num_workers"], 4)
            self.assertEqual(result["batch_size"], 16)
            self.assertEqual(result["lean_version"], "v4.15.0")
            self.assertEqual(result["timeout_per_cmd"], 180)
            self.assertEqual(result["max_attempts"], 1)
            self.assertEqual(result["num_correct"], 8)
            self.assertEqual(
                [row["index"] for row in result["per_problem_results"]], list(range(8))
            )
            self.assertEqual(json.loads(input_path.read_text()), payload)
            self.assertFalse(Path(str(output_path) + ".partial").exists())

    def test_small_questions_overlap_and_refill_before_a_straggler_finishes(self):
        third_started = Event()
        problems = [
            sample_problem("theorem sample : True := by trivial", name=f"p{i}")
            for i in range(4)
        ]

        def verify(problem, pool, **kwargs):
            if problem["name"] == "p0":
                self.assertTrue(third_started.wait(5), "buffer did not refill")
            elif problem["name"] == "p2":
                third_started.set()
            return {"name": problem["name"]}

        with patch("evaluate_prover_lean_verifier.verify_problem_candidates", verify):
            results = list(
                iter_problem_verifications(
                    problems,
                    FakePool(),
                    num_workers=2,
                    batch_size=2,
                    done_names=set(),
                    max_attempts=1,
                )
            )

        self.assertEqual(sorted(idx for idx, _, _ in results), list(range(4)))
        self.assertEqual(results[0][0], 1)
        for _, problem, result in results:
            self.assertEqual(result, {"name": problem["name"]})

    def test_buffer_is_bounded_for_mixed_candidate_counts(self):
        active_cost = peak_cost = 0
        lock = Lock()
        problems = [
            sample_problem(
                "",
                name=f"p{i}",
                outputs=[{"lean_code": "theorem sample : True := by trivial"}] * count,
            )
            for i, count in enumerate([1, 2, 4, 7, 0, 1, 3])
        ]

        def verify(problem, pool, **kwargs):
            nonlocal active_cost, peak_cost
            cost = min(4, max(1, len(problem["outputs"])))
            with lock:
                active_cost += cost
                peak_cost = max(peak_cost, active_cost)
            sleep(0.01)
            with lock:
                active_cost -= cost
            if problem["name"] == "p5":
                raise RuntimeError("one question failed")
            return problem["name"]

        with patch("evaluate_prover_lean_verifier.verify_problem_candidates", verify):
            results = list(
                iter_problem_verifications(
                    problems + [None],
                    FakePool(),
                    num_workers=4,
                    batch_size=4,
                    done_names={"p2"},
                    max_attempts=7,
                )
            )

        by_index = {idx: result for idx, _, result in results}
        self.assertEqual(set(by_index), {0, 1, 3, 4, 5, 6, 7})
        self.assertLessEqual(peak_cost, 4)
        self.assertEqual(active_cost, 0)
        self.assertEqual(by_index[3], "p3")
        self.assertIsInstance(by_index[5], RuntimeError)
        self.assertIsInstance(by_index[7], TypeError)

    def test_parallel_benchmark_preserves_results_proofs_and_resume(self):
        class RoutingPool(FakePool):
            def run(self, request, timeout):
                self.requests.append((request, timeout))
                if "timeout_tactic" in request.cmd:
                    raise TimeoutError("Lean command timed out")
                declaration = re.search(r"theorem \w+ : True", request.cmd)
                return fake_response(
                    declaration=declaration.group() if declaration else "",
                    valid="fail_tactic" not in request.cmd,
                )

            def run_batch(self, requests, timeout_per_cmd, show_progress):
                self.batch_requests.append(
                    (list(requests), timeout_per_cmd, show_progress)
                )
                results = []
                for request in requests:
                    try:
                        results.append(self.run(request, timeout_per_cmd))
                    except Exception as exc:
                        results.append(exc)
                return results

        def problem(i, tactics):
            return sample_problem(
                "",
                name=f"p{i}",
                formal_statement=f"theorem p{i} : True := by sorry",
                outputs=[
                    {
                        "sample_id": j,
                        "lean_code": f"theorem p{i} : True := by {tactic}",
                        "generated_token_count": 10 * (j + 1),
                    }
                    for j, tactic in enumerate(tactics)
                ],
            )

        problems = [
            problem(0, ["trivial"]),
            problem(1, ["fail_tactic", "trivial"]),
            problem(2, ["timeout_tactic"]),
            problem(3, ["admit"]),
            problem(4, ["trivial"] * 7),
            problem(5, []),
            problem(6, ["trivial"]),
        ]
        problems[6]["formal_statement"] = "no declaration here"
        problems.append(None)
        payload = {
            "model_id": "test/model",
            "max_attempts": 1,
            "num_problems": len(problems),
            "problems": problems,
        }

        with tempfile.TemporaryDirectory() as tmp_dir, ExitStack() as stack:
            input_path = Path(tmp_dir) / "raw.json"
            input_path.write_text(json.dumps(payload))
            previous_cwd = os.getcwd()
            stack.callback(os.chdir, previous_cwd)
            os.chdir(tmp_dir)
            for target in ("TempRequireProject", "LeanREPLConfig"):
                stack.enter_context(
                    patch(
                        f"evaluate_prover_lean_verifier.{target}",
                        return_value=object(),
                    )
                )
            stack.enter_context(
                patch("evaluate_prover_lean_verifier.perf_counter", return_value=0)
            )
            pool_factory = stack.enter_context(
                patch("evaluate_prover_lean_verifier.LeanServerPool")
            )

            sequential_pool = RoutingPool()
            pool_factory.return_value = sequential_pool
            sequential = benchmark_from_raw_outputs(
                str(input_path),
                "v4.15.0",
                num_workers=1,
                batch_size=4,
                save_proofs=True,
            )
            parallel_pool = RoutingPool()
            pool_factory.return_value = parallel_pool
            checkpoint_saved = Event()
            checkpoint_indices = []
            run = parallel_pool.run

            def delayed_first_question(request, timeout):
                if "theorem p0 : True" in request.cmd:
                    self.assertTrue(checkpoint_saved.wait(5))
                return run(request, timeout)

            def save_checkpoint(path, data):
                write_json_atomic(path, data)
                if str(path).endswith(".partial"):
                    indices = [r["index"] for r in data["per_problem_results"]]
                    checkpoint_indices.append(indices)
                    if 1 in indices:
                        checkpoint_saved.set()

            with (
                patch.object(parallel_pool, "run", delayed_first_question),
                patch(
                    "evaluate_prover_lean_verifier.write_json_atomic", save_checkpoint
                ),
            ):
                parallel = benchmark_from_raw_outputs(
                    str(input_path),
                    "v4.15.0",
                    num_workers=4,
                    batch_size=4,
                    save_proofs=True,
                )
            self.assertNotIn(0, checkpoint_indices[0])
            for indices in checkpoint_indices:
                self.assertEqual(indices, sorted(indices))
            self.assertEqual(parallel["num_workers"], 4)
            self.assertEqual(pool_factory.call_args.kwargs["num_workers"], 4)
            self.assertEqual(parallel["num_correct"], 3)
            self.assertEqual(parallel["total_passed"], 9)
            self.assertEqual(parallel["total_timeouts"], 1)
            self.assertEqual(parallel["total_precheck_rejected"], 1)
            self.assertEqual(
                [r["index"] for r in parallel["per_problem_results"]],
                list(range(8)),
            )
            self.assertEqual(
                sorted(len(batch[0]) for batch in parallel_pool.batch_requests),
                [1, 1, 2, 3, 4],
            )
            proof = Path("results/dataset/p1/test_model.lean")
            self.assertEqual(proof.read_text(), problems[1]["outputs"][1]["lean_code"])
            self.assertEqual(json.loads(input_path.read_text()), payload)

            # A partial checkpoint can contain completed questions after a gap.
            partial_rows = [parallel["per_problem_results"][i] for i in (1, 4, 6)]
            partial = Path(
                "results/test_model_raw_lean_results.json.partial"
            )
            partial.write_text(json.dumps({"per_problem_results": partial_rows}))
            resumed_pool = RoutingPool()
            pool_factory.return_value = resumed_pool
            resumed = benchmark_from_raw_outputs(
                str(input_path),
                "v4.15.0",
                num_workers=4,
                batch_size=4,
                resume=True,
            )
            self.assertFalse(partial.exists())
            self.assertEqual(len(resumed_pool.batch_requests), 2)
            self.assertIsNotNone(resumed["per_problem_results"][6]["error"])
            for result in (parallel, resumed):
                self.assertEqual(
                    {
                        k: v
                        for k, v in result.items()
                        if k not in {"timestamp", "num_workers"}
                    },
                    {
                        k: v
                        for k, v in sequential.items()
                        if k not in {"timestamp", "num_workers"}
                    },
                )


if __name__ == "__main__":
    unittest.main()
