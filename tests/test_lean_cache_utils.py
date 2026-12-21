import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from utils.lean_cache_utils import (  # noqa: E402
    canonical_leading_imports,
    canonical_import_header,
    contains_lean_import_command,
    ensure_max_heartbeats,
    evict_one_shot_environment,
    forbidden_proof_construct,
    has_nonleading_lean_import,
    has_lean_declaration,
    lean_declaration_names,
    lean_failure_kind,
    mask_lean_comments,
    mask_lean_comments_and_strings,
    replace_max_heartbeats,
    restore_original_max_heartbeats,
    split_lean_context_and_declaration,
    split_leading_import_block,
    strip_lean_comments,
)


class FakeCache:
    def __init__(self):
        self.removed = []

    def remove(self, env):
        self.removed.append(env)


class LeanCacheUtilsTests(unittest.TestCase):
    def test_split_normalizes_imports_and_preserves_body_line_numbers(self):
        source = (
            "import Mathlib \n"
            "import   Aesop\n"
            "\n"
            "set_option maxHeartbeats 0\n"
            "theorem sample : True := by trivial\n"
        )
        split = split_leading_import_block(source)

        self.assertIsNotNone(split)
        self.assertEqual(split.canonical, "import Mathlib\nimport Aesop")
        self.assertEqual(split.import_line_indices, (0, 1))
        self.assertEqual(split.body.count("\n"), source.count("\n"))
        self.assertNotIn("import", split.body)
        self.assertIn("set_option maxHeartbeats 0", split.body)

    def test_nonleading_import_is_not_treated_as_a_cacheable_header(self):
        self.assertIsNone(
            split_leading_import_block("namespace Demo\nimport Mathlib\nend Demo")
        )

    def test_canonical_import_header(self):
        self.assertEqual(
            canonical_import_header("Mathlib, Aesop"),
            "import Mathlib\nimport Aesop",
        )

    def test_comment_mask_preserves_positions_and_nested_comments(self):
        source = (
            'def literal := "/- not a comment -/"\n'
            "/- outer\n/- inner -/\n-/\n"
            "theorem target : True := by trivial\n"
        )
        masked = mask_lean_comments(source)

        self.assertEqual(len(masked), len(source))
        self.assertEqual(masked.count("\n"), source.count("\n"))
        self.assertIn('"/- not a comment -/"', masked)
        self.assertNotIn("outer", masked)
        self.assertIn("theorem target", masked)

    def test_comment_strip_discards_docstring_width_but_keeps_lines(self):
        short = "import Mathlib\n/-- x -/\ntheorem target : True := by trivial"
        long = "import Mathlib\n/-- a much longer x -/\ntheorem target : True := by trivial"

        self.assertEqual(strip_lean_comments(short), strip_lean_comments(long))

    def test_comment_and_string_mask_avoids_false_security_matches(self):
        source = (
            'def words := "sorry admit axiom unsafe"\n'
            "-- opaque target : False\n"
            "/- constant target : False -/\n"
            "theorem target : True := by trivial"
        )
        masked = mask_lean_comments_and_strings(source)

        self.assertEqual(len(masked), len(source))
        self.assertEqual(masked.count("\n"), source.count("\n"))
        self.assertIsNone(forbidden_proof_construct(source))
        self.assertTrue(has_lean_declaration(source))
        self.assertEqual(lean_declaration_names(source), ("target",))

    def test_forbidden_proof_constructs_match_grpo_safety_contract(self):
        cases = {
            "theorem target : True := by sorry": "contains_sorry",
            "theorem target : True := by admit": "contains_admit",
            "axiom target : False": "contains_axiom",
            "private constant target : False": "contains_constant",
            "opaque target : True := True.intro": "contains_opaque",
            "unsafe theorem target : True := by trivial": "contains_unsafe",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(forbidden_proof_construct(source), expected)

    def test_heartbeat_clamp_skips_comments_and_strings(self):
        source = (
            "set_option maxHeartbeats 0\n"
            "set_option maxHeartbeats 20\n"
            "set_option maxHeartbeats 1_000\n"
            "-- set_option maxHeartbeats 0\n"
            'def text := "set_option maxHeartbeats 0"\n'
            "theorem target : True := by trivial"
        )

        clamped = replace_max_heartbeats(source, 10)

        self.assertEqual(clamped.count("set_option maxHeartbeats 10"), 3)
        self.assertIn("-- set_option maxHeartbeats 0", clamped)
        self.assertIn('"set_option maxHeartbeats 0"', clamped)

    def test_heartbeat_bound_is_inserted_after_imports_when_missing(self):
        source = "import Mathlib\n\nopen Nat\ntheorem target : True := by trivial"

        bounded = ensure_max_heartbeats(source, 1234)

        self.assertEqual(
            bounded,
            "import Mathlib\nset_option maxHeartbeats 1234\n\n"
            "open Nat\ntheorem target : True := by trivial",
        )
        self.assertEqual(ensure_max_heartbeats(bounded, 1234), bounded)

    def test_verifier_heartbeat_edits_can_be_removed_from_rendered_output(self):
        original = "import Mathlib\ntheorem target : True := by trivial"
        bounded = ensure_max_heartbeats(original, 1234)
        self.assertEqual(
            restore_original_max_heartbeats(bounded, original, 1234),
            original,
        )

        original_unlimited = (
            "import Mathlib\nset_option maxHeartbeats 0\n"
            "theorem target : True := by trivial"
        )
        bounded_unlimited = ensure_max_heartbeats(original_unlimited, 1234)
        self.assertEqual(
            restore_original_max_heartbeats(
                bounded_unlimited, original_unlimited, 1234
            ),
            original_unlimited,
        )

    def test_declaration_split_ignores_comments_and_strings(self):
        source = (
            "/- theorem fake : False := by sorry -/\n"
            'def text := "theorem alsoFake : False"\n'
            "theorem target : True := by trivial"
        )
        context, declaration, found = split_lean_context_and_declaration(source)

        self.assertTrue(found)
        self.assertIn("theorem fake", context)
        self.assertIn("theorem alsoFake", context)
        self.assertEqual(declaration, "theorem target : True := by trivial")

    def test_failure_classification_uses_bounded_timeout_and_oom_tokens(self):
        self.assertEqual(lean_failure_kind(TimeoutError("slow")), "timeout")
        self.assertEqual(
            lean_failure_kind(RuntimeError("deadline exceeded")), "timeout"
        )
        self.assertEqual(lean_failure_kind(RuntimeError("worker OOM")), "memory_limit")
        self.assertEqual(
            lean_failure_kind(RuntimeError("zoom room oomph")),
            "infrastructure_error",
        )

    def test_canonical_leading_imports_ignores_comments(self):
        self.assertEqual(
            canonical_leading_imports(
                "/-- generated answer -/\nimport   Mathlib\nimport Aesop"
            ),
            "import Mathlib\nimport Aesop",
        )

    def test_import_detection_catches_nonleading_import_but_ignores_comment(self):
        self.assertTrue(
            contains_lean_import_command("set_option maxRecDepth 1000\nimport Mathlib")
        )
        self.assertFalse(contains_lean_import_command("-- import Mathlib"))
        self.assertTrue(
            has_nonleading_lean_import(
                "import Mathlib\nopen Nat\nimport Aesop\ntheorem t : True := by trivial"
            )
        )
        self.assertFalse(
            has_nonleading_lean_import(
                "import Mathlib\nimport Aesop\nopen Nat\ntheorem t : True := by trivial"
            )
        )

    def test_evicts_only_one_shot_negative_environments(self):
        pool = SimpleNamespace(session_cache=FakeCache())
        self.assertTrue(evict_one_shot_environment(pool, SimpleNamespace(env=-3)))
        self.assertFalse(
            evict_one_shot_environment(
                pool,
                SimpleNamespace(env=-4),
                retained_envs=(-4,),
            )
        )
        self.assertFalse(evict_one_shot_environment(pool, SimpleNamespace(env=2)))
        self.assertEqual(pool.session_cache.removed, [-3])


if __name__ == "__main__":
    unittest.main()
