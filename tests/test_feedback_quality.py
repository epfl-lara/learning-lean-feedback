"""Does the model's PREDICTED compiler feedback match what Lean actually said?

Nothing in the reward answers this: a proof scores 1.0 whether its inline feedback was
accurate or invented, so the run can look healthy while the model gets better at proving
and no better at predicting -- which is the hypothesis the feedback objective is testing.

These metrics are scored, never rewarded. Feeding them into the reward would train the
model to write feedback it can predict rather than proofs it can complete.
"""

import importlib.util
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
_spec = importlib.util.spec_from_file_location(
    "fq_under_test", REPO / "src" / "training" / "grpo" / "lean_feedback_quality.py"
)
fq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fq)

BLOCK = "/- <feedback>\n-- type: error, msg: unknown identifier 'foo'\n</feedback> -/"
OTHER = "/- <feedback>\n-- proof state:\n  h : True\n</feedback> -/"


def _code(*blocks: str) -> str:
    body = ["theorem t : True := by"]
    for b in blocks:
        body += ["  trivial", b]
    return "\n".join(body)


def test_perfect_prediction_scores_one():
    code = _code(BLOCK, OTHER)
    s = fq.feedback_quality(code, code)
    assert s["block_f1"] == pytest.approx(1.0)
    assert s["anchored_block_f1"] == pytest.approx(1.0)
    assert s["token_f1"] == pytest.approx(1.0)
    assert s["block_count_abs_error"] == 0.0
    assert s["error_presence_correct"] == 1.0


def test_whitespace_does_not_decide_a_match():
    """Indentation and wrapping are formatting, not content."""
    gold = _code("/- <feedback>\n-- type: error, msg: boom\n</feedback> -/")
    pred = _code("/- <feedback>   -- type: error,    msg: boom   </feedback> -/")
    assert fq.feedback_quality(pred, gold)["block_f1"] == pytest.approx(1.0)


def test_large_internal_indentation_does_not_block_feedback_scoring():
    """Reproduce the step-25 stall without letting a regression hang pytest.

    The Lean renderer copies tactic indentation into multi-line feedback.
    A long interior whitespace run used to hold the GIL in the content regex,
    preventing even other reward threads' Lean timeouts from being processed.
    """
    script = textwrap.dedent(r'''
        import importlib.util
        import json
        import sys

        spec = importlib.util.spec_from_file_location("fq", sys.argv[1])
        fq = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fq)
        pad = " " * 1_405_696
        code = (
            "theorem t : True := by\n  trivial\n"
            "/- <feedback>\n-- type: error, msg: first line\n"
            + pad + "second line\n" + pad + "</feedback> -/"
        )
        print(json.dumps(fq.feedback_entries(code)))
    ''')
    result = subprocess.run(
        [sys.executable, "-c", script, str(Path(fq.__file__))],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert json.loads(result.stdout) == [{
        "content": "-- type: error, msg: first line second line",
        "anchor": 2,
    }]


@pytest.mark.parametrize("body", ["", " ", "\n\t\n", "  message\n  "])
def test_content_whitespace_is_normalized_after_extraction(body):
    entries = fq.feedback_entries(f"/- <feedback>{body}</feedback> -/")
    assert entries == [{"content": " ".join(body.split()), "anchor": 0}]


def test_right_content_in_the_wrong_place_is_caught_only_by_the_anchored_score():
    """The reason a second block metric exists.

    Both responses contain the same diagnostic, so exact-block F1 is perfect. Only the
    anchored score notices the model attached it to a different tactic.
    """
    gold = "theorem t : True := by\n  trivial\n" + BLOCK + "\n  rfl\n"
    pred = "theorem t : True := by\n  trivial\n  rfl\n" + BLOCK + "\n"
    s = fq.feedback_quality(pred, gold)
    assert s["block_f1"] == pytest.approx(1.0)
    assert s["anchored_block_f1"] < 1.0


def test_over_prediction_lowers_precision_not_recall():
    """Observed live: the model emits ~2x as many blocks as Lean produces."""
    gold = _code(BLOCK)
    pred = _code(BLOCK, OTHER)
    s = fq.feedback_quality(pred, gold)
    assert s["block_recall"] == pytest.approx(1.0)
    assert s["block_precision"] == pytest.approx(0.5)
    assert s["block_count_abs_error"] == 1.0


def test_predicting_no_feedback_for_a_clean_proof_is_a_success():
    """Empty-vs-empty is agreement, not an undefined score."""
    clean = "theorem t : True := by trivial"
    s = fq.feedback_quality(clean, clean)
    assert s["block_f1"] == pytest.approx(1.0)
    assert s["error_presence_correct"] == 1.0


def test_inventing_feedback_for_a_clean_proof_scores_zero():
    s = fq.feedback_quality(_code(BLOCK), "theorem t : True := by trivial")
    assert s["block_f1"] == pytest.approx(0.0)
    assert s["error_presence_correct"] == 0.0, "predicted an error where Lean reported none"


def test_missing_a_real_error_scores_zero():
    s = fq.feedback_quality("theorem t : True := by trivial", _code(BLOCK))
    assert s["block_f1"] == pytest.approx(0.0)
    assert s["error_presence_correct"] == 0.0


def test_token_score_gives_partial_credit_where_exact_match_gives_none():
    """A near-miss on wording should not read the same as a wholly wrong diagnostic."""
    gold = _code("/- <feedback>\n-- type: error, msg: unknown identifier 'foo'\n</feedback> -/")
    near = _code("/- <feedback>\n-- type: error, msg: unknown identifier 'bar'\n</feedback> -/")
    s = fq.feedback_quality(near, gold)
    assert s["block_f1"] == pytest.approx(0.0)
    assert s["token_f1"] > 0.5
    assert s["sequence_similarity"] > 0.5


def test_similarity_is_bounded_on_huge_inputs():
    """The comparison is quadratic and runs on every rollout; it must not blow up."""
    import time
    huge = _code(*["/- <feedback>\n" + "x " * 4000 + "\n</feedback> -/"] * 12)
    start = time.time()
    s = fq.feedback_quality(huge, huge)
    assert time.time() - start < 2.0, "similarity is unbounded on large feedback"
    assert 0.0 <= s["sequence_similarity"] <= 1.0


# --- the invariant verl depends on -----------------------------------------------------


def test_scored_and_unscored_rows_expose_the_same_keys():
    """verl indexes EVERY row by EVERY reward-info key, so the key set must be constant.

    This is not a style point. Emitting feedback_quality_* only on rows that had canonical
    feedback crashed a live run at agent_loop.py:863 with
    `KeyError: 'feedback_quality_block_f1'`, because verl builds one array per key across
    the whole batch: `[info[key] for info in reward_extra_infos]`. One row missing one key
    kills the job. The metric tests below all passed while this was broken -- they exercised
    the scorer in isolation and never the shape of what reaches the trainer.
    """
    scored = fq.feedback_quality(_code(BLOCK), _code(BLOCK))
    assert set(scored) == set(fq.UNSCORED), "scored and unscored key sets diverged"


def test_scored_flag_distinguishes_the_two():
    assert fq.feedback_quality(_code(BLOCK), _code(BLOCK))["scored"] == 1.0
    assert fq.UNSCORED["scored"] == 0.0


def test_unscored_rows_are_recoverable_from_the_mean():
    """mean(metric)/mean(scored) recovers the average over scored rows.

    Unscored rows contribute 0 to both, so the ratio is unbiased. Without the flag the raw
    mean would silently understate every score in proportion to how often feedback was
    collected.
    """
    rows = [fq.feedback_quality(_code(BLOCK), _code(BLOCK)) for _ in range(3)]
    rows += [dict(fq.UNSCORED) for _ in range(2)]
    n = len(rows)
    mean_f1 = sum(r["block_f1"] for r in rows) / n
    mean_scored = sum(r["scored"] for r in rows) / n
    assert mean_scored == pytest.approx(0.6)
    assert mean_f1 / mean_scored == pytest.approx(1.0), "should recover the scored-row mean"
