from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from functools import partial
from pathlib import Path

import pytest

from feedback_quality import feedback_entries, feedback_quality
from feedback_validity import classify_generated_feedback, predict_validity
from predict_feedback_validity import format_source, output_token_budget


ERROR_BLOCK = """/- <feedback>
-- type: error, msg: unsolved goals
</feedback> -/"""

STATE_BLOCK = """/- <feedback>
-- proof state:
x : Nat
⊢ x = x
</feedback> -/"""


def test_explicit_true_is_authoritative_and_reports_feedback_conflict() -> None:
    result = classify_generated_feedback(ERROR_BLOCK + "\n\\lean4_valid{True}")
    assert result.is_valid is True
    assert result.method == "explicit_verdict"
    assert result.explicit_verdict_conflicts_with_feedback is True


def test_last_of_several_validity_tags_wins() -> None:
    clean = "theorem t : True := by\n  trivial\n"
    last_true = classify_generated_feedback(clean + "\\lean4_valid{False}\n\\lean4_valid{True}")
    last_false = classify_generated_feedback(clean + "\\lean4_valid{True}\n\\lean4_valid{False}")
    assert (last_true.is_valid, last_true.explicit_verdict_count) == (True, 2)
    assert (last_false.is_valid, last_false.explicit_verdict_count) == (False, 2)
    assert last_false.explicit_verdict_conflicts_with_feedback is True


def test_error_feedback_is_invalid_without_explicit_verdict() -> None:
    result = classify_generated_feedback(ERROR_BLOCK)
    assert result.is_valid is False
    assert result.has_error_feedback is True


def test_only_terminal_proof_state_is_invalid() -> None:
    terminal = classify_generated_feedback(STATE_BLOCK + "<|endoftext|>")
    intermediate = classify_generated_feedback(STATE_BLOCK + "\nexact rfl")
    assert terminal.is_valid is False
    assert terminal.has_terminal_proof_state is True
    assert intermediate.is_valid is True
    assert intermediate.has_terminal_proof_state is False


def test_terminal_proof_state_before_eos_is_invalid() -> None:
    program = "theorem t (x : Nat) : x = x := by\n"
    indented_state = "\n".join("  " + line for line in STATE_BLOCK.splitlines())
    stopped = classify_generated_feedback(program + indented_state + "\n  <|endoftext|>")
    finished = classify_generated_feedback(program + indented_state + "\n  rfl<|endoftext|>")
    assert stopped.is_valid is False
    assert stopped.has_terminal_proof_state is True
    assert finished.is_valid is True
    assert finished.has_terminal_proof_state is False


def test_clean_output_is_valid() -> None:
    result = classify_generated_feedback("theorem example : True := by trivial")
    assert result.is_valid is True
    assert result.method == "feedback_regex"


def test_output_limit_and_overlength_inputs_are_invalid() -> None:
    clean = "theorem t : True := by\n  trivial"
    assert predict_validity(clean, finish_reason="stop") is True
    assert predict_validity(clean, finish_reason="length") is False
    assert predict_validity(clean + "\n\\lean4_valid{True}", finish_reason="length") is False
    assert predict_validity("", finish_reason="prompt_overflow") is False
    assert predict_validity(ERROR_BLOCK, finish_reason="stop") is False


def test_prompt_and_window_aware_output_budget() -> None:
    assert format_source("theorem t : True := by trivial\n\n\n") == (
        "theorem t : True := by trivial\n\n"
    )
    budget = partial(output_token_budget, max_model_len=32_768, max_new_tokens=16_384)
    assert budget(100) == 16_384
    assert budget(20_000) == 32_768 - 20_000 - 8
    assert budget(32_759) == 1
    assert budget(32_760) is None


def test_feedback_quality_exact_match() -> None:
    metrics = feedback_quality(ERROR_BLOCK, ERROR_BLOCK)
    assert metrics["block_f1"] == 1.0
    assert metrics["anchored_block_f1"] == 1.0
    assert metrics["error_presence_correct"] == 1.0


@pytest.mark.parametrize("body", ["", " ", "\n\t\n", "  message\n  "])
def test_block_content_whitespace_is_normalized(body: str) -> None:
    entries = feedback_entries(f"/- <feedback>{body}</feedback> -/")
    assert entries == [{"content": " ".join(body.split()), "anchor": 0}]


def test_large_indentation_does_not_stall_block_extraction() -> None:
    """A long whitespace run inside a block must not make the content regex quadratic."""
    script = textwrap.dedent(r'''
        import json
        import sys

        sys.path.insert(0, sys.argv[1])
        from feedback_quality import feedback_entries

        pad = " " * 1_405_696
        code = (
            "theorem t : True := by\n  trivial\n"
            "/- <feedback>\n-- type: error, msg: first line\n"
            + pad + "second line\n" + pad + "</feedback> -/"
        )
        print(json.dumps(feedback_entries(code)))
    ''')
    result = subprocess.run(
        [sys.executable, "-c", script, str(Path(__file__).resolve().parent)],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert json.loads(result.stdout) == [
        {"content": "-- type: error, msg: first line second line", "anchor": 2}
    ]
