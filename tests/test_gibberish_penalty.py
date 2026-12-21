"""LEAN_GIBBERISH_PENALTY: a flat mixed-script charge (the gibberish heuristic, the
output-filter penalty of Table 13); 0, the default, disables it.

Contract under test: >= 30 mixed-script chars ANYWHERE in the response charge a flat
coefficient, stacked additively on every other rule -- no verified exemption, no
max() overlap, no cap, no all-fail refund. Enabling it deliberately voids the
verified-floor invariant; the default 0.0 restores the reviewed reward byte-for-byte.
"""

import pytest

from test_lean_construction_reward_acceptance import CONFIG, block, run_reward
from training.grpo.lean_reward import mixed_script_anywhere

# 40 Han chars -- one family is enough for the loose detector, unlike the tail alarm.
GIB = "中文乱码测试内容" * 5
TWO_CLEAN = f"{block()}\n\n{block('constructor')}"
TWO_WITH_GIB = f"{block()}\n\n{GIB}\n\n{block('constructor')}"
ENABLED = {"LEAN_GIBBERISH_PENALTY": "0.5"}


class TestDetector:
    def test_fires_on_30_chars_anywhere_including_mid_response(self):
        assert mixed_script_anywhere("clean lean " * 500 + GIB + " more clean " * 500)

    def test_29_chars_do_not_fire(self):
        assert not mixed_script_anywhere("中" * 29)

    def test_greek_and_math_lean_never_fires(self):
        assert not mixed_script_anywhere(
            "theorem t (α β γ : ℝ) (h : ∀ ε > 0, α ≤ β + γ) : True := by simp\n" * 100
        )


class TestCharge:
    def test_default_zero_detects_but_never_charges(self):
        out = run_reward(TWO_WITH_GIB)
        assert out["reward_extra_info"]["gibberish_flag"] == 1.0
        assert out["reward_extra_info"]["lean_gibberish_penalty"] == 0.0
        assert out["reward_score"] == pytest.approx(0.0)  # acceptance-table value

    def test_failed_row_pays_flat_half(self):
        out = run_reward(TWO_WITH_GIB, config=ENABLED)
        assert out["reward_extra_info"]["lean_gibberish_penalty"] == pytest.approx(0.5)
        assert out["reward_score"] == pytest.approx(-0.5)

    def test_verified_row_pays_too_and_the_floor_is_deliberately_void(self):
        """The explicitly ordered break: a gibberish-carrying SUCCESS scores 0.50 --
        and with nontermination on top it lands at 0.35, BELOW the 0.45 floor the rest
        of the reward guarantees. This test documents that as intent, not accident."""
        out = run_reward(TWO_WITH_GIB, status="verified", config=ENABLED)
        assert out["reward_score"] == pytest.approx(0.5)
        tail = run_reward(TWO_WITH_GIB + "\nsome prose tail", status="verified", config=ENABLED)
        assert tail["reward_score"] == pytest.approx(1.0 - 0.5 - 0.15)
        assert tail["reward_score"] < 0.45

    def test_stacks_on_construction_with_no_overlap_relief(self):
        # Gibberish BEFORE the block so the ending stays clean: isolates C + gibberish.
        malformed = f"{GIB}\n\n{block('trivial', 'theorem target : False')}"
        out = run_reward(malformed, status="wrong_declaration", config=ENABLED)
        # max(C=0.2, G) + gibberish 0.5; clean ending, no nontermination.
        assert out["reward_score"] == pytest.approx(-0.7)

    def test_gibberish_tail_also_pays_nontermination(self):
        """As a tail it breaks strict termination too: C 0.2 + gib 0.5 + N 0.15."""
        malformed = f"{block('trivial', 'theorem target : False')}\n\n{GIB}"
        out = run_reward(malformed, status="wrong_declaration", config=ENABLED)
        assert out["reward_score"] == pytest.approx(-0.85)

    def test_infrastructure_invalid_rows_are_never_charged(self):
        out = run_reward(TWO_WITH_GIB, valid=False, config=ENABLED)
        assert out["reward_extra_info"]["lean_gibberish_penalty"] == 0.0

    def test_negative_coefficient_is_rejected_at_startup(self):
        with pytest.raises(ValueError, match="LEAN_GIBBERISH_PENALTY"):
            run_reward(TWO_CLEAN, config={"LEAN_GIBBERISH_PENALTY": "-0.1"})

    def test_clean_rows_are_untouched_when_enabled(self):
        out = run_reward(TWO_CLEAN, config=ENABLED)
        assert out["reward_extra_info"]["gibberish_flag"] == 0.0
        assert out["reward_score"] == pytest.approx(0.0)
