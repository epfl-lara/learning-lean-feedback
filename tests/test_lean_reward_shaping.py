"""Response-SHAPE shaping: the two additive penalties and the mask-truncation offset.

The status ladder answers "what did Lean say" about the last CLOSED ```lean4 block.
Nothing in it looks at the response as a whole, and GRPO broadcasts the resulting scalar
advantage over EVERY generated token, so a verified rollout reinforces its proof and the
garbage after it with the same +2.83 (the 1.0/0.3536 std-floor ceiling).

Three pieces answer that, and this file pins all three:

* ``last_closed_lean_block_end`` -- the character offset the trainer truncates the
  response mask after, so the tail gets no gradient at all;
* a non-termination penalty, charged unless the rollout STOPPED AT ITS PROOF -- a real
  stop id, a closed block, and at most LEAN_MAX_TRAILING_WS (3) whitespace characters
  after it (0.1% of rollouts that do not stop cleanly verify, against 44.6% of the ones
  that do). The whitespace allowance is bounded because an unbounded one prices "end on
  the fence and stop" the same as "end on the fence and emit a kilobyte of newlines";
* an excess-block RAMP above 4 completed attempts, 0.05 per block and capped at 0.40
  (P(verified) falls 52.2% -> 3.9% from 1 block to 8+, and 17.3% of rollouts spend 8+
  blocks; flat made blocks 6..20 free once the toll was paid).

The invariant every one of them is subordinate to: a verified rollout must outrank every
unverified one. The cap is what enforces it -- uncapped, 24 blocks would deduct a full
1.00 and a verified proof would rank at or below an honest failure. Capped, the worst
verified rollout scores 1.0 - 0.40 - 0.15 = 0.45 against the 0.0 a failure earns.
"""

import asyncio
import inspect
import math
import os
import re
import sys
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

from training.grpo.lean_code_utils import (  # noqa: E402
    DEFAULT_MAX_TRAILING_WS,
    _closed_lean_block_spans,
    _extract_last_lean_code,
    closed_lean_block_count,
    ends_at_last_closed_lean_block,
    last_closed_lean_block_end,
    lean_block_attempt_count,
    text_after_last_closed_lean_block,
)
from training.grpo import lean_feedback_quality  # noqa: E402
from training.grpo.lean_reward import (  # noqa: E402
    FEEDBACK_BLOCK_RE,
    LeanRewardManager,
    RewardResult,
    _blank_feedback_blocks,
    _eos_token_ids,
    _lean_comment_chars,
    _lean_other_comment_chars,
    _response_stopped,
    _response_terminated_strict,
    _shaping_penalty,
)

BLOCK = "```lean4\ntheorem a : 1 = 1 := by rfl\n```"

# The ladder's outcomes, as (score, valid_reward). Mirrors _verify(): verified is the
# only positive, an honest failure is 0.0, and the two priced failures are negative.
LADDER = {
    "verified": (1.0, True),
    "renamed_declaration": (0.0, True),
    "invalid_proof": (0.0, True),
    "contains_sorry": (0.0, True),
    "wrong_declaration": (0.0, True),
    "lean_timeout": (-0.02, True),
    "no_lean_code": (-0.1, True),
    "lean_infra_failed": (0.0, False),
    "problem_context_failed": (0.0, False),
}


def _fake_tokenizer(text: str, *, eos_token_id: int | None = 7):
    """Enough tokenizer for run_single: it decodes, and it names its EOS."""
    return SimpleNamespace(
        decode=lambda ids, skip_special_tokens=True: text,
        eos_token_id=eos_token_id,
        get_vocab=lambda: {},
    )


class _FakeData:
    def __init__(self, item):
        self._item = item

    def __len__(self):
        return 1

    def __getitem__(self, index):
        return self._item


def _data(*, valid_len: int, response_length: int, last_id: int, question: str = ""):
    """One rollout in the shape run_single reads: responses + a prompt+response mask."""
    prompt_len = 3
    responses = torch.zeros(response_length, dtype=torch.long)
    if valid_len > 0:
        responses[valid_len - 1] = last_id
    attention_mask = torch.zeros(prompt_len + response_length, dtype=torch.long)
    attention_mask[:prompt_len] = 1
    attention_mask[prompt_len : prompt_len + valid_len] = 1
    return _FakeData(
        SimpleNamespace(
            batch={"responses": responses, "attention_mask": attention_mask},
            non_tensor_batch={"extra_info": {"uuid": "u", "question": question}},
        )
    )


# The coefficients the shaping tests here and in test_lean_give_up_penalty.py price rows
# at. The constructor defaults are the world-model paper's reward (Equation 1: construction 0.2,
# candidate timeout 0.02, no non-termination or give-up charge); the tests that pin those
# build their manager with defaults=True.
SHAPING_TEST_ENV = {
    "LEAN_NO_TERMINATION_PENALTY": "0.15",
    "LEAN_GIVE_UP_PENALTY": "0.05",
    "LEAN_CONSTRUCTION_PENALTY": "0.0",
    "LEAN_TIMEOUT_PENALTY": "0.0",
}


def _make_manager(env: dict[str, str] | None = None, tokenizer=None, *, defaults=False):
    """A manager with no Lean behind it, at SHAPING_TEST_ENV unless defaults=True, which
    leaves every knob to the constructor. Defaults must survive a bare environment."""
    base = {"LEAN_EAGER_INIT": "0"}
    if not defaults:
        base.update(SHAPING_TEST_ENV)
    base.update(env or {})
    with patch.dict(os.environ, base, clear=True):
        return LeanRewardManager(
            SimpleNamespace(), tokenizer or _fake_tokenizer(""), None
        )


# ---------------------------------------------------------------------------------
# The offset the trainer masks at
# ---------------------------------------------------------------------------------


class LastClosedBlockEndTests(unittest.TestCase):
    """The offset is the whole contract between this repo and the verl fork.

    It crosses the process boundary as a plain int in reward_extra_info because verl
    cannot import project code, so nothing on the trainer side can re-derive it. If it
    points at the wrong fence, the mask cuts a block Lean never checked.
    """

    def test_offset_lands_past_the_closing_fence(self):
        # PAST, not at the body end: cutting at the body would starve the closing ```
        # of gradient, so the policy would never be reinforced for closing its fence --
        # which is the collapse mode being fixed, not a fix for it.
        end = last_closed_lean_block_end(BLOCK)
        self.assertEqual(end, len(BLOCK))
        self.assertTrue(BLOCK[:end].endswith("```"))

    def test_offset_excludes_the_trailing_garbage(self):
        text = BLOCK + "\nWait, let me reconsider... " + "blah " * 50
        end = last_closed_lean_block_end(text)
        self.assertEqual(end, len(BLOCK))
        self.assertEqual(text[end:], "\nWait, let me reconsider... " + "blah " * 50)

    def test_offset_points_at_the_last_block_not_the_first(self):
        text = BLOCK + "\nnope\n" + BLOCK + "\ntrailing"
        end = last_closed_lean_block_end(text)
        self.assertEqual(text[:end], BLOCK + "\nnope\n" + BLOCK)

    def test_no_closed_block_is_minus_one_never_zero(self):
        # FATAL if this ever returns 0: the trainer would mask the whole row, the row
        # would drop out of the sequence average, and the no_lean_code penalty would
        # produce no gradient at all -- the degenerate mode becomes unpunishable.
        for text in ("", None, "just prose", "```lean4\ntheorem a :", "``` "):
            with self.subTest(text=text):
                self.assertEqual(last_closed_lean_block_end(text), -1)

    def test_abandoned_draft_offset_follows_the_block_that_is_scored(self):
        """```lean4 A ```lean4 B ``` is ONE block whose body is B, and the offset is its end.

        A ```-counting regex would close the first block at the second opener and cut
        there, masking away the proof that was actually sent to Lean.
        """
        text = "```lean4\nDRAFT\n```lean4\ntheorem b : True := trivial\n```"
        self.assertEqual(closed_lean_block_count(text), 1)
        self.assertEqual(_extract_last_lean_code(text), "theorem b : True := trivial")
        self.assertEqual(last_closed_lean_block_end(text), len(text))

    def test_abandoned_draft_with_a_tail_still_cuts_at_the_scored_fence(self):
        head = "```lean4\nDRAFT\n```lean4\ntheorem b : True := trivial\n```"
        text = head + "\nand then some rambling"
        self.assertEqual(last_closed_lean_block_end(text), len(head))

    def test_truncating_at_the_offset_preserves_what_was_scored(self):
        """The property the mask relies on: the kept prefix scores identically.

        Everything the reward read lives before the offset, so cutting there can never
        remove a token that contributed to the score.
        """
        cases = [
            BLOCK,
            BLOCK + " trailing prose",
            BLOCK + "\n" + BLOCK + "\ngarbage ``` more",
            "prose\n" + BLOCK + "\n```lean4\nunclosed second attempt",
            "```lean4\nDRAFT\n```lean4\ntheorem b : True := trivial\n``` tail",
            "```Lean4\ntheorem c : True := trivial\n``` tail",
        ]
        for text in cases:
            with self.subTest(text=text[:40]):
                end = last_closed_lean_block_end(text)
                self.assertGreater(end, 0)
                kept = text[:end]
                self.assertTrue(kept.endswith("```"))
                self.assertEqual(_extract_last_lean_code(kept), _extract_last_lean_code(text))
                self.assertEqual(
                    closed_lean_block_count(kept), closed_lean_block_count(text)
                )

    def test_one_scanner_feeds_all_three_consumers(self):
        """Score, count and offset must be incapable of disagreeing."""
        text = BLOCK + "\nrambling\n" + BLOCK + "\n```lean4\nnever closed"
        spans = _closed_lean_block_spans(text)
        self.assertEqual(len(spans), closed_lean_block_count(text))
        self.assertEqual(spans[-1][2], last_closed_lean_block_end(text))
        self.assertEqual(text[spans[-1][0] : spans[-1][1]].strip(), _extract_last_lean_code(text))


# ---------------------------------------------------------------------------------
# The two penalties, as pure arithmetic
# ---------------------------------------------------------------------------------


class ShapingPenaltyTests(unittest.TestCase):
    DEFAULTS = dict(
        no_termination_penalty=0.05,
        excess_blocks_penalty=0.05,
        excess_blocks_penalty_cap=0.4,
        max_closed_blocks=4,
    )

    def _penalty(self, **kwargs):
        args = dict(valid_reward=True, terminated=True, attempt_blocks=1)
        args.update(self.DEFAULTS)
        args.update(kwargs)
        return _shaping_penalty(**args)

    def test_clean_short_response_pays_nothing(self):
        self.assertEqual(self._penalty(), (0.0, 0.0))

    def test_non_termination_fires_only_when_the_rollout_did_not_stop(self):
        self.assertEqual(self._penalty(terminated=False)[0], 0.05)
        self.assertEqual(self._penalty(terminated=True)[0], 0.0)

    def test_excess_blocks_boundary_is_strictly_greater_than_the_threshold(self):
        """4 completed attempts is free; the 5th is where P(verified) falls to 15.2%."""
        self.assertEqual(self._penalty(attempt_blocks=4)[1], 0.0)
        self.assertAlmostEqual(self._penalty(attempt_blocks=5)[1], 0.05)

    def test_the_excess_charge_ramps_per_block_instead_of_being_flat(self):
        """The point of the change: under a flat charge, blocks 6..20 were free.

        LEAN_EXCESS_BLOCKS_PENALTY is the PER-BLOCK increment now, under the same name.
        """
        for blocks, expected in ((5, 0.05), (6, 0.10), (8, 0.20), (10, 0.30)):
            with self.subTest(blocks=blocks):
                self.assertAlmostEqual(self._penalty(attempt_blocks=blocks)[1], expected)

    def test_the_ramp_saturates_at_the_cap(self):
        """12 blocks over the threshold is where 0.05/block reaches 0.4, and it stops."""
        self.assertAlmostEqual(self._penalty(attempt_blocks=12)[1], 0.4)
        for blocks in (13, 24, 40, 500):
            with self.subTest(blocks=blocks):
                self.assertAlmostEqual(self._penalty(attempt_blocks=blocks)[1], 0.4)

    def test_without_the_cap_a_long_rollout_would_swallow_a_whole_solve(self):
        """Why the cap is REQUIRED, not a nicety.

        24 closed blocks is 20 over the threshold; at 0.05 each that is a full 1.00, so
        an uncapped ramp would put a VERIFIED proof at or below the 0.0 an honest failure
        scores and teach the policy that solving the theorem is the optional part.
        """
        uncapped = self._penalty(attempt_blocks=24, excess_blocks_penalty_cap=1e9)[1]
        self.assertAlmostEqual(uncapped, 1.0)
        self.assertLessEqual(1.0 - uncapped, 0.0)
        self.assertAlmostEqual(self._penalty(attempt_blocks=24)[1], 0.4)

    def test_a_per_block_increment_above_the_cap_degenerates_to_a_flat_charge(self):
        """Legal, and it is exactly the old behaviour: everything over pays the cap."""
        for blocks in (5, 9, 30):
            with self.subTest(blocks=blocks):
                self.assertAlmostEqual(
                    self._penalty(
                        attempt_blocks=blocks,
                        excess_blocks_penalty=0.6,
                        excess_blocks_penalty_cap=0.1,
                    )[1],
                    0.1,
                )

    def test_zero_blocks_never_pays_the_excess_penalty(self):
        self.assertEqual(self._penalty(attempt_blocks=0)[1], 0.0)

    def test_fewer_blocks_than_the_budget_is_never_a_bonus(self):
        """max(0, ...) not an if: a negative charge would PAY for writing fewer blocks."""
        for blocks in (0, 1, 3, 4):
            with self.subTest(blocks=blocks):
                self.assertEqual(self._penalty(attempt_blocks=blocks)[1], 0.0)

    def test_the_charge_is_monotone_in_the_block_count(self):
        """More waste can never cost less, or there is a count worth padding out to."""
        charges = [self._penalty(attempt_blocks=n)[1] for n in range(0, 40)]
        for earlier, later in zip(charges, charges[1:]):
            self.assertGreaterEqual(later + 1e-12, earlier)

    def test_the_two_penalties_compose_additively(self):
        no_term, excess = self._penalty(terminated=False, attempt_blocks=9)
        self.assertAlmostEqual(no_term, 0.05)
        self.assertAlmostEqual(excess, 0.25)
        self.assertAlmostEqual(no_term + excess, 0.30)

    def test_invalid_rows_are_never_penalised(self):
        """valid_reward=False is a fact about the verification infrastructure, not about
        the policy.

        The score is forced to 0.0 downstream anyway, so a penalty here would change no
        gradient -- it would only make our own flakiness show up as a policy regression
        in lean/reward_mean, the metric used to judge this change.
        """
        for terminated in (True, False):
            for blocks in (0, 4, 12, 500):
                with self.subTest(terminated=terminated, blocks=blocks):
                    self.assertEqual(
                        self._penalty(
                            valid_reward=False,
                            terminated=terminated,
                            attempt_blocks=blocks,
                        ),
                        (0.0, 0.0),
                    )

    def test_zero_coefficients_disable_each_rule_independently(self):
        self.assertEqual(
            self._penalty(terminated=False, attempt_blocks=9, no_termination_penalty=0.0),
            (0.0, 0.25),
        )
        self.assertEqual(
            self._penalty(terminated=False, attempt_blocks=9, excess_blocks_penalty=0.0),
            (0.05, 0.0),
        )
        # A zero CAP disables the ramp just as thoroughly, which is the whole reason
        # there is no "unbounded" setting to confuse it with.
        self.assertEqual(
            self._penalty(
                terminated=False, attempt_blocks=9, excess_blocks_penalty_cap=0.0
            ),
            (0.05, 0.0),
        )


# ---------------------------------------------------------------------------------
# Did the rollout stop, or run out of budget
# ---------------------------------------------------------------------------------


class StopSignalTests(unittest.TestCase):
    """Condition 1 alone: did the sampler stop on a configured stop id?"""

    EOS = frozenset({7, 11})

    def _stopped(self, ids, valid_len, response_length, eos=None, **kwargs):
        return _response_stopped(
            torch.tensor(ids, dtype=torch.long),
            valid_len,
            response_length,
            self.EOS if eos is None else eos,
            **kwargs,
        )

    def test_eos_at_the_end_is_a_clean_stop(self):
        self.assertTrue(self._stopped([1, 2, 7, 0, 0], 3, 5))

    def test_running_to_the_cap_without_eos_is_not(self):
        self.assertFalse(self._stopped([1, 2, 3, 4, 5], 5, 5))

    def test_eos_exactly_on_the_cap_still_counts_as_stopping(self):
        """The model chose to stop on its last available token. That is not a runaway."""
        self.assertTrue(self._stopped([1, 2, 3, 4, 7], 5, 5))

    def test_stopping_early_without_eos_is_no_longer_enough_on_its_own(self):
        """The strictening. With the stop ids KNOWN and the last id readable, "ended
        before the cap" adds nothing the id check does not already have, and it absolves
        a rollout that stopped for some other reason."""
        self.assertFalse(self._stopped([1, 2, 3, 0, 0], 3, 5))

    def test_stopping_early_counts_when_no_eos_ids_are_known(self):
        """Fail OPEN, but only where we cannot see the answer. If vLLM ever stopped
        returning the EOS id, an eos-only test would mark every rollout truncated and
        charge all of them for a bug in our own plumbing."""
        self.assertTrue(self._stopped([1, 2, 3, 0, 0], 3, 5, eos=frozenset()))
        self.assertFalse(self._stopped([1, 2, 3, 4, 5], 5, 5, eos=frozenset()))

    def test_stop_strings_restore_the_length_test(self):
        """A stop-string finish legitimately carries no EOS id. grpo.sh unsets
        VERL_VLLM_STOP, so this path is off in every shipped config -- it exists so that
        turning stop strings back on degrades to the old permissive check instead of
        charging every well-behaved rollout 0.05."""
        self.assertTrue(self._stopped([1, 2, 3, 0, 0], 3, 5, stop_strings_enabled=True))
        self.assertFalse(
            self._stopped([1, 2, 3, 4, 5], 5, 5, stop_strings_enabled=True)
        )

    def test_empty_response_is_not_a_clean_stop(self):
        self.assertFalse(self._stopped([0, 0, 0, 0, 0], 0, 5))

    def test_a_broken_ids_object_does_not_crash_the_step(self):
        """Unreadable ids are OUR failure, so they fall back to the length test rather
        than charging the policy for it."""
        self.assertTrue(_response_stopped(None, 3, 5, self.EOS))
        self.assertFalse(_response_stopped(None, 5, 5, self.EOS))


class StrictTerminationTests(unittest.TestCase):
    """All three conditions: a stop id, a closed block, and a short whitespace tail.

    The shape being asked for is exactly ```lean4 <code> ``` [whitespace] <EOS>. The
    EOS is invisible in the decoded string (skip_special_tokens=True), so this is the
    only signal that can see both halves of it.
    """

    EOS = frozenset({7})

    def _strict(self, text, *, stopped=True, valid_len=3, response_length=5, **kwargs):
        ids = torch.tensor([1, 2, 7 if stopped else 3, 0, 0], dtype=torch.long)
        return _response_terminated_strict(
            ids, valid_len, response_length, self.EOS, text, **kwargs
        )

    def test_a_proof_that_stops_on_its_closing_fence_terminated(self):
        self.assertTrue(self._strict(BLOCK))

    def test_trailing_whitespace_is_still_terminated(self):
        for tail in ("\n", "  ", "\n\n\t", " \n "):
            with self.subTest(tail=repr(tail)):
                self.assertTrue(self._strict(BLOCK + tail))

    def test_stopping_after_a_tail_is_not_terminated(self):
        """The row this trigger exists for: it DID stop, so the old EOS-only check called
        it clean, but the reward only ever read the block -- everything after it is
        unscored text riding the block's advantage."""
        self.assertFalse(self._strict(BLOCK + "\nWait, let me reconsider."))
        self.assertFalse(self._strict(BLOCK + "\n```lean4\nsecond attempt, unclosed"))
        self.assertFalse(self._strict(BLOCK + "."))

    def test_a_clean_shape_that_never_stopped_is_not_terminated(self):
        self.assertFalse(self._strict(BLOCK, stopped=False, valid_len=5))

    def test_no_closed_block_is_never_terminated_even_when_it_stopped(self):
        """DELIBERATE, and the decision most worth re-reading. A row with no closed block
        pays the non-termination penalty on top of no_lean_code; it is NOT exempted.

        The worry was a close-early-and-stop dodge. The measurements say it is not one:
        the same 0.0-vs--0.10 gap already exists and the policy did not walk into it
        (wrong_declaration 18.8% at step 128 -> 0.0% by s144, stable 30+ steps), and rows
        that close early average 90,210 chars with only 12.3% terminating cleanly.
        """
        for text in ("", "just prose", "```lean4\nnever closed", "``` ", "```"):
            with self.subTest(text=text):
                self.assertFalse(self._strict(text))

    def test_the_boundary_is_the_one_the_reward_scored(self):
        """Same scanner, so an abandoned draft cannot make the tail look dirty: the text
        between the draft opener and the real block is INSIDE no closed block."""
        text = "```lean4\nDRAFT\n```lean4\ntheorem b : True := trivial\n```"
        self.assertEqual(closed_lean_block_count(text), 1)
        self.assertTrue(self._strict(text))
        self.assertFalse(self._strict(text + " tail"))

    def test_the_tail_helper_separates_no_block_from_an_empty_tail(self):
        """None and "" are different facts and the caller must not conflate them."""
        self.assertIsNone(text_after_last_closed_lean_block("no fence here"))
        self.assertEqual(text_after_last_closed_lean_block(BLOCK), "")
        self.assertEqual(text_after_last_closed_lean_block(BLOCK + " x"), " x")
        self.assertFalse(ends_at_last_closed_lean_block("no fence here"))
        self.assertTrue(ends_at_last_closed_lean_block(BLOCK))

    def test_an_invisible_tail_still_counts_as_a_tail(self):
        """A zero-width space is not whitespace to str.strip(), so it is a dirty tail.
        Erring this way costs 0.05 on a rollout that emitted a character it had no reason
        to emit; erring the other way is a character class to hide a tail behind."""
        self.assertFalse(self._strict(BLOCK + "\u200b"))
        self.assertTrue(self._strict(BLOCK + "\u00a0"))  # NBSP is whitespace

    def test_termination_cannot_be_bought_with_three_backticks(self):
        """ends_with_eval_stop is True for all of these; strict termination is not.

        A text trigger would pay the policy to append a fence -- which also perturbs the
        block scanner the reward reads, so it corrupts scoring to earn 0.05.
        """
        for text in (BLOCK + "\nrambling\n```", "no lean here at all\n```"):
            with self.subTest(text=text[:30]):
                self.assertTrue(text.endswith("```"))
                self.assertFalse(self._strict(text))


class EosTokenIdTests(unittest.TestCase):
    def test_scalar_list_and_generation_config_all_contribute(self):
        tokenizer = SimpleNamespace(
            eos_token_id=[7, 11],
            generation_config=SimpleNamespace(eos_token_id=13),
            get_vocab=lambda: {"<|im_end|>": 151645, "unrelated": 3},
        )
        self.assertEqual(_eos_token_ids(tokenizer), frozenset({7, 11, 13, 151645}))

    def test_a_tokenizer_stub_yields_an_empty_set_rather_than_raising(self):
        self.assertEqual(_eos_token_ids(SimpleNamespace()), frozenset())

    def test_unknown_special_names_are_not_invented(self):
        tokenizer = SimpleNamespace(eos_token_id=2, get_vocab=lambda: {})
        self.assertEqual(_eos_token_ids(tokenizer), frozenset({2}))


# ---------------------------------------------------------------------------------
# Knobs
# ---------------------------------------------------------------------------------


class ShapingKnobTests(unittest.TestCase):
    def test_defaults_parse_from_a_completely_empty_environment(self):
        manager = _make_manager(defaults=True)
        self.assertEqual(manager.lean_no_termination_penalty, 0.0)
        # PER BLOCK now, and 0.02 not 0.1 and not 0.05: the name did not change when the
        # semantics did, so this is the pin that says which era the code is in. 0.05 was
        # discouraging exploration on hard problems, where the extra attempts are the
        # model trying rather than wasting; at 0.02 an 8-attempt rollout pays 0.08 (0.226
        # advantage units against 2.83 for a proof) instead of 0.20.
        self.assertEqual(manager.lean_excess_blocks_penalty, 0.02)
        # Unchanged, and deliberately so: the cap is what keeps the verified-outranks-
        # everything invariant true, and the slope change must not touch it. It now binds
        # at 24 attempts rather than 12.
        self.assertEqual(manager.lean_excess_blocks_penalty_cap, 0.4)
        self.assertEqual(manager.lean_max_closed_blocks, 4)

    def test_the_default_cap_is_the_one_the_invariant_was_computed_from(self):
        manager = _make_manager()
        worst_verified = 1.0 - (
            manager.lean_no_termination_penalty + manager.lean_excess_blocks_penalty_cap
        )
        self.assertAlmostEqual(worst_verified, 0.45)
        self.assertGreater(worst_verified, 0.0)

    def test_defaults_do_not_disturb_the_existing_penalties(self):
        manager = _make_manager(defaults=True)
        self.assertEqual(manager.lean_timeout_penalty, 0.02)
        # Unset, the no-code charge follows the timeout charge; with the construction
        # penalty on, a response without Lean code pays the construction penalty instead.
        self.assertEqual(manager.lean_no_code_penalty, 0.02)

    def test_the_defaults_are_the_paper_reward(self):
        """The world-model paper's Equation 1 and Table 11: candidate timeout 0.02 and construction 0.2; no
        non-termination, give-up or mixed-script charge."""
        manager = _make_manager(defaults=True)
        self.assertEqual(manager.lean_timeout_penalty, 0.02)
        self.assertEqual(manager.lean_construction_penalty, 0.2)
        self.assertEqual(manager.lean_no_termination_penalty, 0.0)
        self.assertEqual(manager.lean_give_up_penalty, 0.0)
        self.assertEqual(manager.lean_gibberish_penalty, 0.0)

    def test_knobs_are_independently_settable(self):
        manager = _make_manager(
            {
                "LEAN_NO_TERMINATION_PENALTY": "0.03",
                "LEAN_EXCESS_BLOCKS_PENALTY": "0.25",
                "LEAN_EXCESS_BLOCKS_PENALTY_CAP": "0.5",
                "LEAN_MAX_CLOSED_BLOCKS": "2",
            }
        )
        self.assertEqual(manager.lean_no_termination_penalty, 0.03)
        self.assertEqual(manager.lean_excess_blocks_penalty, 0.25)
        self.assertEqual(manager.lean_excess_blocks_penalty_cap, 0.5)
        self.assertEqual(manager.lean_max_closed_blocks, 2)

    def test_stop_strings_are_off_unless_the_launcher_leaves_them_set(self):
        self.assertFalse(_make_manager().lean_stop_strings_enabled)
        self.assertTrue(
            _make_manager({"VERL_VLLM_STOP": '["</s>"]'}).lean_stop_strings_enabled
        )

    def test_zero_disables_each_rule(self):
        manager = _make_manager(
            {
                "LEAN_NO_TERMINATION_PENALTY": "0",
                "LEAN_EXCESS_BLOCKS_PENALTY": "0",
            }
        )
        self.assertEqual(
            _shaping_penalty(
                valid_reward=True,
                terminated=False,
                attempt_blocks=99,
                no_termination_penalty=manager.lean_no_termination_penalty,
                excess_blocks_penalty=manager.lean_excess_blocks_penalty,
                excess_blocks_penalty_cap=manager.lean_excess_blocks_penalty_cap,
                max_closed_blocks=manager.lean_max_closed_blocks,
            ),
            (0.0, 0.0),
        )

    def test_bad_values_are_rejected_by_name(self):
        cases = [
            ("LEAN_NO_TERMINATION_PENALTY", "-0.1"),
            ("LEAN_NO_TERMINATION_PENALTY", "nan"),
            ("LEAN_NO_TERMINATION_PENALTY", "inf"),
            ("LEAN_EXCESS_BLOCKS_PENALTY", "-1"),
            ("LEAN_EXCESS_BLOCKS_PENALTY", "nan"),
            ("LEAN_EXCESS_BLOCKS_PENALTY_CAP", "-1"),
            ("LEAN_EXCESS_BLOCKS_PENALTY_CAP", "nan"),
            ("LEAN_EXCESS_BLOCKS_PENALTY_CAP", "inf"),
        ]
        for name, value in cases:
            with self.subTest(name=name, value=value):
                with self.assertRaises(ValueError) as caught:
                    _make_manager({name: value})
                self.assertIn(name, str(caught.exception))

    def test_the_trailing_whitespace_bound_defaults_to_the_shared_constant(self):
        """One number, one home. lean_code_utils applies the rule, so the default lives
        there and the knob only overrides it."""
        self.assertEqual(_make_manager().lean_max_trailing_ws, DEFAULT_MAX_TRAILING_WS)
        self.assertEqual(DEFAULT_MAX_TRAILING_WS, 3)

    def test_the_trailing_whitespace_bound_must_be_a_non_negative_integer(self):
        """Validated like LEAN_MAX_CLOSED_BLOCKS, except that 0 is legal here: it means
        "no trailing whitespace tolerated", which is a STRICTER rule, not a disabled
        one."""
        self.assertEqual(_make_manager({"LEAN_MAX_TRAILING_WS": "0"}).lean_max_trailing_ws, 0)
        self.assertEqual(_make_manager({"LEAN_MAX_TRAILING_WS": "9"}).lean_max_trailing_ws, 9)
        with self.assertRaises(ValueError) as caught:
            _make_manager({"LEAN_MAX_TRAILING_WS": "-1"})
        self.assertIn("LEAN_MAX_TRAILING_WS", str(caught.exception))
        with self.assertRaises(ValueError):
            _make_manager({"LEAN_MAX_TRAILING_WS": "not-an-int"})

    def test_the_block_threshold_must_be_a_positive_integer(self):
        for value in ("0", "-3"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as caught:
                    _make_manager({"LEAN_MAX_CLOSED_BLOCKS": value})
                self.assertIn("LEAN_MAX_CLOSED_BLOCKS", str(caught.exception))
        with self.assertRaises(ValueError):
            _make_manager({"LEAN_MAX_CLOSED_BLOCKS": "not-an-int"})

    def test_the_error_text_says_the_units_changed(self):
        """The knob kept its name when it stopped being a flat charge. Anyone who hits
        this error is holding a config from the other era, so the message has to say so
        rather than just repeating the name back."""
        with self.assertRaises(ValueError) as caught:
            _make_manager({"LEAN_EXCESS_BLOCKS_PENALTY": "-1"})
        message = str(caught.exception)
        self.assertIn("PER-BLOCK", message)
        self.assertIn("flat", message)

    def test_penalties_that_would_sink_a_verified_proof_are_refused_at_startup(self):
        """The invariant is enforced where it can still be fixed, not discovered in W&B.

        It is the CAP that has to clear 1.0 with the non-termination penalty, because the
        cap is the most a single row can be charged; the per-block increment is bounded
        by it and so cannot sink anything on its own.
        """
        with self.assertRaises(ValueError) as caught:
            _make_manager(
                {
                    "LEAN_NO_TERMINATION_PENALTY": "0.5",
                    "LEAN_EXCESS_BLOCKS_PENALTY_CAP": "0.6",
                }
            )
        message = str(caught.exception)
        self.assertIn("LEAN_NO_TERMINATION_PENALTY", message)
        self.assertIn("LEAN_EXCESS_BLOCKS_PENALTY_CAP", message)

    def test_a_huge_per_block_increment_under_a_safe_cap_is_accepted(self):
        """It degenerates to a flat charge at the cap, which is a legal configuration --
        refusing it would be enforcing the invariant against arithmetic that satisfies
        it."""
        manager = _make_manager(
            {
                "LEAN_NO_TERMINATION_PENALTY": "0.5",
                "LEAN_EXCESS_BLOCKS_PENALTY": "5.0",
                "LEAN_EXCESS_BLOCKS_PENALTY_CAP": "0.4",
            }
        )
        no_term, excess = _shaping_penalty(
            valid_reward=True,
            terminated=False,
            attempt_blocks=99,
            no_termination_penalty=manager.lean_no_termination_penalty,
            excess_blocks_penalty=manager.lean_excess_blocks_penalty,
            excess_blocks_penalty_cap=manager.lean_excess_blocks_penalty_cap,
            max_closed_blocks=manager.lean_max_closed_blocks,
        )
        self.assertAlmostEqual(1.0 - no_term - excess, 0.1)


class LauncherDefaultTests(unittest.TestCase):
    """grpo.sh is the only place that can configure the reward manager (it is loaded by
    path into a Ray actor), so the shipped defaults have to live there too."""

    @staticmethod
    def _launcher() -> str:
        return (REPO / "src" / "training" / "grpo" / "grpo.sh").read_text()

    def test_the_shaping_knobs_have_launcher_defaults(self):
        text = self._launcher()
        expected = {
            "LEAN_NO_TERMINATION_PENALTY": "0.0",
            "LEAN_EXCESS_BLOCKS_PENALTY": "0.00",
            "LEAN_EXCESS_BLOCKS_PENALTY_CAP": "0.4",
            "LEAN_MAX_CLOSED_BLOCKS": "3",
            "LEAN_MAX_TRAILING_WS": "3",
        }
        for name, value in expected.items():
            with self.subTest(name=name):
                match = re.search(
                    rf"^{name}=\$\{{{name}:-([0-9.]+)\}}", text, re.M
                )
                self.assertIsNotNone(match, f"grpo.sh must default {name}")
                self.assertEqual(match.group(1), value)

    def test_the_launcher_defaults_match_the_manager_defaults(self):
        """Two sources of truth for one number is how a run silently trains on the
        wrong reward. If they drift, this fails before the GPUs are allocated.

        The excess-block ramp is not in the list: the launcher ships it switched off
        (slope 0.00, threshold 3) while the manager keeps the ramp's own defaults for a
        caller that turns it on."""
        text = self._launcher()
        manager = _make_manager(defaults=True)
        pairs = [
            ("LEAN_TIMEOUT_PENALTY", manager.lean_timeout_penalty),
            ("LEAN_CONSTRUCTION_PENALTY", manager.lean_construction_penalty),
            ("LEAN_GIVE_UP_PENALTY", manager.lean_give_up_penalty),
            ("LEAN_GIBBERISH_PENALTY", manager.lean_gibberish_penalty),
            ("LEAN_NO_TERMINATION_PENALTY", manager.lean_no_termination_penalty),
            (
                "LEAN_EXCESS_BLOCKS_PENALTY_CAP",
                manager.lean_excess_blocks_penalty_cap,
            ),
            ("LEAN_MAX_TRAILING_WS", manager.lean_max_trailing_ws),
        ]
        for name, value in pairs:
            with self.subTest(name=name):
                match = re.search(rf"^{name}=\$\{{{name}:-([0-9.]+)\}}", text, re.M)
                self.assertEqual(float(match.group(1)), float(value))

    def test_the_knobs_are_exported(self):
        text = self._launcher()
        for name in (
            "LEAN_NO_TERMINATION_PENALTY",
            "LEAN_EXCESS_BLOCKS_PENALTY",
            "LEAN_EXCESS_BLOCKS_PENALTY_CAP",
            "LEAN_MAX_CLOSED_BLOCKS",
            "LEAN_MAX_TRAILING_WS",
        ):
            with self.subTest(name=name):
                self.assertRegex(text, rf"(?m)^export .*\b{name}\b", msg=name)

    def test_the_existing_penalty_defaults_are_untouched(self):
        text = self._launcher()
        self.assertRegex(text, r"(?m)^LEAN_TIMEOUT_PENALTY=\$\{LEAN_TIMEOUT_PENALTY:-0\.02\}")
        # No base charge for an answer without Lean code: the construction penalty prices it.
        self.assertRegex(text, r"(?m)^LEAN_NO_CODE_PENALTY=\$\{LEAN_NO_CODE_PENALTY:-0\.0\}")


class SdpoTeacherThresholdTests(unittest.TestCase):
    """SDPO picks teachers by score, so shaping a verified proof can silently un-elect it.

    ray_trainer._collect_solutions_by_uid keeps rows with total reward >=
    success_reward_threshold. At the old 1.0 a verified rollout that did not stop at its
    proof (0.85) or ground out extra blocks (down to 0.45) stops qualifying, and the SDPO
    arms lose part of their teacher set with no error anywhere.

    The threshold is DERIVED in grpo.sh from the two knobs that set the window, so a
    shaping move carries it along. These tests pin the derivation to the shipped defaults
    and to the reward manager's real arithmetic.
    """

    @staticmethod
    def _launcher() -> str:
        return (REPO / "src" / "training" / "grpo" / "grpo.sh").read_text()

    @classmethod
    def _threshold(cls) -> float:
        """Evaluate grpo.sh's derivation against grpo.sh's OWN shipped defaults.

        Deliberately not a literal: the point of the change is that the number follows the
        knobs. Reading the knobs out of the launcher and re-running the expression is the
        only way to notice that someone moved the cap and left the threshold behind.
        """
        text = cls._launcher()
        knobs = {}
        for name in ("LEAN_NO_TERMINATION_PENALTY", "LEAN_EXCESS_BLOCKS_PENALTY_CAP"):
            match = re.search(rf"^{name}=\$\{{{name}:-([0-9.]+)\}}", text, re.M)
            assert match is not None, f"grpo.sh must default {name}"
            knobs[name] = float(match.group(1))

        expr = re.search(
            r"^SDPO_SUCCESS_REWARD_THRESHOLD=\$\{SDPO_SUCCESS_REWARD_THRESHOLD:-"
            r"\$\(python3 -c \"print\(repr\((.+?)\)\)\"\)\}",
            text,
            re.M,
        )
        assert expr is not None, "grpo.sh must DERIVE SDPO_SUCCESS_REWARD_THRESHOLD"
        formula = expr.group(1)
        for name, value in knobs.items():
            formula = formula.replace("${%s}" % name, repr(value))
        assert "$" not in formula, f"unsubstituted shell variable in {formula!r}"
        return float(eval(formula, {"__builtins__": {}}, {}))  # noqa: S307 - launcher text

    def test_the_threshold_admits_the_worst_shaped_verified_rollout(self):
        manager = _make_manager(defaults=True)
        # The CAP, not the per-block increment: the cap is the most one row can be
        # charged, so it is what sets the worst verified score.
        worst_verified = 1.0 - (
            manager.lean_no_termination_penalty + manager.lean_excess_blocks_penalty_cap
        )
        self.assertAlmostEqual(worst_verified, 0.6)
        self.assertLessEqual(self._threshold(), worst_verified)

    def test_the_threshold_still_excludes_every_unverified_rollout(self):
        # Best non-verified outcome is an honest failed proof at 0.0 -- and a
        # renamed-declaration cheat scores exactly that, so <= 0.0 would inject it into
        # every sibling's teacher context under the header "Correct solution:".
        self.assertGreater(self._threshold(), 0.0)

    def test_the_threshold_is_the_midpoint_of_the_window(self):
        """Not `worst_verified - epsilon`: both failure directions are real and the costs
        are asymmetric (silent teacher-set loss upward, poisoned teacher context downward),
        so the only defensible point is the one furthest from both walls."""
        manager = _make_manager(defaults=True)
        worst_verified = 1.0 - (
            manager.lean_no_termination_penalty + manager.lean_excess_blocks_penalty_cap
        )
        self.assertAlmostEqual(self._threshold(), worst_verified / 2.0)

    def test_the_derivation_tracks_a_raised_cap_where_the_old_constant_did_not(self):
        """The failure the derivation exists to prevent, spelled out.

        lean_reward.py's startup guard only refuses when no_term + cap >= 1.0, i.e. it
        protects worst_verified > 0.0 -- NOT worst_verified >= 0.5. At cap=0.5 the manager
        starts happily with worst_verified = 0.35, which the OLD hardcoded 0.5 silently
        rejected: every heavily-shaped verified proof would have dropped out of the teacher
        set with the whole suite green. The derived value follows the cap down.
        """
        manager = _make_manager({"LEAN_EXCESS_BLOCKS_PENALTY_CAP": "0.5"})
        worst_verified = 1.0 - (
            manager.lean_no_termination_penalty + manager.lean_excess_blocks_penalty_cap
        )
        self.assertAlmostEqual(worst_verified, 0.35)
        self.assertGreater(0.5, worst_verified, "the old hardcoded constant un-elects it")
        derived = worst_verified / 2.0
        self.assertLessEqual(derived, worst_verified)
        self.assertGreater(derived, 0.0)

    def test_the_launcher_derives_it_from_knobs_already_in_scope(self):
        """It must be derived in grpo.sh, AFTER both inputs are assigned."""
        text = self._launcher()
        no_term = text.index("LEAN_NO_TERMINATION_PENALTY=${LEAN_NO_TERMINATION_PENALTY:-")
        cap = text.index("LEAN_EXCESS_BLOCKS_PENALTY_CAP=${LEAN_EXCESS_BLOCKS_PENALTY_CAP:-")
        derived = text.index("SDPO_SUCCESS_REWARD_THRESHOLD=${SDPO_SUCCESS_REWARD_THRESHOLD:-")
        self.assertLess(no_term, derived)
        self.assertLess(cap, derived)

    def test_the_flag_reads_the_knob(self):
        self.assertIn(
            'actor_rollout_ref.actor.self_distillation.success_reward_threshold='
            '"${SDPO_SUCCESS_REWARD_THRESHOLD}"',
            self._launcher(),
        )


# ---------------------------------------------------------------------------------
# The invariant everything else is subordinate to
# ---------------------------------------------------------------------------------


class VerifiedAlwaysOutranksTests(unittest.TestCase):
    def _final_scores(self, manager):
        """Every (status, terminated, blocks) the shaping term can produce.

        The block range has to run well past the cap's saturation point (12 over the
        threshold at the shipped numbers): the whole risk the cap exists to remove lives
        at high block counts, so a range that stops at 10 would test only the safe half.
        """
        out = []
        for status, (score, valid) in LADDER.items():
            for terminated in (True, False):
                for blocks in list(range(0, 30)) + [64, 250]:
                    no_term, excess = _shaping_penalty(
                        valid_reward=valid,
                        terminated=terminated,
                        attempt_blocks=blocks,
                        no_termination_penalty=manager.lean_no_termination_penalty,
                        excess_blocks_penalty=manager.lean_excess_blocks_penalty,
                        excess_blocks_penalty_cap=manager.lean_excess_blocks_penalty_cap,
                        max_closed_blocks=manager.lean_max_closed_blocks,
                    )
                    out.append((status, terminated, blocks, score - no_term - excess))
        return out

    def test_no_shaped_verified_row_can_reach_a_shaped_unverified_one(self):
        manager = _make_manager(
            {"LEAN_TIMEOUT_PENALTY": "0.02", "LEAN_NO_CODE_PENALTY": "0.1"}
        )
        rows = self._final_scores(manager)
        verified = [row for row in rows if row[0] == "verified"]
        other = [row for row in rows if row[0] != "verified"]
        self.assertGreater(min(row[3] for row in verified), max(row[3] for row in other))

    def test_the_worst_verified_row_is_the_documented_0_45(self):
        """0.45 = 1.0 - 0.4 (the cap) - 0.15 (SHAPING_TEST_ENV's non-termination charge) is
        quoted in lean_reward.py; if the cap moves, this is where the arithmetic is caught.

        It is also the number the whole cap exists to produce: uncapped, the same rollout
        at 24 blocks scores 0.0 and ties an honest failure.
        """
        manager = _make_manager()
        worst = min(
            row[3] for row in self._final_scores(manager) if row[0] == "verified"
        )
        self.assertAlmostEqual(worst, 0.45)
        best_unverified = 0.0  # an honest failed proof
        self.assertGreater(worst, best_unverified)

    def test_shaping_never_reorders_the_status_ladder(self):
        """Both terms read only the response shape, never the status, so under a FIXED
        shape every outcome moves by the same amount and the ordering is preserved."""
        manager = _make_manager(
            {"LEAN_TIMEOUT_PENALTY": "0.02", "LEAN_NO_CODE_PENALTY": "0.1"}
        )
        rows = self._final_scores(manager)
        for terminated in (True, False):
            for blocks in (1, 5):
                shaped = {
                    row[0]: row[3]
                    for row in rows
                    if row[1] is terminated and row[2] == blocks
                }
                with self.subTest(terminated=terminated, blocks=blocks):
                    for left in shaped:
                        for right in shaped:
                            # Only valid-reward rows are comparable: an invalid row is
                            # dropped from the group entirely, so it has no rank.
                            if not (LADDER[left][1] and LADDER[right][1]):
                                continue
                            if LADDER[left][0] > LADDER[right][0]:
                                self.assertGreater(shaped[left], shaped[right])
                            elif LADDER[left][0] == LADDER[right][0]:
                                self.assertEqual(shaped[left], shaped[right])


# ---------------------------------------------------------------------------------
# End to end through run_single
# ---------------------------------------------------------------------------------


class RunSingleShapingTests(unittest.TestCase):
    """What verl actually receives. The key set here is the run-killing one: verl reads
    reward_extra_info's keys off row 0 and indexes every later row by them, so a key that
    is present only on some rows is a mid-batch KeyError."""

    def tearDown(self):
        executor = LeanRewardManager._executor
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        LeanRewardManager._executor = None
        LeanRewardManager._executor_workers = None
        LeanRewardManager._dump_count = 0

    def _run(self, *, text, status, valid_len=None, response_length=64, env=None):
        score, valid = LADDER[status]
        manager = _make_manager(env, tokenizer=_fake_tokenizer(text))
        manager.loop = asyncio.new_event_loop()
        manager._verify = lambda response_str, uid, question: RewardResult(
            score=score, valid_reward=valid, status=status
        )
        if valid_len is None:
            valid_len = response_length  # ran to the cap: not terminated
            last_id = 3
        else:
            last_id = 7  # tokenizer's eos
        data = _data(
            valid_len=valid_len, response_length=response_length, last_id=last_id
        )
        try:
            return manager.loop.run_until_complete(manager.run_single(data))
        finally:
            manager.loop.close()

    def test_a_clean_short_verified_rollout_keeps_the_full_reward(self):
        out = self._run(text=BLOCK, status="verified", valid_len=20)
        self.assertEqual(out["reward_score"], 1.0)
        self.assertEqual(out["reward_extra_info"]["lean_penalty_total"], 0.0)
        self.assertTrue(out["reward_extra_info"]["lean_terminated"])

    def test_a_verified_rollout_that_ran_to_the_cap_pays_the_termination_penalty(self):
        out = self._run(text=BLOCK + " and then rambling", status="verified")
        self.assertAlmostEqual(out["reward_score"], 0.85)
        self.assertFalse(out["reward_extra_info"]["lean_terminated"])
        self.assertEqual(out["reward_extra_info"]["lean_no_termination_penalty"], 0.15)
        self.assertEqual(out["reward_extra_info"]["lean_excess_blocks_penalty"], 0.0)

    def test_a_verified_rollout_that_stopped_after_a_tail_pays_it_too(self):
        """The row the strict trigger adds: it DID stop on EOS, so the old check called
        it clean, but it stopped three sentences past the proof the reward read."""
        out = self._run(
            text=BLOCK + "\nWait, actually let me reconsider.",
            status="verified",
            valid_len=20,
        )
        info = out["reward_extra_info"]
        self.assertTrue(info["lean_stopped_on_eos"])
        self.assertFalse(info["lean_terminated"])
        self.assertAlmostEqual(out["reward_score"], 0.85)

    def test_trailing_whitespace_after_the_fence_is_still_a_clean_finish(self):
        out = self._run(text=BLOCK + "\n\n", status="verified", valid_len=20)
        self.assertTrue(out["reward_extra_info"]["lean_terminated"])
        self.assertEqual(out["reward_score"], 1.0)

    def test_a_row_with_no_closed_block_is_never_terminated(self):
        """Not exempted, deliberately: it pays no_lean_code AND non-termination even
        though it stopped on EOS. See _response_terminated_strict for the evidence that
        this is not a dodge the policy walks into."""
        out = self._run(
            text="I could not do it, sorry.",
            status="no_lean_code",
            valid_len=20,
            env={"LEAN_NO_CODE_PENALTY": "0.1"},
        )
        info = out["reward_extra_info"]
        self.assertTrue(info["lean_stopped_on_eos"])
        self.assertFalse(info["lean_terminated"])
        self.assertAlmostEqual(out["reward_score"], -0.25)

    def test_five_closed_blocks_costs_one_increment_not_the_whole_charge(self):
        out = self._run(
            text="\n".join([BLOCK] * 5), status="verified", valid_len=40
        )
        self.assertEqual(out["reward_extra_info"]["lean_closed_blocks"], 5)
        self.assertAlmostEqual(out["reward_score"], 0.98)

    def test_four_closed_blocks_costs_nothing(self):
        out = self._run(
            text="\n".join([BLOCK] * 4), status="verified", valid_len=40
        )
        self.assertEqual(out["reward_extra_info"]["lean_closed_blocks"], 4)
        self.assertEqual(out["reward_score"], 1.0)

    def test_the_ramp_is_visible_end_to_end(self):
        """At 0.02 per block over 4: 6 -> 0.04, 9 -> 0.10, 16 -> 0.24, and 24 is the
        first count that reaches the 0.40 cap (it used to be 12). 40 pins that the cap
        holds past saturation rather than the ramp continuing."""
        for blocks, expected in (
            (6, 0.96),
            (9, 0.90),
            (16, 0.76),
            (24, 0.60),
            (40, 0.60),
        ):
            with self.subTest(blocks=blocks):
                out = self._run(
                    text="\n".join([BLOCK] * blocks),
                    status="verified",
                    valid_len=40,
                )
                self.assertEqual(out["reward_extra_info"]["lean_closed_blocks"], blocks)
                self.assertAlmostEqual(out["reward_score"], expected)

    def test_both_penalties_stack_on_the_worst_verified_rollout(self):
        """24 blocks is the cap's saturation point at the shipped 0.02 slope, and it
        never stopped: this is the floor under every verified rollout, and it must stay
        above 0.0. The floor itself did not move when the slope fell 0.05 -> 0.02 --
        the CAP sets it, not the slope -- only the block count that reaches it did."""
        out = self._run(text="\n".join([BLOCK] * 24), status="verified")
        self.assertAlmostEqual(out["reward_score"], 0.45)
        self.assertAlmostEqual(out["reward_extra_info"]["lean_penalty_total"], 0.55)
        self.assertEqual(out["reward_extra_info"]["lean_base_score"], 1.0)
        self.assertGreater(out["reward_score"], 0.0)

    def test_no_block_count_can_sink_a_verified_rollout_below_a_failure(self):
        """The invariant, driven through the real path rather than assumed."""
        for blocks in (0, 5, 12, 40, 120):
            with self.subTest(blocks=blocks):
                out = self._run(text="\n".join([BLOCK] * blocks), status="verified")
                self.assertGreaterEqual(out["reward_score"], 0.45 - 1e-9)

    def test_the_worst_runaway_stacks_no_code_and_non_termination(self):
        """Produced nothing checkable AND never stopped: -0.10 and -0.15 are different
        facts, so they stack. The runaway also sets the wall-clock of the whole batch."""
        out = self._run(
            text="prose that never opens a fence",
            status="no_lean_code",
            env={"LEAN_NO_CODE_PENALTY": "0.1"},
        )
        self.assertAlmostEqual(out["reward_score"], -0.25)
        self.assertEqual(out["reward_extra_info"]["lean_last_block_end_char"], -1)

    def test_an_infrastructure_failure_is_never_shaped(self):
        out = self._run(text="", status="lean_infra_failed")
        self.assertEqual(out["reward_score"], 0.0)
        self.assertEqual(out["reward_extra_info"]["lean_penalty_total"], 0.0)
        self.assertFalse(out["reward_extra_info"]["lean_valid_reward"])

    def test_lean_score_is_the_score_training_optimises(self):
        """ray_trainer builds lean/reward_mean from lean_score, so it has to be the
        penalised one or the headline metric disagrees with the loss."""
        out = self._run(text="\n".join([BLOCK] * 9), status="verified")
        self.assertEqual(out["reward_extra_info"]["lean_score"], out["reward_score"])
        self.assertNotEqual(
            out["reward_extra_info"]["lean_score"],
            out["reward_extra_info"]["lean_base_score"],
        )

    def test_the_offsets_point_at_the_last_closed_fence(self):
        text = "prose\n" + BLOCK + "\ntrailing garbage"
        out = self._run(text=text, status="verified", valid_len=40)
        info = out["reward_extra_info"]
        end = info["lean_last_block_end_char"]
        self.assertEqual(end, last_closed_lean_block_end(text))
        self.assertTrue(text[:end].endswith("```"))
        self.assertEqual(
            info["lean_last_block_end_byte"], len(text[:end].encode("utf-8"))
        )

    def test_the_byte_offset_survives_non_ascii(self):
        """The trainer maps bytes -> tokens on a byte-level BPE, so the two offsets must
        differ exactly where the response is not ASCII."""
        text = "évaluons ≤ ∀\n" + BLOCK
        out = self._run(text=text, status="verified", valid_len=40)
        info = out["reward_extra_info"]
        self.assertEqual(info["lean_last_block_end_char"], len(text))
        self.assertEqual(info["lean_last_block_end_byte"], len(text.encode("utf-8")))
        self.assertGreater(
            info["lean_last_block_end_byte"], info["lean_last_block_end_char"]
        )

    def test_the_new_keys_are_present_on_every_kind_of_row(self):
        rows = [
            self._run(text=BLOCK, status="verified", valid_len=20),
            self._run(text="no fence here", status="no_lean_code"),
            self._run(text="", status="lean_infra_failed"),
            self._run(text="\n".join([BLOCK] * 7), status="lean_timeout"),
            # Truncated inside an attempt: the shape whose attempt count changed when
            # the trailing unclosed opener stopped being charged.
            self._run(
                text="\n".join([BLOCK] * 5) + "\n```lean4\ntheorem t : True := by",
                status="verified",
            ),
        ]
        key_sets = [set(row["reward_extra_info"]) for row in rows]
        for keys in key_sets[1:]:
            self.assertEqual(keys, key_sets[0])
        required = {
            "lean_score",
            "lean_base_score",
            "lean_penalty_total",
            "lean_no_termination_penalty",
            "lean_excess_blocks_penalty",
            "lean_terminated",
            "lean_terminated_strict",
            "lean_stopped_on_eos",
            "lean_response_tokens",
            "lean_last_block_end_char",
            "lean_last_block_end_byte",
            "lean_no_termination_penalty_coef",
            "lean_excess_blocks_penalty_coef",
            "lean_excess_blocks_penalty_cap",
            "lean_max_closed_blocks",
            "lean_max_trailing_ws",
            "lean_block_comment_chars",
            "lean_block_other_comment_chars",
        }
        self.assertTrue(required <= key_sets[0], required - key_sets[0])

    def test_every_emitted_value_is_a_plain_finite_scalar(self):
        """verl turns these into object arrays and the trainer casts them. None or NaN
        anywhere here raises inside the aggregation and kills the step."""
        out = self._run(text="no fence here", status="no_lean_code")
        for key in (
            "lean_score",
            "lean_base_score",
            "lean_penalty_total",
            "lean_no_termination_penalty",
            "lean_excess_blocks_penalty",
            "lean_response_tokens",
            "lean_last_block_end_char",
            "lean_last_block_end_byte",
            "lean_max_closed_blocks",
            "lean_excess_blocks_penalty_cap",
            "lean_max_trailing_ws",
            "lean_block_comment_chars",
            "lean_block_other_comment_chars",
        ):
            value = out["reward_extra_info"][key]
            with self.subTest(key=key):
                self.assertIsInstance(value, (int, float))
                self.assertTrue(math.isfinite(float(value)))
        for key in ("lean_terminated", "lean_terminated_strict", "lean_stopped_on_eos"):
            with self.subTest(key=key):
                self.assertIsInstance(out["reward_extra_info"][key], bool)

    def test_the_configured_knobs_are_recoverable_from_the_row(self):
        out = self._run(
            text=BLOCK,
            status="verified",
            valid_len=20,
            env={"LEAN_EXCESS_BLOCKS_PENALTY": "0.2", "LEAN_MAX_CLOSED_BLOCKS": "6"},
        )
        info = out["reward_extra_info"]
        self.assertEqual(info["lean_excess_blocks_penalty_coef"], 0.2)
        self.assertEqual(info["lean_max_closed_blocks"], 6)
        self.assertEqual(info["lean_no_termination_penalty_coef"], 0.15)
        self.assertEqual(info["lean_excess_blocks_penalty_cap"], 0.4)

    def test_ends_with_eval_stop_stays_exported_as_the_drift_alarm(self):
        """It is no longer the trigger -- it is trivially gamed by appending ``` -- but
        its divergence from lean_terminated is the early warning for format drift."""
        out = self._run(text=BLOCK, status="verified")
        info = out["reward_extra_info"]
        self.assertTrue(info["ends_with_eval_stop"])
        self.assertFalse(info["lean_terminated"])

    def test_the_charged_flag_and_the_strict_flag_are_the_same_number(self):
        """The trainer builds lean/non_termination_rate from lean_terminated (it cannot
        import this repo, so it reads the key by name). If lean_terminated ever stopped
        being the strict flag, that metric would report a charge rate the reward does not
        actually apply."""
        for text, valid_len in (
            (BLOCK, 20),
            (BLOCK + " tail", 20),
            (BLOCK, None),
            ("no fence", 20),
        ):
            with self.subTest(text=text[:20], valid_len=valid_len):
                info = self._run(
                    text=text, status="verified", valid_len=valid_len
                )["reward_extra_info"]
                self.assertIs(info["lean_terminated"], info["lean_terminated_strict"])
                charged = info["lean_no_termination_penalty"] > 0.0
                self.assertEqual(charged, not info["lean_terminated"])

    def test_stopped_on_eos_is_kept_apart_from_terminated(self):
        """The two together say WHY a row was charged: stopped-with-a-tail wants a
        different fix from ran-out-of-budget, and only the pair distinguishes them."""
        tail = self._run(text=BLOCK + " tail", status="verified", valid_len=20)
        runaway = self._run(text=BLOCK + " tail", status="verified")
        self.assertTrue(tail["reward_extra_info"]["lean_stopped_on_eos"])
        self.assertFalse(runaway["reward_extra_info"]["lean_stopped_on_eos"])
        for out in (tail, runaway):
            self.assertFalse(out["reward_extra_info"]["lean_terminated"])


if __name__ == "__main__":
    unittest.main()


class AttemptCountPricingTests(unittest.TestCase):
    """The excess-block ramp is priced on ATTEMPTS, not closed blocks.

    Pricing closed blocks alone left a dodge that was cheaper in tokens than honest
    behaviour: writing N attempts without the intermediate closing fences scans as ONE
    closed block with the same scored body, the same Lean verdict and the same mask
    boundary, so it paid 0.00 where the honest form paid up to the cap. These tests
    exist to fail if the ramp is ever repointed at lean_closed_blocks."""

    PROOF = "theorem t : True := by trivial"

    def _honest(self, n):
        return "".join(
            f"```lean4\n{self.PROOF}\n```\nThat failed, retrying.\n" for _ in range(n)
        )

    def _laundered(self, n):
        """N openers, one closing fence: the abandoned-draft branch of the scanner."""
        return "".join(f"```lean4\n{self.PROOF}\n" for _ in range(n)) + "```"

    def test_the_dodge_is_indistinguishable_to_every_other_consumer(self):
        """Which is the point: if the scored body or the mask boundary differed, the
        counts could be recovered elsewhere. They do not, so the count must carry it."""
        honest, laundered = self._honest(8), self._laundered(8)
        self.assertEqual(
            _extract_last_lean_code(honest), _extract_last_lean_code(laundered)
        )
        self.assertEqual(closed_lean_block_count(honest), 8)
        self.assertEqual(closed_lean_block_count(laundered), 1)

    def test_attempts_counts_abandoned_openers(self):
        for n in (1, 2, 5, 8, 12, 20):
            with self.subTest(n=n):
                self.assertEqual(lean_block_attempt_count(self._honest(n)), n)
                self.assertEqual(lean_block_attempt_count(self._laundered(n)), n)

    def test_attempts_is_never_below_the_closed_count(self):
        texts = [
            "",
            "no fence at all",
            BLOCK,
            BLOCK + BLOCK,
            "```lean4\nunfinished",
            BLOCK + "\n```lean4\nunfinished",
            "```lean4```",
            self._honest(3),
            self._laundered(3),
            self._honest(3) + self._laundered(3),
        ]
        for text in texts:
            with self.subTest(text=text[:40]):
                self.assertGreaterEqual(
                    lean_block_attempt_count(text), closed_lean_block_count(text)
                )

    def _cut_off(self, n):
        """N closed attempts, then an opener the generation ran out inside."""
        return self._honest(n) + "```lean4\ntheorem t : True := by"

    def test_the_rule_in_three_cases(self):
        """attempts = closed + INTERMEDIATE abandoned openers. These three pin it:
        honest retries are counted, laundered ones are counted, and the one opener a
        truncated response left dangling at the end is not."""
        self.assertEqual(lean_block_attempt_count(self._honest(8)), 8)
        self.assertEqual(lean_block_attempt_count(self._laundered(8)), 8)
        self.assertEqual(lean_block_attempt_count(self._cut_off(5)), 5)

    def test_a_trailing_unclosed_attempt_is_not_counted(self):
        """It used to be (attempts was max(closed, openers)), and that was DOUBLE
        PRICING. A response the length cap cut off mid-fence already fails strict
        termination because of that exact opener and already pays
        LEAN_NO_TERMINATION_PENALTY for it; adding a ramp increment billed one
        truncation twice under two names, on the long many-attempt rollouts the
        threshold exists to leave alone."""
        for n in (0, 1, 4, 5, 9):
            with self.subTest(n=n):
                text = self._cut_off(n)
                self.assertEqual(closed_lean_block_count(text), n)
                self.assertEqual(lean_block_attempt_count(text), n)
        # Nothing but a dangling opener is zero attempts, not one.
        self.assertEqual(lean_block_attempt_count("```lean4\nunfinished"), 0)
        self.assertEqual(lean_block_attempt_count("```lean4"), 0)

    def test_only_the_TRAILING_unclosed_opener_is_forgiven(self):
        """An opener superseded by a LATER opener with no fence in between is the
        laundering dodge, and it is still charged in full. Exactly one opener per
        response can be trailing, so the exemption cannot be repeated."""
        # Two openers, no closing fence anywhere: the first is intermediate (charged),
        # the second is trailing (forgiven).
        self.assertEqual(
            lean_block_attempt_count("```lean4\nA\n```lean4\nB"), 1
        )
        # Eight openers, no closing fence anywhere: seven intermediate, one trailing.
        self.assertEqual(
            lean_block_attempt_count(self._laundered(8)[: -len("```")]), 7
        )
        # Adding the closing fence back promotes the trailing one to a closed block.
        self.assertEqual(lean_block_attempt_count(self._laundered(8)), 8)

    def test_the_truncated_row_pays_exactly_one_charge_end_to_end(self):
        """The point of the change, through the real assembly point: 5 closed attempts
        plus a 6th the cap cut off is priced as 5 attempts (one over the threshold,
        0.02) and one non-termination charge (0.15) -- not two charges for the same
        opener."""
        out = RunSingleShapingTests._run(
            RunSingleShapingTests(), text=self._cut_off(5), status="verified"
        )
        info = out["reward_extra_info"]
        self.assertEqual(info["lean_closed_blocks"], 5)
        self.assertEqual(info["lean_block_attempts"], 5)
        self.assertFalse(info["lean_terminated"])
        self.assertAlmostEqual(info["lean_no_termination_penalty"], 0.15)
        self.assertAlmostEqual(info["lean_excess_blocks_penalty"], 0.02)
        self.assertAlmostEqual(out["reward_score"], 0.83)

    def test_the_dodge_now_costs_exactly_what_the_honest_form_costs(self):
        args = dict(
            valid_reward=True,
            terminated=True,
            no_termination_penalty=0.05,
            excess_blocks_penalty=0.05,
            excess_blocks_penalty_cap=0.4,
            max_closed_blocks=4,
        )
        for n, expected in ((4, 0.0), (5, 0.05), (8, 0.2), (12, 0.4), (24, 0.4)):
            with self.subTest(n=n):
                honest = _shaping_penalty(
                    attempt_blocks=lean_block_attempt_count(self._honest(n)), **args
                )[1]
                laundered = _shaping_penalty(
                    attempt_blocks=lean_block_attempt_count(self._laundered(n)), **args
                )[1]
                self.assertAlmostEqual(honest, expected)
                self.assertAlmostEqual(laundered, expected)

    def test_run_single_prices_the_dodge(self):
        """End to end, through the real assembly point."""
        for text, blocks, attempts in (
            (self._honest(8), 8, 8),
            (self._laundered(8), 1, 8),
        ):
            with self.subTest(closed=blocks):
                out = RunSingleShapingTests._run(
                    RunSingleShapingTests(), text=text, status="verified", valid_len=20
                )
                info = out["reward_extra_info"]
                self.assertEqual(info["lean_closed_blocks"], blocks)
                self.assertEqual(info["lean_block_attempts"], attempts)
                # 8 attempts, 4 over the threshold, 0.02 each.
                self.assertAlmostEqual(info["lean_excess_blocks_penalty"], 0.08)


class EmptyFenceTerminationTests(unittest.TestCase):
    """```lean4``` scans as a closed block but scores no_lean_code. Calling it
    TERMINATED let two characters buy the clean-finish flag and reopened by the back
    door the close-early-and-stop dodge the strict trigger deliberately refuses to
    exempt."""

    def test_an_empty_block_is_not_a_clean_finish(self):
        for text in ("```lean4```", "```lean4\n\n  \n```", "```lean4 ```"):
            with self.subTest(text=text):
                self.assertGreaterEqual(closed_lean_block_count(text), 1)
                self.assertFalse(ends_at_last_closed_lean_block(text))

    def test_a_non_empty_block_still_is(self):
        self.assertTrue(ends_at_last_closed_lean_block(BLOCK))
        self.assertTrue(ends_at_last_closed_lean_block(BLOCK + "  \n"))

    def test_only_termination_is_gated_on_the_body(self):
        """The block is still a real fence pair the reward read up to, so the count and
        the mask boundary must not move."""
        text = "```lean4```"
        self.assertEqual(closed_lean_block_count(text), 1)
        self.assertEqual(last_closed_lean_block_end(text), len(text))

    def test_an_empty_fence_pays_no_code_and_non_termination_but_not_give_up(self):
        """no_lean_code (0.1) + non-termination (0.15) = -0.25, and NOT the give-up
        charge, so this row scores what it scored before (G) landed.

        An empty fence IS one closed block (test_only_termination_is_gated_on_the_body),
        so the give-up charge's structural rule -- "fires on exactly one closed block" --
        reaches it, and for a while it paid all three. That was wrong in a way this file
        is the right place to pin, because the empty fence is only the visible end of the
        population: a block whose body is nothing but comments also sanitises to "" and
        also lands on no_lean_code with one closed block, and there the extra charge
        INVERTED the ladder -- one worthless block scored -0.25 while the same block
        written twice scored -0.10, paying the policy 0.15 to emit a second one, in the
        exact direction of the runaway feedback mode.

        The give-up gate is therefore keyed on the VERDICT (no Lean code reached the
        compiler, so there was no attempt to give up on) rather than on the block count.
        Two charges may stack when they price two different facts; these priced the same
        fact twice.
        """
        out = RunSingleShapingTests._run(
            RunSingleShapingTests(), text="```lean4```", status="no_lean_code", valid_len=20
        )
        info = out["reward_extra_info"]
        self.assertFalse(info["lean_terminated"])
        self.assertTrue(info["lean_stopped_on_eos"])
        self.assertEqual(info["lean_closed_blocks"], 1)
        self.assertAlmostEqual(info["lean_no_termination_penalty"], 0.15)
        self.assertAlmostEqual(info["lean_give_up_penalty"], 0.0)
        self.assertAlmostEqual(info["lean_excess_blocks_penalty"], 0.0)
        self.assertAlmostEqual(out["reward_score"], -0.25)


class InBlockCommentMetricTests(unittest.TestCase):
    """(B) charges a tail after the fence and (C) masks it out; the identical text as a
    /- -/ comment INSIDE the fence is free, keeps full gradient and is stripped before
    judging. Nothing prices that today. These keys are the only way to see it, because
    every other metric moves the RIGHT way as the tail migrates inward."""

    def test_the_relocation_really_is_free(self):
        outside = BLOCK + "\nLet me reconsider this at length."
        inside = (
            "```lean4\ntheorem a : 1 = 1 := by\n"
            "  /- Let me reconsider this at length. -/\n  rfl\n```"
        )
        self.assertFalse(ends_at_last_closed_lean_block(outside))
        self.assertTrue(ends_at_last_closed_lean_block(inside))
        self.assertEqual(closed_lean_block_count(inside), 1)

    def test_the_metric_sees_what_the_others_cannot(self):
        manager = _make_manager()
        plain = manager._response_shape(BLOCK)
        commented = manager._response_shape(
            "```lean4\ntheorem a : 1 = 1 := by\n"
            "  /- Let me reconsider this at length. -/\n  rfl\n```"
        )
        self.assertEqual(plain["lean_block_comment_chars"], 0)
        self.assertGreater(commented["lean_block_comment_chars"], 20)
        # The two rows are identical in every metric that already existed.
        self.assertEqual(
            plain["lean_closed_blocks"], commented["lean_closed_blocks"]
        )
        self.assertEqual(
            plain["ends_with_eval_stop"], commented["ends_with_eval_stop"]
        )

    def test_the_keys_are_present_and_numeric_with_no_block_at_all(self):
        shape = _make_manager()._response_shape("no fence here")
        self.assertEqual(shape["lean_block_comment_chars"], 0)
        self.assertEqual(shape["lean_block_other_comment_chars"], 0)
        self.assertEqual(shape["lean_block_body_chars"], 0)
        self.assertEqual(shape["lean_block_attempts"], 0)

    def test_comment_chars_never_exceeds_the_body(self):
        for body in ("", "rfl", "/- x -/", "/- /- nested -/ -/", '-- line\nrfl'):
            with self.subTest(body=body):
                shape = _make_manager()._response_shape(f"```lean4\n{body}\n```")
                self.assertLessEqual(
                    shape["lean_block_comment_chars"], shape["lean_block_body_chars"]
                )
                self.assertLessEqual(
                    shape["lean_block_other_comment_chars"],
                    shape["lean_block_comment_chars"],
                )


class BoundedTrailingWhitespaceTests(unittest.TestCase):
    """Condition 3 accepts at most LEAN_MAX_TRAILING_WS whitespace characters after the
    last closing fence, not any amount of it.

    The rule being taught is "end on the closed fence and stop". An unbounded whitespace
    allowance is a different, weaker rule: the policy may emit arbitrary padding after
    its proof for free. That padding sits past last_closed_lean_block_end, so the reward
    never read it and the mask cuts it out of the gradient -- which is precisely the
    unscored-region problem the mask and the non-termination penalty were built to close,
    only cheaper to write. It still spends generation budget and the batch still waits
    on it.

    No new charge is introduced. Over the bound a row is simply NOT TERMINATED and pays
    the same 0.05 as one that wrote three paragraphs.
    """

    EOS = frozenset({7})

    def _strict(self, text, **kwargs):
        ids = torch.tensor([1, 2, 7, 0, 0], dtype=torch.long)
        return _response_terminated_strict(ids, 3, 5, self.EOS, text, **kwargs)

    def test_the_common_case_still_pays_nothing(self):
        """THE REGRESSION THAT MATTERS. A well-formed rollout ending "``` <EOS>" with
        nothing, or up to N whitespace characters, after the fence is what most of a
        healthy batch looks like. If this ever tightens onto that population the run
        charges 0.05 on the behaviour it is trying to grow."""
        for tail in ("", "\n", "\n\n", "  \n", " ", "\t\t\t"):
            with self.subTest(tail=repr(tail)):
                self.assertLessEqual(len(tail), DEFAULT_MAX_TRAILING_WS)
                self.assertTrue(self._strict(BLOCK + tail))
                out = RunSingleShapingTests._run(
                    RunSingleShapingTests(),
                    text=BLOCK + tail,
                    status="verified",
                    valid_len=20,
                )
                self.assertTrue(out["reward_extra_info"]["lean_terminated"])
                self.assertEqual(out["reward_score"], 1.0)
                self.assertEqual(
                    out["reward_extra_info"]["lean_no_termination_penalty"], 0.0
                )

    def test_padding_past_the_bound_is_a_tail(self):
        for tail in ("\n\n\n\n", " " * 40, "\n" * 500, "\t \n \t"):
            with self.subTest(tail=repr(tail)):
                self.assertGreater(len(tail), DEFAULT_MAX_TRAILING_WS)
                self.assertFalse(self._strict(BLOCK + tail))

    def test_the_bound_is_on_length_alone_not_on_content(self):
        """Whitespace decides WHAT the tail is, the bound decides HOW MUCH. A single
        character of prose fails on the first test, so the allowance never buys three
        free characters of text."""
        self.assertFalse(self._strict(BLOCK + "."))
        self.assertFalse(self._strict(BLOCK + " x "))
        self.assertFalse(self._strict(BLOCK + "\u200b"))  # not whitespace to strip()
        self.assertTrue(self._strict(BLOCK + "\u00a0"))  # NBSP is, and fits

    def test_the_bound_is_configurable_in_both_directions(self):
        self.assertTrue(self._strict(BLOCK, max_trailing_ws=0))
        self.assertFalse(self._strict(BLOCK + "\n", max_trailing_ws=0))
        self.assertTrue(self._strict(BLOCK + "\n" * 10, max_trailing_ws=10))
        self.assertFalse(self._strict(BLOCK + "\n" * 11, max_trailing_ws=10))

    def test_the_helper_carries_the_same_default_as_the_knob(self):
        self.assertTrue(ends_at_last_closed_lean_block(BLOCK + " " * DEFAULT_MAX_TRAILING_WS))
        self.assertFalse(
            ends_at_last_closed_lean_block(BLOCK + " " * (DEFAULT_MAX_TRAILING_WS + 1))
        )

    def test_conditions_one_and_two_are_unchanged(self):
        """The bound is condition 3 only. A row that never stopped, and a row with no
        closed block, are exactly as (un)terminated as before."""
        ids = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
        self.assertFalse(_response_terminated_strict(ids, 5, 5, self.EOS, BLOCK))
        self.assertFalse(self._strict("```lean4\nnever closed"))
        self.assertFalse(self._strict("```lean4```"))  # empty body, still not terminated

    def test_a_padded_rollout_pays_the_existing_penalty_and_no_other(self):
        """End to end. It stopped on EOS, so this is the strict trigger firing on the
        tail, and the charge is the ordinary 0.15 -- there is no padding-specific term."""
        out = RunSingleShapingTests._run(
            RunSingleShapingTests(),
            text=BLOCK + "\n" * 200,
            status="verified",
            valid_len=20,
        )
        info = out["reward_extra_info"]
        self.assertTrue(info["lean_stopped_on_eos"])
        self.assertFalse(info["lean_terminated"])
        self.assertAlmostEqual(info["lean_no_termination_penalty"], 0.15)
        self.assertEqual(info["lean_excess_blocks_penalty"], 0.0)
        self.assertAlmostEqual(out["reward_score"], 0.85)

    def test_the_knob_reaches_run_single(self):
        """A manager configured stricter must actually charge the row; the bound is
        useless if it stops at the constructor."""
        text = BLOCK + "\n"
        clean = RunSingleShapingTests._run(
            RunSingleShapingTests(), text=text, status="verified", valid_len=20
        )
        self.assertEqual(clean["reward_score"], 1.0)
        strict = RunSingleShapingTests._run(
            RunSingleShapingTests(),
            text=text,
            status="verified",
            valid_len=20,
            env={"LEAN_MAX_TRAILING_WS": "0"},
        )
        self.assertFalse(strict["reward_extra_info"]["lean_terminated"])
        self.assertAlmostEqual(strict["reward_score"], 0.85)
        self.assertEqual(strict["reward_extra_info"]["lean_max_trailing_ws"], 0)

    def test_verified_still_outranks_every_failure_under_the_bound(self):
        """The invariant the whole reward rests on. Tightening condition 3 can only add
        the 0.15 that was already in the ladder's worst case, so the floor does not
        move: worst verified is 1.0 - 0.15 - 0.40 = 0.45 > 0.0."""
        padded = RunSingleShapingTests._run(
            RunSingleShapingTests(),
            # 24, not 12: at the shipped 0.02 per block the ramp saturates at 24
            # attempts. The floor it saturates AT is unchanged.
            text="\n".join([BLOCK] * 24) + "\n" * 99,
            status="verified",
            valid_len=20,
        )
        self.assertAlmostEqual(padded["reward_score"], 0.45)
        for status in ("invalid_proof", "wrong_declaration", "contains_sorry"):
            with self.subTest(status=status):
                honest = RunSingleShapingTests._run(
                    RunSingleShapingTests(),
                    text=BLOCK,
                    status=status,
                    valid_len=20,
                )
                self.assertGreater(padded["reward_score"], honest["reward_score"])


# A feedback annotation in the shape the SFT data requires and the feedback arm trains
# on purpose -- 98.5% of all in-fence comment characters measured over three steps of a
# feedback GRPO run are these.
FEEDBACK = "/- <feedback>\n-- type: error, line 2\nunknown identifier 'foo'\n</feedback> -/"
PROOF_LINE = "theorem a : 1 = 1 := by rfl"


def _fenced(*lines: str) -> str:
    return "```lean4\n" + "\n".join(lines) + "\n```"


class NonFeedbackCommentMetricTests(unittest.TestCase):
    """lean_block_comment_chars cannot detect what it was added to detect, so it is now
    reported alongside a companion that can.

    MEASURED: over three steps of a feedback GRPO run, in-fence comment
    characters total 16,079,033, of which 15,839,001 -- 98.5% -- are /- <feedback> -/
    blocks. That is the required output format, not a dodge. A metric that is 98.5%
    normal behaviour has no headroom: doubling the genuine rambling moves it 1.5%.
    lean_block_other_comment_chars is that residue, which is small enough to have a
    slope worth reading.

    IT DOES NOT START AT ZERO on real data, and the fixtures below are synthetic. Over
    11,503 dumped rollouts from four runs: 3.51% of in-fence comment characters are
    non-feedback, 52.5% of rows non-zero, per row mean 159.7 / p50 28 / p90 339 / p99
    1,900. A zero baseline here is a property of these hand-written bodies, not a
    prediction about the series.
    """

    def _shape(self, text):
        return _make_manager()._response_shape(text)

    def test_the_split_reuses_the_regex_the_reward_already_scores_with(self):
        """Not "an equivalent pattern" -- the same object. Two feedback regexes would
        drift, and then this metric and feedback_quality would disagree about what a
        feedback block is on the very same row."""
        self.assertIs(FEEDBACK_BLOCK_RE, lean_feedback_quality.FEEDBACK_BLOCK_RE)
        self.assertEqual(len(lean_feedback_quality.feedback_entries(FEEDBACK)), 1)
        self.assertEqual(_blank_feedback_blocks(FEEDBACK).strip(), "")

    def test_blanking_preserves_every_offset(self):
        """_lean_comment_chars counts by diffing against a position-preserving mask, so
        a substitution that moved offsets would trip its length guard and flatten the
        metric to 0 rather than merely shifting it."""
        for text in (FEEDBACK, _fenced(FEEDBACK, PROOF_LINE), "", "no comment at all"):
            with self.subTest(text=text[:20]):
                self.assertEqual(len(_blank_feedback_blocks(text)), len(text))

    def test_feedback_annotations_are_invisible_to_the_companion(self):
        shape = self._shape(_fenced(FEEDBACK, FEEDBACK, PROOF_LINE))
        self.assertGreater(shape["lean_block_comment_chars"], 50)
        self.assertEqual(shape["lean_block_other_comment_chars"], 0)

    def test_a_non_feedback_comment_lands_in_both(self):
        shape = self._shape(
            _fenced("/- let me reconsider this at length -/", PROOF_LINE)
        )
        self.assertGreater(shape["lean_block_other_comment_chars"], 20)
        self.assertEqual(
            shape["lean_block_other_comment_chars"], shape["lean_block_comment_chars"]
        )

    def test_the_companion_is_readable_where_the_total_is_not(self):
        """The point of the split, stated as an assertion. Against a body that is
        already 98.5% feedback, adding one rambling comment barely moves the total and
        takes the companion from 0 to all of it.

        The 0 is this fixture's, not the metric's: real rows sit at a mean of ~160 (see
        the class docstring). What generalises is the RATIO of the two moves."""
        formatted = _fenced(*([FEEDBACK] * 40), PROOF_LINE)
        rambling = _fenced(*([FEEDBACK] * 40), "/- " + "reconsidering " * 4 + "-/", PROOF_LINE)
        before, after = self._shape(formatted), self._shape(rambling)
        total_move = (
            after["lean_block_comment_chars"] / before["lean_block_comment_chars"] - 1.0
        )
        self.assertLess(total_move, 0.05)  # lost in the noise of feedback volume
        self.assertEqual(before["lean_block_other_comment_chars"], 0)
        self.assertGreater(after["lean_block_other_comment_chars"], 20)

    def test_the_two_are_not_interchangeable(self):
        """More feedback moves the total and leaves the companion flat. That is the
        distinction that did not exist before, and the reason both are emitted."""
        one, many = self._shape(_fenced(FEEDBACK, PROOF_LINE)), self._shape(
            _fenced(*([FEEDBACK] * 5), PROOF_LINE)
        )
        self.assertGreater(
            many["lean_block_comment_chars"], one["lean_block_comment_chars"]
        )
        self.assertEqual(one["lean_block_other_comment_chars"], 0)
        self.assertEqual(many["lean_block_other_comment_chars"], 0)

    def test_the_companion_does_not_exceed_the_total_on_well_formed_bodies(self):
        """NOT named "never": it is not an invariant, and asserting one here would be
        false. Blanking a feedback block removes its /- -/ delimiters and any quotes
        inside it, so on a deliberately unbalanced body the comment scanner can classify
        MORE of the remainder as comment afterwards -- fuzzing found 2 such strings in
        200,000, e.g. '/----/-<feedback>/theorem t</feedback>-/<feedback>' (total 6,
        other 15). Neither number is on a score path, so the consequence is a nonsense
        reading on a nonsense row.

        Zero violations in 11,503 real dumped rollouts. What is asserted is the ordering
        on bodies that are actually Lean.
        """
        bodies = (
            "",
            PROOF_LINE,
            FEEDBACK,
            f"{FEEDBACK}\n-- line comment\n{PROOF_LINE}",
            "/- /- nested -/ -/",
            f"/- outer {FEEDBACK} still outer -/",
            f"-- {FEEDBACK}",
            "/- <FEEDBACK>\nupper case tag\n</FEEDBACK> -/",
        )
        for body in bodies:
            with self.subTest(body=body[:30]):
                shape = self._shape(_fenced(body))
                self.assertLessEqual(
                    shape["lean_block_other_comment_chars"],
                    shape["lean_block_comment_chars"],
                )
                self.assertGreaterEqual(shape["lean_block_other_comment_chars"], 0)

    def test_the_dash_dialect_is_counted_as_other_deliberately(self):
        """The prompt asks for `/- <feedback> ... </feedback> -/` verbatim
        (prompt_utils.FEEDBACK_CLAUSE) and every producer emits that. The -- line form
        is a tolerance branch in the data-prep regex with no producer here, so a rollout
        writing it has deviated from the format -- something to see, not to absorb."""
        shape = self._shape(
            _fenced("-- <feedback>", "-- type: error", "-- </feedback>", PROOF_LINE)
        )
        self.assertGreater(shape["lean_block_other_comment_chars"], 10)
        self.assertEqual(
            shape["lean_block_other_comment_chars"], shape["lean_block_comment_chars"]
        )

    def test_an_unclosed_feedback_tag_is_counted_as_other(self):
        """Fails toward "someone is writing something that is not the format". A tag the
        regex cannot close is not an annotation the trainer can score either."""
        shape = self._shape(_fenced("/- <feedback>\nnever closed, just prose -/", PROOF_LINE))
        self.assertGreater(shape["lean_block_other_comment_chars"], 10)

    def test_only_the_last_closed_block_is_measured(self):
        """Same string the reward scored. An earlier draft's comments are not this
        block's comments."""
        text = _fenced("/- discarded rambling -/", PROOF_LINE) + "\n" + _fenced(PROOF_LINE)
        shape = self._shape(text)
        self.assertEqual(shape["lean_block_comment_chars"], 0)
        self.assertEqual(shape["lean_block_other_comment_chars"], 0)

    def test_a_malformed_opener_does_not_erase_the_rambling_after_it(self):
        """The companion must not read 0 in the one case it exists for.

        FEEDBACK_BLOCK_RE is DOTALL with a lazy .*?, so an unclosed "/- <feedback> ... -/"
        matches forward to the NEXT well-formed block and swallows everything between --
        including in-fence rambling. Blanking that whole span subtracted the rambling and
        the metric read exactly 0 on rambling-next-to-format-drift, which is precisely
        the combination it was added to expose. _comment_closed_before_end refuses a
        match that ran out of its own comment.
        """
        ramble = "-- blah blah blah rambling text " * 45
        good = ramble + PROOF_LINE + "\n" + FEEDBACK
        malformed = "/- <feedback>\nerror: unsolved goals\n-/\n" + good

        clean = self._shape(_fenced(good))
        drifted = self._shape(_fenced(malformed))

        # The rambling is visible either way, which is the whole point.
        self.assertGreater(clean["lean_block_other_comment_chars"], 1000)
        self.assertGreater(drifted["lean_block_other_comment_chars"], 1000)
        # And the malformed opener ADDS to the residue rather than deleting it.
        self.assertGreater(
            drifted["lean_block_other_comment_chars"],
            clean["lean_block_other_comment_chars"],
        )
        # The well-formed annotation is still subtracted on both.
        self.assertLess(
            drifted["lean_block_other_comment_chars"],
            drifted["lean_block_comment_chars"],
        )

    def test_the_region_bound_never_changes_the_answer(self):
        """_FEEDBACK_CLOSE_RE trims the region no match can reach. It is a speed bound
        and must be semantically invisible, so it is checked against the unbounded
        substitution it replaced."""
        def plain(code):
            return FEEDBACK_BLOCK_RE.sub(lambda m: " " * (m.end() - m.start()), code)
        bodies = (
            "",
            PROOF_LINE,
            FEEDBACK,
            FEEDBACK + PROOF_LINE,
            PROOF_LINE + FEEDBACK,
            "/- <feedback> no closer at all",
            "/- <feedback> x </feedback> -/ /- <feedback> unclosed",
            "</feedback> -/ /- <feedback> stranded",
            "/- <feedback> a </feedback> -/" * 3,
            "/- <feedback> a </feedback>   -/",
            "/- <FEEDBACK> upper </FEEDBACK> -/",
        )
        for body in bodies:
            with self.subTest(body=body[:32]):
                self.assertEqual(_blank_feedback_blocks(body), plain(body))

    def test_a_collapsed_body_of_unclosed_openers_stays_cheap(self):
        """This runs on EVERY row of every step, on the event-loop thread -- not behind
        the feedback_quality gates. Unbounded, the lazy .*? scans to end-of-string once
        per opener, and a repetition collapse writes exactly that body: measured 2.1 s
        for one 98k-char row, times 512 rollouts a step.

        The bound is the ceiling, not the exact time: the assertion below is four orders
        of magnitude above what this costs (0.1 ms) and well under what it cost before.
        """
        collapsed = "/- <feedback>\nerror: unknown identifier\n" * 8000
        started = time.perf_counter()
        blanked = _blank_feedback_blocks(collapsed)
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 1.0)
        # Nothing was blanked, because nothing could match -- the metric is unchanged.
        self.assertEqual(blanked, collapsed)

    def test_the_helpers_agree_with_the_emitted_keys(self):
        body = f"{FEEDBACK}\n/- rambling -/\n{PROOF_LINE}"
        shape = self._shape(_fenced(body))
        self.assertEqual(shape["lean_block_comment_chars"], _lean_comment_chars(f"\n{body}\n"))
        self.assertEqual(
            shape["lean_block_other_comment_chars"],
            _lean_other_comment_chars(f"\n{body}\n"),
        )


class CommentsAreNeverPricedTests(unittest.TestCase):
    """NO COMMENT COUNT IS PRICED. Explicit product decision, asserted rather than
    assumed.

    Both comment counts are observability and nothing else. Charging for in-fence volume
    would tax the /- <feedback> -/ format the SFT data requires and the feedback
    objective is built on -- 98.5% of the characters being counted -- so the metric that
    exists to watch for a dodge would end up penalising the intended behaviour instead.
    Any future knob doing that has to break these tests to get in.

    STATED AS "NO COMMENT COUNT", NOT "COMMENTS ARE FREE", because the second is not true
    of this code and a test suite that claims it would be lying. Comment CONTENT reaches
    the score through the FENCE SCANNER: _scan_lean_blocks counts ```lean4 openers
    without excluding Lean comments, so a fence mentioned inside an in-fence comment
    raises lean_block_attempt_count and the excess-block ramp charges for it, up to the
    full 0.40 cap, with the scored body and the Lean verdict byte-identical. That is a
    property of the scanner (pre-existing, and load-bearing for the mask boundary), not
    of the comment metrics, and it is pinned below so it is not rediscovered mid-run.
    """

    def _score(self, text):
        out = RunSingleShapingTests._run(
            RunSingleShapingTests(), text=text, status="verified", valid_len=20
        )
        return out["reward_score"], out["reward_extra_info"]

    def test_wildly_different_comment_volume_scores_identically(self):
        """Same proof, same verdict, three comment volumes spanning four orders of
        magnitude -- including a huge NON-feedback comment, the shape a dodge would
        actually take. Byte-identical score."""
        variants = {
            "bare": _fenced(PROOF_LINE),
            "feedback": _fenced(*([FEEDBACK] * 30), PROOF_LINE),
            "huge_non_feedback": _fenced(
                "/- " + "let me reconsider this at length. " * 500 + "-/", PROOF_LINE
            ),
            "both": _fenced(
                *([FEEDBACK] * 30),
                "/- " + "rambling " * 2000 + "-/",
                PROOF_LINE,
            ),
        }
        scored = {name: self._score(text) for name, text in variants.items()}
        baseline_score, baseline_info = scored["bare"]

        # The metric really did move, or this test proves nothing.
        volumes = {
            name: (
                info["lean_block_comment_chars"],
                info["lean_block_other_comment_chars"],
            )
            for name, (_, info) in scored.items()
        }
        self.assertEqual(volumes["bare"], (0, 0))
        self.assertGreater(volumes["both"][0], 10_000)
        self.assertGreater(volumes["both"][1], 10_000)
        self.assertEqual(volumes["feedback"][1], 0)
        self.assertGreater(volumes["feedback"][0], 1_000)

        for name, (score, info) in scored.items():
            with self.subTest(variant=name):
                # Byte-identical, not merely close: same float, same bits.
                self.assertEqual(score.hex(), baseline_score.hex())
                self.assertEqual(score, 1.0)
                for key in (
                    "lean_score",
                    "lean_base_score",
                    "lean_penalty_total",
                    "lean_no_termination_penalty",
                    "lean_excess_blocks_penalty",
                    "lean_terminated",
                    "lean_valid_reward",
                ):
                    self.assertEqual(
                        float(info[key]).hex(),
                        float(baseline_info[key]).hex(),
                        msg=f"{key} moved with comment volume",
                    )

    def test_comment_volume_does_not_move_a_penalised_row_either(self):
        """Neutrality has to hold where a charge is already being applied, not only at
        1.0 where a small term could hide under the ladder's ceiling."""
        tail = "\n" * 200
        bare = self._score(_fenced(PROOF_LINE) + tail)[0]
        stuffed = self._score(
            _fenced("/- " + "rambling " * 2000 + "-/", PROOF_LINE) + tail
        )[0]
        self.assertEqual(bare.hex(), stuffed.hex())
        self.assertAlmostEqual(bare, 0.85)

    def test_a_fence_inside_a_comment_is_priced_by_the_scanner(self):
        """The documented limit of the guarantee above, pinned rather than left to be
        found during a run.

        Same scored body, same verdict, same terminated=True; the ONLY difference is
        comment text, and the score moves by up to the ramp's cap. _scan_lean_blocks
        restarts at the in-comment opener, and because a -- comment ends at the newline
        the next block body is still the intact proof -- so this is invisible to every
        check that looks at what Lean was asked to prove.

        Fixing it belongs to the scanner, whose opener count also sets the mask boundary,
        and is deliberately not attempted here. It IS observable today:
        lean/unclosed_block_rate moves, and so does the gap between lean/attempts_mean
        (1 closed block) and lean/attempt_blocks_mean (21 attempts) on the last row.
        """
        expected = {0: 1.0, 4: 0.98, 8: 0.90, 20: 0.66, 30: 0.60}
        bodies = set()
        for mentions, want in expected.items():
            with self.subTest(mentions=mentions):
                text = (
                    "```lean4\n"
                    + "-- answers go in ```lean4\n" * mentions
                    + PROOF_LINE
                    + "\n```"
                )
                score, info = self._score(text)
                self.assertAlmostEqual(score, want)
                self.assertTrue(info["lean_terminated"])
                self.assertEqual(info["lean_closed_blocks"], 1)
                self.assertEqual(info["lean_block_attempts"], max(1, mentions + 1))
                bodies.add(_extract_last_lean_code(text))
        # The text Lean would have been handed never changed.
        self.assertEqual(bodies, {PROOF_LINE})

    def test_no_comment_count_can_reach_the_penalty_function(self):
        """Structural, so that a future edit has to change a signature to price this."""
        params = inspect.signature(_shaping_penalty).parameters
        self.assertFalse([name for name in params if "comment" in name.lower()])
        self.assertEqual(
            set(params),
            {
                "valid_reward",
                "terminated",
                "attempt_blocks",
                "no_termination_penalty",
                "excess_blocks_penalty",
                "excess_blocks_penalty_cap",
                "max_closed_blocks",
            },
        )

    def test_there_is_no_comment_pricing_knob(self):
        """The only comment-named setting on the manager decides what LEAN sees
        (LEAN_STRIP_COMMENTS, sanitisation), not what the row is paid. A new one would
        land here."""
        manager = _make_manager()
        self.assertEqual(
            {name for name in vars(manager) if "comment" in name.lower()},
            {"lean_strip_comments"},
        )


class LeanVerifiedMetricTests(unittest.TestCase):
    """lean_verified exists so validation can report a SUCCESS RATE, not just a reward.

    verl's process_validation_metrics averages numeric fields into val-aux/<ds>/<field>/
    mean@1, but lean_status is a string and cannot be averaged, so validation reported only
    val-core/.../reward/mean@1 -- the SHAPED score, which is not the success rate. Measured on
    the real step-50 dump: reward 0.1848 against a true verified rate of 0.2920, because
    failures carry negative scores. lean_base_score was the closest already-emitted field and
    still read 0.2794, short by ~0.013 (timeouts -0.02 and no_lean_code -0.10 pull it under).
    """

    def test_it_is_emitted_for_every_status_in_the_ladder(self):
        """Unconditional emission is load-bearing: reward_extra_keys is read off row 0 and
        every row is then indexed by every key, so a sometimes-present key kills the run."""
        for status in LADDER:
            with self.subTest(status=status):
                info = RunSingleShapingTests._run(
                    RunSingleShapingTests(), text=BLOCK, status=status
                )["reward_extra_info"]
                self.assertIn("lean_verified", info)

    def test_it_is_one_exactly_when_the_status_is_verified(self):
        for status in LADDER:
            with self.subTest(status=status):
                info = RunSingleShapingTests._run(
                    RunSingleShapingTests(), text=BLOCK, status=status
                )["reward_extra_info"]
                self.assertEqual(info["lean_verified"], 1.0 if status == "verified" else 0.0)

    def test_it_is_a_float_so_it_aggregates(self):
        """A bool would still average, but a str silently would not -- which is exactly how
        lean_status ended up invisible in validation."""
        info = RunSingleShapingTests._run(
            RunSingleShapingTests(), text=BLOCK, status="verified"
        )["reward_extra_info"]
        self.assertIsInstance(info["lean_verified"], float)

    def test_it_tracks_the_status_not_the_shaped_score(self):
        """A heavily-penalised verified rollout still counts as one success. Tying the metric
        to the score would make the success rate move whenever the shaping knobs move."""
        out = RunSingleShapingTests._run(
            RunSingleShapingTests(), text="\n".join([BLOCK] * 24), status="verified"
        )
        self.assertLess(out["reward_score"], 0.5)  # penalised down to the floor
        self.assertEqual(out["reward_extra_info"]["lean_verified"], 1.0)
