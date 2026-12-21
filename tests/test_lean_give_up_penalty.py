"""(G) The give-up penalty: what it costs to stop after ONE failed attempt.

The excess-block ramp prices grinding out attempt after attempt. Nothing priced the
opposite failure, and the measurements say the opposite failure is the common one.

Over 25 steps of a feedback GRPO run (6,656 rollouts, group size 8):

  * 16.4% of ALL rollouts are "failed, exactly one closed ```lean4 block, never opened a
    second", and 100% of them terminate cleanly. Before this knob they paid NOTHING: no
    non-termination charge (they stopped at their proof), no ramp (it starts above
    LEAN_MAX_CLOSED_BLOCKS = 4), no LEAN_NO_CODE_PENALTY (they emitted a block).
  * 44.1% of groups contain no verified rollout at all. Inside those groups the excess
    ramp was the ONLY thing separating rows, so corr(attempts, advantage) = -0.552 and a
    1-attempt failure earned +0.049 advantage. The shaping was paying the model to give up
    on the problems it cannot yet solve.

Together with the ramp this makes attempts 2-4 the free band: quitting at 1 costs 0.05,
attempts 2-4 cost nothing, and the 5th attempt onward pays the ramp.

Four properties the charge is subordinate to, all pinned below:

  * it can NEVER fire on a verified rollout -- one block and a proof is the ideal
    response, and charging it would price the single behaviour the run exists to produce;
  * it can never fire with no closed block -- that is LEAN_NO_CODE_PENALTY's population,
    priced at 2x;
  * it can co-fire with the excess ramp on exactly one shape (five or more openers, four
    laundered, one closing), so the worst total a single row can pay is 0.60 = cap 0.40 +
    non-termination 0.15 + give-up 0.05; the worst VERIFIED score is 0.45 and is out of
    this term's reach entirely;
  * it is gated on the trailing-unclosed FLAG rather than the raw opener count, so a
    rollout the length cap cut off inside its second attempt is not charged for giving up
    when it was still going -- and an in-comment fence can no longer buy the exemption.

The file also pins the per-row fields the TRAINER-side change (D, neutralising the excess
ramp inside all-fail groups) reads, because (G) is the change that makes two of them
non-interchangeable: D must add back lean_excess_blocks_penalty and never
lean_penalty_total, which now also carries this charge.
"""

import asyncio
import inspect
import math
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("torch")
pytest.importorskip("verl")
pytest.importorskip("lean_interact")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
# The run_single fixture (tokenizer, DataProto stand-in, manager factory) is imported
# rather than copied: a second copy would drift from the real entry point's contract,
# which is the thing these tests are supposed to be exercising.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from training.grpo.lean_code_utils import (  # noqa: E402
    RENAMED_DECLARATION_REWARD,
    _extract_last_lean_code,
    closed_lean_block_count,
    has_trailing_unclosed_lean_block,
    lean_block_attempt_count,
    lean_block_opener_count,
)
from training.grpo.lean_reward import (  # noqa: E402
    LeanRewardManager,
    RewardResult,
    _give_up_penalty,
    _shaping_penalty,
)
from test_lean_reward_shaping import (  # noqa: E402
    BLOCK,
    LADDER,
    _data,
    _fake_tokenizer,
    _make_manager,
)

PROOF = "theorem t : True := by trivial"
# The give-up coefficient of SHAPING_TEST_ENV (test_lean_reward_shaping.py); the
# constructor default is 0, as in the paper's reward.
GIVE_UP = 0.05


def _honest(n: int) -> str:
    """N closed attempts, fences and all."""
    return "".join(f"```lean4\n{PROOF}\n```\nThat failed, retrying.\n" for _ in range(n))


def _laundered(n: int) -> str:
    """N openers, ONE closing fence -- the abandoned-draft branch of the scanner."""
    return "".join(f"```lean4\n{PROOF}\n" for _ in range(n)) + "```"


def _attempts(n: int) -> str:
    """N closed attempts that END on the last closing fence -- a clean multi-attempt row.

    _honest() trails prose after its final fence, so it is not TERMINATED and pays 0.15
    for that; this is the shape that isolates the block counts from that charge.
    """
    return "\nThat failed, retrying.\n".join(
        f"```lean4\n{PROOF}\n```" for _ in range(n)
    )


def _cut_off(n: int) -> str:
    """N closed attempts, then an opener the generation ran out inside."""
    return _honest(n) + "```lean4\ntheorem t : True := by"


def _run(*, text, status, valid_len=None, response_length=64, env=None):
    """One rollout through the real run_single, with Lean replaced by a fixed verdict."""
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
        last_id = 7  # the fake tokenizer's eos
    data = _data(valid_len=valid_len, response_length=response_length, last_id=last_id)
    try:
        return manager.loop.run_until_complete(manager.run_single(data))
    finally:
        manager.loop.close()


class _RunSingleCase(unittest.TestCase):
    """Shared teardown: run_single latches a process-wide executor and dump counter."""

    def tearDown(self):
        executor = LeanRewardManager._executor
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        LeanRewardManager._executor = None
        LeanRewardManager._executor_workers = None
        LeanRewardManager._dump_count = 0


# ---------------------------------------------------------------------------------
# The count the charge is gated on
# ---------------------------------------------------------------------------------


class OpenerCountTests(unittest.TestCase):
    """openers >= attempts >= closed, from ONE walk.

    The gate needs a count no existing one could provide: "did this response ever START a
    second attempt". Closed blocks cannot answer it (an opener closes nothing) and neither
    can lean_block_attempt_count, which deliberately forgives a TRAILING unclosed opener.
    """

    def test_the_three_counts_are_ordered_on_every_shape(self):
        texts = [
            "",
            "no fence at all",
            BLOCK,
            BLOCK + BLOCK,
            "```lean4```",
            "```lean4\nunfinished",
            BLOCK + "\n```lean4\nunfinished",
            _honest(3),
            _laundered(3),
            _cut_off(5),
            _honest(3) + _laundered(3),
        ]
        for text in texts:
            with self.subTest(text=text[:40]):
                closed = closed_lean_block_count(text)
                attempts = lean_block_attempt_count(text)
                openers = lean_block_opener_count(text)
                self.assertGreaterEqual(attempts, closed)
                self.assertGreaterEqual(openers, attempts)

    def test_the_truncated_second_attempt_is_where_openers_earns_its_keep(self):
        """The one row the other two counts cannot distinguish from a give-up.

        One closed block, then an opener the length cap cut off: closed and attempts both
        read 1 (a trailing unclosed opener is not charged, because that row already pays
        LEAN_NO_TERMINATION_PENALTY for exactly that opener). Only the raw opener count
        says the rollout was still trying.
        """
        text = _cut_off(1)
        self.assertEqual(closed_lean_block_count(text), 1)
        self.assertEqual(lean_block_attempt_count(text), 1)
        self.assertEqual(lean_block_opener_count(text), 2)

    def test_a_single_clean_attempt_is_one_opener(self):
        for text in (BLOCK, BLOCK + "\n\n", BLOCK + "\nrambling", "```lean4```"):
            with self.subTest(text=text[:30]):
                self.assertEqual(lean_block_opener_count(text), 1)

    def test_openers_counts_the_laundering_dodge_in_full(self):
        for n in (1, 2, 5, 8, 20):
            with self.subTest(n=n):
                self.assertEqual(lean_block_opener_count(_laundered(n)), n)
                self.assertEqual(lean_block_opener_count(_honest(n)), n)

    def test_no_fence_is_zero_openers(self):
        for text in ("", None, "prose only", "``` "):
            with self.subTest(text=text):
                self.assertEqual(lean_block_opener_count(text), 0)


# ---------------------------------------------------------------------------------
# The charge, as pure arithmetic
# ---------------------------------------------------------------------------------


class GiveUpPenaltyTests(unittest.TestCase):
    def _penalty(self, **kwargs):
        args = dict(
            valid_reward=True,
            verified=False,
            scored_lean_code=True,
            closed_blocks=1,
            trailing_unclosed=False,
            give_up_penalty=GIVE_UP,
        )
        args.update(kwargs)
        return _give_up_penalty(**args)

    def test_one_failed_attempt_and_a_stop_is_the_whole_population(self):
        self.assertAlmostEqual(self._penalty(), GIVE_UP)

    def test_it_can_never_fire_on_a_verified_rollout(self):
        """One block and a proof is the BEST response there is: fewest tokens, one Lean
        compile, correct answer. Charging it would price exactly the behaviour the run is
        trying to grow, and hardest on the easiest theorems."""
        self.assertEqual(self._penalty(verified=True), 0.0)

    def test_it_never_fires_when_nothing_reached_lean(self):
        """A no_lean_code row has no attempt to give up ON, and LEAN_NO_CODE_PENALTY has
        already priced it at twice this charge. Keyed on the verdict rather than on
        closed_blocks == 0 because a comments-only block is BOTH one closed block and
        no_lean_code: charging it twice paid the policy 0.05 to emit a second worthless
        block, which is a gradient pointing at the runaway-feedback mode."""
        self.assertEqual(self._penalty(scored_lean_code=False), 0.0)
        self.assertEqual(
            self._penalty(scored_lean_code=False, closed_blocks=0), 0.0
        )

    def test_a_second_worthless_block_is_never_cheaper_than_one(self):
        """The ordering the structural rule inverted, pinned as an inequality."""
        one = "```lean4\n-- just a note, no code\n```"
        env = {"LEAN_NO_CODE_PENALTY": "0.1"}
        single = _run(text=one, status="no_lean_code", valid_len=20, env=env)
        double = _run(text=one + "\n" + one, status="no_lean_code", valid_len=20, env=env)
        self.assertEqual(single["reward_extra_info"]["lean_closed_blocks"], 1)
        self.assertEqual(double["reward_extra_info"]["lean_closed_blocks"], 2)
        self.assertAlmostEqual(single["reward_extra_info"]["lean_give_up_penalty"], 0.0)
        self.assertGreaterEqual(single["reward_score"], double["reward_score"])
        self.assertAlmostEqual(single["reward_score"], -0.10)

    def test_it_never_fires_without_a_closed_block(self):
        """LEAN_NO_CODE_PENALTY (0.1) already prices that row, at twice this charge, and
        non-termination usually prices it again. Emitting nothing checkable and trying
        once are different failures."""
        for closed in (0,):
            with self.subTest(closed_blocks=closed):
                self.assertEqual(
                    self._penalty(closed_blocks=closed, trailing_unclosed=False), 0.0
                )
                self.assertEqual(
                    self._penalty(closed_blocks=closed, trailing_unclosed=True), 0.0
                )

    def test_it_never_fires_once_the_rollout_retried(self):
        for closed in (2, 3, 4, 8, 24):
            with self.subTest(closed_blocks=closed):
                self.assertEqual(self._penalty(closed_blocks=closed), 0.0)

    def test_a_trailing_unclosed_opener_is_what_clears_it(self):
        """The truncated-mid-second-attempt row: one closed block, a dangling opener. It
        did not give up -- the length cap did -- and it is already charged non-termination
        for that opener. Charging it again would bill one truncation twice.

        The gate is the trailing-opener FLAG rather than an opener COUNT because the
        scanner has no notion of comments: under the count gate, ``-- ```lean4`` inside
        the block cleared the charge for free. The flag cannot be set without ending the
        response somewhere other than a closing fence, which forfeits termination."""
        self.assertEqual(self._penalty(trailing_unclosed=True), 0.0)

    def test_an_invalid_row_is_never_shaped(self):
        """Our Lean infrastructure failing is not the policy giving up, and shaping it
        would put our own flakiness into lean/reward_mean."""
        self.assertEqual(self._penalty(valid_reward=False), 0.0)

    def test_zero_disables_the_rule(self):
        self.assertEqual(self._penalty(give_up_penalty=0.0), 0.0)

    def test_the_gate_is_the_verdict_not_the_score(self):
        """A renamed declaration is not a proof of the REQUESTED theorem, so a one-block
        rename IS a give-up and pays -- whatever the ladder scores it. Reading the score
        instead of the status would break in both directions: it would exempt a rename,
        and (in a group verdict) it would misread the 0.45 worst verified row."""
        self.assertAlmostEqual(self._penalty(verified=False), GIVE_UP)
        self.assertIsInstance(RENAMED_DECLARATION_REWARD, float)

    def test_no_comment_count_can_reach_this_function(self):
        """Structural, matching the same guard on _shaping_penalty: pricing comment
        VOLUME would have to change a signature to get here."""
        params = inspect.signature(_give_up_penalty).parameters
        self.assertFalse([name for name in params if "comment" in name.lower()])
        self.assertEqual(
            set(params),
            {
                "valid_reward",
                "verified",
                "scored_lean_code",
                "closed_blocks",
                "trailing_unclosed",
                "give_up_penalty",
                "stopped_on_eos",
                "exempt_only_if_not_eos",
            },
        )


# ---------------------------------------------------------------------------------
# The knob
# ---------------------------------------------------------------------------------


class GiveUpKnobTests(unittest.TestCase):
    def test_the_default_is_zero(self):
        self.assertEqual(_make_manager(defaults=True).lean_give_up_penalty, 0.0)
        self.assertAlmostEqual(_make_manager().lean_give_up_penalty, GIVE_UP)

    def test_it_is_settable_and_not_chained_to_any_other_knob(self):
        """The mistake LEAN_NO_CODE_PENALTY was extracted from LEAN_TIMEOUT_PENALTY to
        undo: a knob defaulting off another one cannot be raised independently."""
        manager = _make_manager(
            {
                "LEAN_GIVE_UP_PENALTY": "0.2",
                "LEAN_NO_TERMINATION_PENALTY": "0.01",
                "LEAN_EXCESS_BLOCKS_PENALTY": "0.03",
            }
        )
        self.assertAlmostEqual(manager.lean_give_up_penalty, 0.2)
        self.assertAlmostEqual(manager.lean_no_termination_penalty, 0.01)
        self.assertAlmostEqual(manager.lean_excess_blocks_penalty, 0.03)
        # Unset, it does not inherit any of them.
        bare = _make_manager({"LEAN_NO_TERMINATION_PENALTY": "0.3"}, defaults=True)
        self.assertEqual(bare.lean_give_up_penalty, 0.0)

    def test_bad_values_are_rejected_by_name(self):
        for value in ("-0.1", "nan", "inf", "-inf"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as ctx:
                    _make_manager({"LEAN_GIVE_UP_PENALTY": value})
                self.assertIn("LEAN_GIVE_UP_PENALTY", str(ctx.exception))

    def test_zero_is_legal_and_disables_it(self):
        self.assertEqual(_make_manager({"LEAN_GIVE_UP_PENALTY": "0"}).lean_give_up_penalty, 0.0)

    def test_the_launcher_ships_the_default_and_exports_it(self):
        """grpo.sh is the only thing that can configure the reward manager -- it is loaded
        by path into a Ray actor -- so an unexported knob is an unset knob."""
        text = (REPO / "src" / "training" / "grpo" / "grpo.sh").read_text()
        self.assertIn("LEAN_GIVE_UP_PENALTY=${LEAN_GIVE_UP_PENALTY:-0.0}", text)
        self.assertRegex(text, r"(?m)^export .*\bLEAN_GIVE_UP_PENALTY\b")


# ---------------------------------------------------------------------------------
# End to end through run_single
# ---------------------------------------------------------------------------------


class GiveUpEndToEndTests(_RunSingleCase):
    def test_the_population_this_was_written_for_now_pays(self):
        """One closed block, a clean stop, no proof: 16.4% of rollouts, and it used to
        cost nothing at all."""
        out = _run(text=BLOCK, status="invalid_proof", valid_len=20)
        info = out["reward_extra_info"]
        self.assertTrue(info["lean_terminated"])
        self.assertEqual(info["lean_closed_blocks"], 1)
        self.assertEqual(info["lean_block_openers"], 1)
        self.assertAlmostEqual(info["lean_no_termination_penalty"], 0.0)
        self.assertAlmostEqual(info["lean_excess_blocks_penalty"], 0.0)
        self.assertAlmostEqual(info["lean_give_up_penalty"], GIVE_UP)
        self.assertAlmostEqual(out["reward_score"], -GIVE_UP)

    def test_the_identical_response_that_proves_the_theorem_pays_nothing(self):
        out = _run(text=BLOCK, status="verified", valid_len=20)
        info = out["reward_extra_info"]
        self.assertEqual(info["lean_closed_blocks"], 1)
        self.assertAlmostEqual(info["lean_give_up_penalty"], 0.0)
        self.assertAlmostEqual(info["lean_penalty_total"], 0.0)
        self.assertEqual(out["reward_score"], 1.0)

    def test_a_second_attempt_clears_the_charge(self):
        """The behaviour being bought. Two honest attempts and a clean stop is free."""
        out = _run(text=_attempts(2), status="invalid_proof", valid_len=40)
        info = out["reward_extra_info"]
        self.assertEqual(info["lean_closed_blocks"], 2)
        self.assertAlmostEqual(info["lean_give_up_penalty"], 0.0)
        self.assertAlmostEqual(out["reward_score"], 0.0)

    def test_two_to_four_attempts_are_the_free_band(self):
        for n in (2, 3, 4):
            with self.subTest(attempts=n):
                out = _run(text=_attempts(n), status="invalid_proof", valid_len=40)
                self.assertAlmostEqual(out["reward_extra_info"]["lean_penalty_total"], 0.0)
                self.assertAlmostEqual(out["reward_score"], 0.0)

    def test_the_truncated_second_attempt_is_charged_once_not_twice(self):
        """One closed block plus an opener the cap cut off. It pays non-termination for
        the dangling opener and NOT the give-up charge -- the same double-pricing rule
        that took the trailing opener out of the excess ramp."""
        out = _run(text=_cut_off(1), status="invalid_proof")
        info = out["reward_extra_info"]
        self.assertEqual(info["lean_closed_blocks"], 1)
        self.assertEqual(info["lean_block_attempts"], 1)
        self.assertEqual(info["lean_block_openers"], 2)
        self.assertFalse(info["lean_terminated"])
        self.assertAlmostEqual(info["lean_no_termination_penalty"], 0.15)
        self.assertAlmostEqual(info["lean_give_up_penalty"], 0.0)
        self.assertAlmostEqual(out["reward_score"], -0.15)

    def test_the_laundering_shape_now_pays_the_charge(self):
        """Two openers, one closing fence, no trailing opener. This row DID start a second
        attempt, so on intent alone it is not a give-up -- and it is charged anyway, which
        is a deliberate reversal of the opener-count gate.

        The reason is that the scanner cannot tell it apart from the in-comment dodge.
        ```lean4 A ```lean4 B ``` and ```lean4 -- ```lean4 <body> ``` both scan as
        closed 1 / openers 2 / trailing False; there is no gate that exempts the first
        without handing the second a free 0.05. Given that choice, charging is the safe
        direction: this shape is verbatim the laundering dodge _scan_lean_blocks exists to
        price, lean_block_attempt_count already bills it as 2 attempts, and the honest
        version of the same behaviour -- close the first fence before opening the second
        -- has 2 closed blocks and is exempt, at zero extra token cost."""
        out = _run(text=_laundered(2), status="invalid_proof", valid_len=40)
        info = out["reward_extra_info"]
        self.assertEqual(info["lean_closed_blocks"], 1)
        self.assertEqual(info["lean_block_openers"], 2)
        self.assertFalse(info["lean_trailing_unclosed_block"])
        self.assertAlmostEqual(info["lean_give_up_penalty"], GIVE_UP)

        # The escape hatch is free: writing the same two attempts honestly is exempt.
        honest = _run(text=BLOCK + "\n" + BLOCK, status="invalid_proof", valid_len=40)
        self.assertEqual(honest["reward_extra_info"]["lean_closed_blocks"], 2)
        self.assertAlmostEqual(
            honest["reward_extra_info"]["lean_give_up_penalty"], 0.0
        )
        self.assertAlmostEqual(honest["reward_score"], 0.0)
        # The whole point of the reversal: the laundered row is strictly worse than the
        # honest one that does the same work, by exactly the give-up charge.
        self.assertAlmostEqual(out["reward_score"], honest["reward_score"] - GIVE_UP)

    def test_a_row_with_no_fence_at_all_is_left_to_the_no_code_penalty(self):
        out = _run(
            text="I could not do it, sorry.",
            status="no_lean_code",
            valid_len=20,
            env={"LEAN_NO_CODE_PENALTY": "0.1"},
        )
        info = out["reward_extra_info"]
        self.assertEqual(info["lean_closed_blocks"], 0)
        self.assertAlmostEqual(info["lean_give_up_penalty"], 0.0)
        self.assertAlmostEqual(out["reward_score"], -0.25)

    def test_an_infrastructure_failure_is_never_charged_for_giving_up(self):
        out = _run(text=BLOCK, status="lean_infra_failed", valid_len=20)
        info = out["reward_extra_info"]
        self.assertFalse(info["lean_valid_reward"])
        self.assertAlmostEqual(info["lean_give_up_penalty"], 0.0)
        self.assertEqual(info["lean_penalty_total"], 0.0)
        self.assertEqual(out["reward_score"], 0.0)

    def test_a_one_block_timeout_is_a_give_up_too(self):
        """A timeout is not a proof. It is priced cheaply as a timeout (an ambitious
        proof Lean could not finish), and the give-up charge is about the SHAPE of the
        response, which is one attempt and a stop."""
        out = _run(
            text=BLOCK,
            status="lean_timeout",
            valid_len=20,
            env={"LEAN_TIMEOUT_PENALTY": "0.02"},
        )
        info = out["reward_extra_info"]
        self.assertAlmostEqual(info["lean_give_up_penalty"], GIVE_UP)
        self.assertAlmostEqual(out["reward_score"], -0.07)

    def test_the_knob_scales_the_charge_end_to_end(self):
        for value, expected in (("0", 0.0), ("0.02", -0.02), ("0.2", -0.2)):
            with self.subTest(value=value):
                out = _run(
                    text=BLOCK,
                    status="invalid_proof",
                    valid_len=20,
                    env={"LEAN_GIVE_UP_PENALTY": value},
                )
                self.assertAlmostEqual(out["reward_score"], expected)

    def test_zero_reproduces_the_pre_change_reward_exactly(self):
        """The knob is the off switch for the whole feature: at 0 every shape scores what
        it scored before (G) landed -- at the CURRENT non-termination price, which is why
        the two non-terminating rows read 0.15 lower than when this table was written."""
        cases = [
            (BLOCK, "invalid_proof", 20, 0.0),
            (BLOCK, "verified", 20, 1.0),
            (_attempts(6), "invalid_proof", 40, -0.04),
            (_cut_off(1), "invalid_proof", None, -0.15),
            ("```lean4```", "no_lean_code", 20, -0.25),
        ]
        for text, status, valid_len, expected in cases:
            with self.subTest(text=text[:30], status=status):
                out = _run(
                    text=text,
                    status=status,
                    valid_len=valid_len,
                    env={"LEAN_GIVE_UP_PENALTY": "0", "LEAN_NO_CODE_PENALTY": "0.1"},
                )
                self.assertAlmostEqual(out["reward_score"], expected)


# ---------------------------------------------------------------------------------
# The invariants
# ---------------------------------------------------------------------------------


class GiveUpInvariantTests(_RunSingleCase):
    """Asserted numerically over real response shapes, not argued in a comment."""

    SHAPES = (
        ("", 0),
        ("prose with no fence", 0),
        ("```lean4```", 20),
        ("```lean4\nunfinished", None),
        (BLOCK, 20),
        (BLOCK + "\n\n", 20),
        (BLOCK + "\nWait, let me reconsider.", 20),
        (BLOCK, None),
        (_cut_off(1), None),
        (_laundered(2), 40),
        # Five openers, four of them LAUNDERED, only the last one closing: the one shape
        # that reaches BOTH the give-up charge and the excess ramp under the
        # trailing-opener gate. Added deliberately -- the old opener-count gate made the
        # two mutually exclusive, and a claim about the worst case must be tested on the
        # shape that breaks it, not on a set that happens to exclude it.
        (_laundered(5), 40),
        (_laundered(24), None),
        # A genuine terminated multi-attempt failure: two closed blocks, ends on the
        # fence, pays nothing at all. This is the row that pins "best non-verified is
        # exactly 0.0" -- every other non-verified shape in this set pays something, so
        # without it the invariant would be asserted against a set that cannot reach it.
        (BLOCK + "\n" + BLOCK, 40),
        (_honest(2), 40),
        (_honest(4), 40),
        (_honest(5), 40),
        (_honest(8), None),
        (_honest(24), None),
        (_honest(40), None),
    )

    def _rows(self, env=None):
        base = {"LEAN_TIMEOUT_PENALTY": "0.02", "LEAN_NO_CODE_PENALTY": "0.1"}
        base.update(env or {})
        rows = []
        for text, valid_len in self.SHAPES:
            for status in LADDER:
                out = _run(text=text, status=status, valid_len=valid_len, env=base)
                rows.append((status, text, out["reward_score"], out["reward_extra_info"]))
        return rows

    def test_verified_still_outranks_every_non_verified_outcome(self):
        rows = self._rows()
        verified = [row for row in rows if row[0] == "verified"]
        # Invalid rows have no rank: verl forces their scalar to 0.0 and core_algos drops
        # them from the group, so they are not comparable to anything.
        other = [
            row for row in rows if row[0] != "verified" and LADDER[row[0]][1]
        ]
        self.assertTrue(verified and other)
        worst_verified = min(row[2] for row in verified)
        best_other = max(row[2] for row in other)
        self.assertAlmostEqual(worst_verified, 0.45)
        self.assertAlmostEqual(best_other, 0.0)
        self.assertGreater(worst_verified, best_other)

    def test_the_worst_single_row_charge_is_the_cap_plus_termination_plus_give_up(self):
        """The bound a non-verified row can reach is 0.60, not the 0.55 claimed while the
        charge was gated on the opener count.

        Under the opener gate the two block charges could not co-fire (openers <= 1 forces
        attempts <= 1, far under the threshold of 4) and the worst shaping total was
        non-termination + cap = 0.55. The trailing-opener gate lets one shape reach both:
        five or more openers, four laundered, one closing. Charging it twice is the
        deliberate choice -- restoring exclusivity with an "attempts <= max_closed_blocks"
        clause would reopen the in-comment dodge at a discount (four fences would cost
        0.02 of ramp to save 0.05).

        Note what did NOT move, which is the invariant that matters: this term cannot
        reach a verified row, so the worst verified score is still 0.45. All that dropped
        is the floor under one non-verified dodge shape."""
        worst = 0.0
        for status, text, _score, info in self._rows():
            with self.subTest(status=status, text=text[:24]):
                shaping = (
                    info["lean_no_termination_penalty"]
                    + info["lean_excess_blocks_penalty"]
                    + info["lean_give_up_penalty"]
                )
                self.assertLessEqual(shaping, 0.60 + 1e-9)
                worst = max(worst, shaping)
        # Reached, not merely bounded: a bound no shape attains proves nothing.
        self.assertAlmostEqual(worst, 0.60)

    def test_the_two_block_charges_co_fire_only_on_the_laundering_shape(self):
        """They are no longer mutually exclusive, and the exception is exactly one shape:
        one closed block (so the give-up gate opens) with enough LAUNDERED openers to pass
        the ramp's threshold. Anything with 2+ closed blocks still cannot pay give-up, and
        anything with 1 closed block and under 5 openers still cannot pay the ramp."""
        co_fired = set()
        for status, text, _score, info in self._rows():
            with self.subTest(status=status, text=text[:24]):
                if info["lean_give_up_penalty"] > 0.0:
                    self.assertEqual(info["lean_closed_blocks"], 1)
                    if info["lean_excess_blocks_penalty"] > 0.0:
                        # Laundered: attempts outran closed blocks past the threshold.
                        self.assertGreater(
                            info["lean_block_attempts"], info["lean_closed_blocks"]
                        )
                        co_fired.add(text)
        self.assertEqual(
            co_fired,
            {_laundered(5), _laundered(24)},
            "only the laundered shapes reach both charges",
        )

    def test_a_well_formed_rollout_pays_nothing(self):
        """Closed fence, at most LEAN_MAX_TRAILING_WS whitespace, stopped on EOS, and it
        proved the theorem: no charge of any kind."""
        for tail in ("", "\n", "\n\n", "  \n"):
            with self.subTest(tail=repr(tail)):
                out = _run(text=BLOCK + tail, status="verified", valid_len=20)
                info = out["reward_extra_info"]
                self.assertTrue(info["lean_terminated"])
                self.assertEqual(info["lean_penalty_total"], 0.0)
                self.assertEqual(out["reward_score"], 1.0)

    def test_comment_volume_is_never_priced(self):
        """A /- -/ comment inside the one closed block changes the charge by nothing.

        Comment CONTENT is a different matter and is not insulated: a ```lean4 written
        inside a comment is a real opener to the scanner, which is documented at
        lean_block_attempt_count and pinned in the next test.
        """
        plain = _run(text=BLOCK, status="invalid_proof", valid_len=20)
        commented = _run(
            text=(
                "```lean4\ntheorem a : 1 = 1 := by\n"
                "  /- " + "let me think about this at length. " * 40 + "-/\n  rfl\n```"
            ),
            status="invalid_proof",
            valid_len=20,
        )
        self.assertAlmostEqual(
            plain["reward_extra_info"]["lean_give_up_penalty"],
            commented["reward_extra_info"]["lean_give_up_penalty"],
        )
        self.assertAlmostEqual(plain["reward_score"], commented["reward_score"])

    def test_a_fence_written_inside_a_comment_does_not_dodge_the_charge(self):
        """THE HOLE THE OPENER-COUNT GATE HAD, now closed and pinned shut.

        The fence scanner has no notion of comments, so `-- ```lean4` inside the block is
        counted as a second opener. While the charge was gated on `opener_count <= 1`,
        that one comment line read as "it tried again" and bought the whole 0.05
        exemption for free: the scored body, the Lean verdict, the termination flag, the
        mask boundary and the token count are all identical to the honest row. The
        mitigation offered at the time -- that an in-comment fence also RAISES the excess
        ramp's attempt count -- is false for exactly this population: 1 attempt -> 2 is
        inside the free band below LEAN_MAX_CLOSED_BLOCKS, so the ramp charges 0.00 both
        ways and the dodge was strictly free.

        Gating on the trailing-unclosed FLAG closes it without a comment-aware scanner:
        the flag cannot be set without ending the response somewhere other than a closing
        fence, which forfeits LEAN_NO_TERMINATION_PENALTY -- 0.15, which now strictly
        EXCEEDS the 0.05 the exemption saves rather than merely matching it. Asserted here
        as an equality between the honest row and the dodge (this shape does not set the
        trailing-unclosed flag, so it pays give-up either way), which is the property that
        matters, not merely that the dodge is nonzero.
        """
        honest = "```lean4\ntheorem a : 1 = 1 := by rfl\n```"
        dodge = "```lean4\n-- answers go in ```lean4\ntheorem a : 1 = 1 := by rfl\n```"
        self.assertEqual(closed_lean_block_count(dodge), 1)
        self.assertEqual(lean_block_opener_count(dodge), 2)
        self.assertFalse(has_trailing_unclosed_lean_block(dodge))
        # The comment changes nothing the reward reads except the forgeable count.
        self.assertEqual(_extract_last_lean_code(honest), _extract_last_lean_code(dodge))

        honest_out = _run(text=honest, status="invalid_proof", valid_len=20)
        dodge_out = _run(text=dodge, status="invalid_proof", valid_len=20)
        self.assertAlmostEqual(
            dodge_out["reward_extra_info"]["lean_give_up_penalty"], GIVE_UP
        )
        self.assertAlmostEqual(dodge_out["reward_score"], honest_out["reward_score"])

    def test_buying_the_exemption_costs_more_than_it_saves(self):
        """The one remaining route to the exemption on a row that HAS a closed block:
        append an unclosed ```lean4 after the closing fence. That sets trailing_unclosed
        (so the give-up charge is cleared) but it also means the response no longer ends
        at its proof, so it pays LEAN_NO_TERMINATION_PENALTY instead.

        This used to be a wash at 0.05 each. Raising non-termination to 0.15 makes the
        dodge strictly unprofitable: it saves LEAN_GIVE_UP_PENALTY (0.05) and pays 0.15,
        so the row ends up 0.10 WORSE than just admitting the single failed attempt. The
        assertion below is therefore a strict improvement, not a tie -- which matters more
        now that MASK_AFTER_LAST_LEAN_BLOCK is False and the appended tokens do carry
        gradient rather than sitting past a mask boundary."""
        honest = "```lean4\ntheorem a : 1 = 1 := by rfl\n```"
        bought = honest + "\n```lean4"
        self.assertTrue(has_trailing_unclosed_lean_block(bought))
        honest_out = _run(text=honest, status="invalid_proof", valid_len=20)
        bought_out = _run(text=bought, status="invalid_proof", valid_len=20)
        self.assertAlmostEqual(
            honest_out["reward_extra_info"]["lean_give_up_penalty"], GIVE_UP
        )
        self.assertAlmostEqual(
            bought_out["reward_extra_info"]["lean_give_up_penalty"], 0.0
        )
        self.assertAlmostEqual(
            bought_out["reward_extra_info"]["lean_no_termination_penalty"], 0.15
        )
        self.assertLessEqual(bought_out["reward_score"], honest_out["reward_score"])

    def test_the_ladder_ordering_is_untouched_by_the_new_term(self):
        """The charge reads the verdict, but only in the direction that cannot reorder:
        it can lower a non-verified row and can never touch a verified one, so two rows
        with the SAME shape keep the ladder's own ordering."""
        for text, valid_len in self.SHAPES:
            scores = {}
            for status in LADDER:
                if not LADDER[status][1]:
                    continue
                out = _run(
                    text=text,
                    status=status,
                    valid_len=valid_len,
                    env={"LEAN_TIMEOUT_PENALTY": "0.02", "LEAN_NO_CODE_PENALTY": "0.1"},
                )
                scores[status] = out["reward_score"]
            with self.subTest(text=text[:24]):
                for left in scores:
                    for right in scores:
                        if LADDER[left][0] > LADDER[right][0]:
                            self.assertGreater(scores[left], scores[right])


# ---------------------------------------------------------------------------------
# The per-row fields the trainer-side change (D) reads
# ---------------------------------------------------------------------------------


class TrainerContractTests(_RunSingleCase):
    """(D) neutralises the EXCESS ramp inside groups where nothing verified. It reads
    three per-row keys, all of which already existed; (G) is what makes two of them
    non-interchangeable, so the contract is pinned here rather than assumed."""

    ROWS = (
        (BLOCK, "verified", 20),
        (BLOCK, "invalid_proof", 20),
        (_honest(9), "invalid_proof", None),
        (_honest(24), "verified", None),
        (_cut_off(1), "invalid_proof", None),
        ("no fence here", "no_lean_code", 20),
        ("", "lean_infra_failed", 20),
    )

    def _infos(self, env=None):
        return [
            _run(text=text, status=status, valid_len=valid_len, env=env)[
                "reward_extra_info"
            ]
            for text, status, valid_len in self.ROWS
        ]

    def test_the_key_set_is_identical_on_every_row(self):
        """verl reads reward_extra_info's keys off ROW 0 and indexes every later row by
        them, so a key present on only some rows is a mid-batch KeyError that kills the
        run. The give-up keys go in the same unconditional literal as the rest."""
        key_sets = [set(info) for info in self._infos()]
        for keys in key_sets[1:]:
            self.assertEqual(keys, key_sets[0])
        self.assertLessEqual(
            {
                "lean_give_up_penalty",
                "lean_give_up_penalty_coef",
                "lean_block_openers",
                # What (D) reads.
                "lean_excess_blocks_penalty",
                "lean_status",
                "lean_valid_reward",
            },
            key_sets[0],
        )

    def test_every_new_value_is_a_plain_finite_scalar(self):
        for info in self._infos():
            for key in (
                "lean_give_up_penalty",
                "lean_give_up_penalty_coef",
                "lean_block_openers",
            ):
                with self.subTest(key=key, status=info["lean_status"]):
                    value = info[key]
                    self.assertIsInstance(value, (int, float))
                    self.assertNotIsInstance(value, bool)
                    self.assertTrue(math.isfinite(float(value)))

    def test_the_excess_key_carries_the_ramp_alone(self):
        """THE trap (D) can fall into silently. Adding back lean_penalty_total instead of
        lean_excess_blocks_penalty would also refund the give-up charge -- inside exactly
        the all-fail groups (G) was written to fix -- and the two changes would net to
        nothing. On a give-up row the two keys are not equal, which is what makes the
        mistake detectable at all."""
        info = _run(text=BLOCK, status="invalid_proof", valid_len=20)["reward_extra_info"]
        self.assertAlmostEqual(info["lean_excess_blocks_penalty"], 0.0)
        self.assertAlmostEqual(info["lean_give_up_penalty"], GIVE_UP)
        self.assertAlmostEqual(info["lean_penalty_total"], GIVE_UP)
        self.assertNotAlmostEqual(
            info["lean_penalty_total"], info["lean_excess_blocks_penalty"]
        )

    def test_penalty_total_is_the_sum_of_the_three_named_charges(self):
        """lean_score has to be reproducible from the parts, or an offline analysis of a
        run disagrees with the run."""
        for info in self._infos({"LEAN_NO_CODE_PENALTY": "0.1"}):
            with self.subTest(status=info["lean_status"]):
                self.assertAlmostEqual(
                    info["lean_penalty_total"],
                    info["lean_no_termination_penalty"]
                    + info["lean_excess_blocks_penalty"]
                    + info["lean_give_up_penalty"],
                )
                self.assertAlmostEqual(
                    info["lean_score"],
                    info["lean_base_score"] - info["lean_penalty_total"],
                )

    def test_the_excess_key_is_the_applied_amount_not_the_knob(self):
        """The other silent (D) trap: lean_excess_blocks_penalty_coef is the same constant
        on every row, so adding IT back shifts a whole group by a constant, cancels
        exactly in score - group_mean, and changes no advantage while the add-back metric
        reports a healthy number. The applied amount differs per row; the coef does not."""
        applied, coefs = [], []
        for blocks in (1, 5, 9, 24):
            info = _run(text=_honest(blocks), status="invalid_proof")["reward_extra_info"]
            applied.append(info["lean_excess_blocks_penalty"])
            coefs.append(info["lean_excess_blocks_penalty_coef"])
        self.assertEqual(len(set(coefs)), 1)
        self.assertEqual(applied, [0.0, 0.02, 0.10, 0.40])
        self.assertGreater(len(set(applied)), 1)

    def test_verified_is_recoverable_from_the_status_and_not_from_the_score(self):
        """(D)'s group verdict must come from lean_status. `score > 0` is wrong (a
        renamed declaration is not a proof of the requested theorem) and `score == 1.0` is
        wrong (the worst verified row scores 0.45), and this row is the counterexample to
        the second: it verified, it is penalised, and only the status says so."""
        info = _run(text=_honest(24), status="verified")["reward_extra_info"]
        self.assertEqual(info["lean_status"], "verified")
        self.assertTrue(info["lean_valid_reward"])
        self.assertAlmostEqual(info["lean_score"], 0.45)
        self.assertNotAlmostEqual(info["lean_score"], 1.0)

    def test_a_status_string_survives_on_an_invalid_row(self):
        """(D) must gate its verified test on lean_valid_reward, so both keys have to be
        readable on the same row."""
        info = _run(text=BLOCK, status="lean_infra_failed", valid_len=20)["reward_extra_info"]
        self.assertEqual(info["lean_status"], "lean_infra_failed")
        self.assertFalse(info["lean_valid_reward"])


class AllFailGroupArithmeticTests(_RunSingleCase):
    """What (G) is worth inside the groups (D) neutralises -- computed, not asserted.

    (D) reconstructs each row's PRE-NORMALISATION scalar without the excess ramp and only
    then takes the group mean/std, so an all-fail group's spread is whatever the OTHER
    shaping terms leave behind. If nothing were left, every row in 44.1% of groups would
    get an identical advantage and the batch would teach nothing at all.
    """

    STD_FLOOR = 0.3536  # grpo_adv_std_floor = 1/sqrt(ROLLOUT_N) at ROLLOUT_N = 8

    def _group(self, env=None):
        """Eight failing rollouts that stop cleanly after 1..8 honest attempts."""
        return [
            _run(text=_attempts(n), status="invalid_proof", valid_len=40, env=env)[
                "reward_extra_info"
            ]
            for n in range(1, 9)
        ]

    @staticmethod
    def _advantages(scores, std_floor):
        mean = sum(scores) / len(scores)
        var = sum((s - mean) ** 2 for s in scores) / max(1, len(scores) - 1)
        std = max(math.sqrt(var), std_floor)
        return [(s - mean) / std for s in scores]

    def test_the_give_up_row_is_the_only_one_below_the_mean_after_neutralisation(self):
        rows = self._group()
        # (D)'s reconstruction: the ramp, and only the ramp, added back.
        reconstructed = [
            info["lean_score"] + info["lean_excess_blocks_penalty"] for info in rows
        ]
        self.assertAlmostEqual(reconstructed[0], -GIVE_UP)
        self.assertTrue(all(abs(s) < 1e-12 for s in reconstructed[1:]))
        advantages = self._advantages(reconstructed, self.STD_FLOOR)
        self.assertLess(advantages[0], 0.0)
        for adv in advantages[1:]:
            self.assertGreater(adv, 0.0)
            self.assertLess(adv, -advantages[0])

    def test_refunding_the_whole_penalty_total_would_erase_the_charge(self):
        """The (D) trap, priced: add back lean_penalty_total instead of the ramp alone and
        every row in the group lands on the identical scalar, so the give-up row's
        advantage is exactly 0 and (G) has been cancelled by (D) with nothing to see."""
        rows = self._group()
        wrong = [info["lean_score"] + info["lean_penalty_total"] for info in rows]
        self.assertEqual(len(set(wrong)), 1)
        self.assertEqual(self._advantages(wrong, self.STD_FLOOR), [0.0] * len(wrong))

    def test_without_neutralisation_the_ramp_still_dominates_the_group(self):
        """Why (G) alone is not enough, and why (D) is the other half.

        With the ramp left in place, an all-fail group is still ordered by attempts: the
        row that explored hardest is ranked WORST (-0.08 at 8 attempts) and the free band
        is the top of the group. (G) only stops the quitter from sharing that top -- it
        used to score 0.0 like every other 1-to-4-attempt row. Neutralising the ramp is
        what turns "explored the most" from the worst outcome into a neutral one.
        """
        rows = self._group()
        scores = [info["lean_score"] for info in rows]
        self.assertAlmostEqual(scores[0], -GIVE_UP)
        self.assertAlmostEqual(max(scores), 0.0)
        self.assertAlmostEqual(min(scores), -0.08)
        self.assertLess(min(scores), scores[0])
        self.assertEqual(scores.index(min(scores)), len(scores) - 1)


if __name__ == "__main__":
    unittest.main()
