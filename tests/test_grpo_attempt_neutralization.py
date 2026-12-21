"""Guards for (D): refunding the Lean excess-attempt penalty in all-fail GRPO groups.

WHY THE FEATURE EXISTS. Over steps 100-125 (6656 rollouts, group size 8) 44.1% of GRPO
groups contained no verified rollout. Inside such a group the excess-attempt penalty is
the ONLY thing separating one rollout from another, so GRPO's division by the group std
rescales it to full strength: corr(attempts, advantage) = -0.552, and a one-attempt
failure earned +0.049 advantage. A term written to discourage flailing was teaching the
model to give up on exactly the problems it had not solved yet. The fix refunds that term
where no success exists to compare against.

WHY THESE TESTS DRIVE compute_advantage AND NEVER THE INNER FUNCTION. Same reason
test_grpo_adv_std_floor.py does: the first version of the std floor passed a direct-call
test while `config` was never threaded through compute_advantage, so the feature was inert
in training and no test noticed. Everything here goes through the wired path.

WHAT WOULD BE SILENT. Three of these tests exist because the wrong implementation looks
identical in every log:
  * refunding `lean_penalty_total` instead of `lean_excess_blocks_penalty` also refunds
    the give-up penalty, cancelling (G) inside precisely the all-fail groups (G) was added
    to fix -- see test_refunding_the_penalty_total_collapses_the_group;
  * refunding `lean_excess_blocks_penalty_coef` (the knob) adds the same constant to every
    row, which cancels exactly in `score - group_mean`: advantages come out bit-identical
    to today while the added-back metric reports a healthy 0.02 -- see
    test_refund_uses_the_per_row_amount_not_a_constant;
  * deciding "did this group solve anything" from the score breaks in both directions --
    see test_verified_row_that_paid_penalties_still_counts and
    test_renamed_declaration_does_not_count_as_verified.
"""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verl")

from verl.protocol import DataProto  # noqa: E402
from verl.trainer.config.algorithm import AlgoConfig  # noqa: E402
from verl.trainer.ppo.core_algos import AdvantageEstimator  # noqa: E402
from verl.trainer.ppo.ray_trainer import compute_advantage  # noqa: E402

EPS = 1e-6
STATS_KEY = "lean_attempt_neutralize_stats"

# The shaping knobs this change has to interoperate with, mirroring grpo.sh.
EXCESS_PER_BLOCK = 0.02
MAX_CLOSED_BLOCKS = 4
EXCESS_CAP = 0.4
GIVE_UP = 0.05
NO_TERMINATION = 0.15
WORST_VERIFIED = 1.0 - NO_TERMINATION - EXCESS_CAP  # 0.45


def excess_penalty(attempts):
    """The per-row APPLIED excess-attempt amount, as the reward computes it."""
    return min(EXCESS_CAP, EXCESS_PER_BLOCK * max(0, attempts - MAX_CLOSED_BLOCKS))


class Row:
    """One rollout as the trainer sees it after the reward union."""

    def __init__(self, uid, status="failed", score=0.0, excess=0.0, valid=True):
        self.uid = uid
        self.status = status
        self.score = score
        self.excess = excess
        self.valid = valid

    @classmethod
    def fail(cls, uid, attempts, *, give_up=False, terminated=True):
        """A non-verified rollout with `attempts` closed blocks, priced end to end."""
        excess = excess_penalty(attempts)
        penalty = excess
        if give_up:
            # (G) fires only at exactly one closed block, so it and the excess ramp
            # (which needs >4) can never both charge the same row.
            assert attempts == 1
            penalty += GIVE_UP
        if not terminated:
            penalty += NO_TERMINATION
        return cls(uid, status="failed", score=0.0 - penalty, excess=excess)

    @classmethod
    def verified(cls, uid, attempts=1, *, terminated=True):
        excess = excess_penalty(attempts)
        penalty = excess + (0.0 if terminated else NO_TERMINATION)
        return cls(uid, status="verified", score=1.0 - penalty, excess=excess)


def run(
    rows,
    *,
    enabled=True,
    floor=0.0,
    drop_status=False,
    truncate_status=False,
    penalty_override=None,
    status_override=None,
):
    """Run one batch through the real compute_advantage path.

    `penalty_override` / `status_override` let a test hand the estimator a deliberately
    wrong column (the penalty total, the constant coefficient, a non-string status) so the
    silent failure modes can be demonstrated rather than argued about.
    """
    size = len(rows)
    token_level_rewards = torch.zeros(size, 4)
    token_level_rewards[:, -1] = torch.tensor([r.score for r in rows], dtype=torch.float32)
    tensors = {
        "token_level_rewards": token_level_rewards,
        "response_mask": torch.ones(size, 4),
        "valid_reward_mask": torch.tensor([r.valid for r in rows], dtype=torch.bool),
    }
    penalties = penalty_override if penalty_override is not None else [r.excess for r in rows]
    statuses = status_override if status_override is not None else [r.status for r in rows]
    non_tensors = {
        "uid": np.array([r.uid for r in rows], dtype=object),
        "lean_excess_blocks_penalty": np.array(penalties, dtype=object),
        "lean_status": np.array(statuses, dtype=object),
        # Present on every row in production; carried here so a test batch has the same
        # shape as a real one and cannot pass by accident on a thinner column set.
        "lean_valid_reward": np.array([r.valid for r in rows], dtype=object),
    }
    if drop_status:
        del non_tensors["lean_status"]
    data = DataProto.from_dict(tensors=tensors, non_tensors=non_tensors)
    if truncate_status:
        # A misaligned column: shorter than the batch. DataProto enforces the length, so
        # the damage has to be done after construction, which is also how a filter that
        # reindexed the batch without carrying the key would leave it.
        data.non_tensor_batch["lean_status"] = np.array(
            [r.status for r in rows][:-1], dtype=object
        )
    out = compute_advantage(
        data,
        adv_estimator=AdvantageEstimator.GRPO,
        num_repeat=size,
        config=AlgoConfig(
            grpo_adv_std_floor=floor,
            neutralize_attempt_penalty_in_all_fail_groups=enabled,
        ),
    )
    advantages = out.batch["advantages"][:, -1].clone()
    return advantages, dict(out.meta_info.get(STATS_KEY, {}))


def reference(scores, valid, uids, floor=0.0):
    """Group-normalise in float64, independently of the implementation under test."""
    per_group = {}
    for score, ok, uid in zip(scores, valid, uids):
        if ok:
            per_group.setdefault(uid, []).append(float(score))
    out = []
    for score, ok, uid in zip(scores, valid, uids):
        if not ok or uid not in per_group:
            out.append(0.0)
            continue
        group = per_group[uid]
        if len(group) == 1:
            mean, std = group[0], 1.0
        else:
            mean = sum(group) / len(group)
            std = math.sqrt(sum((g - mean) ** 2 for g in group) / (len(group) - 1))
        out.append((float(score) - mean) / (max(std, floor) + EPS))
    return out


def all_fail_group(uid="p"):
    """Eight clean failures with 1..8 closed blocks -- the shape the fix targets."""
    return [Row.fail(uid, 1, give_up=True)] + [Row.fail(uid, n) for n in range(2, 9)]


# --------------------------------------------------------------------------- core


def test_all_fail_group_refunds_before_normalisation():
    """The refund lands on the pre-normalisation scalar, not on the advantage.

    The eight rows score [-0.05, 0, 0, 0, -0.02, -0.04, -0.06, -0.08] and must be
    normalised as if they had scored [-0.05, 0, 0, 0, 0, 0, 0, 0]: only the give-up row,
    which stopped after a single failed attempt, sits below the group mean.
    """
    rows = all_fail_group()
    got, _ = run(rows)
    want = reference(
        [r.score + r.excess for r in rows], [r.valid for r in rows], [r.uid for r in rows]
    )
    assert got.tolist() == pytest.approx(want, abs=1e-6)

    # The refunded group is exactly the "give-up is the only thing punished" shape.
    assert got[0] < 0.0
    assert all(a > 0.0 for a in got[1:].tolist())
    # Every non-give-up row gets the identical advantage: attempt count no longer
    # separates rollouts once the group has no success to compare them against.
    assert got[1:].tolist() == pytest.approx([got[1].item()] * 7, abs=1e-6)


def test_post_hoc_correction_would_give_a_different_answer():
    """Normalisation is non-linear: no correction applied afterwards reproduces this.

    This is the whole reason the insertion sits above the id2score loop. If refunding
    after normalisation were equivalent, the implementation would be free to do the easy
    thing; it is not, and the gap is large.
    """
    rows = all_fail_group()
    got, _ = run(rows)
    unrefunded, _ = run(rows, enabled=False)
    scores = [r.score for r in rows]
    std = float(np.std(scores, ddof=1))
    naive = [a + r.excess / (std + EPS) for a, r in zip(unrefunded.tolist(), rows)]
    # Not a rounding difference: the mean moves too, so every row is wrong.
    assert max(abs(a - b) for a, b in zip(got.tolist(), naive)) > 0.5


def test_mixed_group_is_untouched():
    """A group containing a verified rollout keeps today's advantages, bit for bit."""
    rows = [Row.verified("p", attempts=1)] + [Row.fail("p", n) for n in range(2, 9)]
    got, stats = run(rows)
    off, _ = run(rows, enabled=False)
    assert torch.equal(got, off)
    assert stats["lean/attempt_penalty_neutralized_group_rate"] == 0.0
    assert stats["lean/attempt_penalty_added_back_mean"] == 0.0


# ------------------------------------------------- "has verified" is the raw verdict


def test_verified_row_that_paid_penalties_still_counts():
    """The worst verified rollout scores 0.45, so `score == 1.0` is not the test.

    A verified row that opened the cap's worth of extra blocks and never terminated still
    proves the theorem; its group has a success to compare against and must NOT be
    refunded. An implementation keyed on score == 1.0 would misread nearly every
    deep-repair success as a failure and refund its group.
    """
    penalised = Row(
        "p", status="verified", score=WORST_VERIFIED, excess=EXCESS_CAP, valid=True
    )
    assert penalised.score == pytest.approx(WORST_VERIFIED)
    rows = [penalised] + [Row.fail("p", n) for n in range(2, 9)]
    got, stats = run(rows)
    off, _ = run(rows, enabled=False)
    assert torch.equal(got, off)
    assert stats["lean/attempt_penalty_neutralized_group_rate"] == 0.0


def test_renamed_declaration_does_not_count_as_verified():
    """0.7 for the right statement under the wrong name is not a proof.

    `score > 0` would read this group as solved and stop refunding it.
    """
    renamed = Row("p", status="renamed_declaration", score=0.7, excess=0.0, valid=True)
    rows = [renamed] + [Row.fail("p", n) for n in range(2, 9)]
    got, stats = run(rows)
    off, _ = run(rows, enabled=False)
    assert not torch.equal(got, off)
    assert stats["lean/attempt_penalty_neutralized_group_rate"] == 1.0
    want = reference(
        [r.score + r.excess for r in rows], [r.valid for r in rows], [r.uid for r in rows]
    )
    assert got.tolist() == pytest.approx(want, abs=1e-6)


def test_invalid_verified_row_cannot_make_a_group_count_as_solved():
    """valid_reward=False drops the row from the group -- including from the verdict.

    RewardLoopManager zeroes a non-finite score and flips lean_valid_reward to False
    WITHOUT touching lean_status, so a row can read "verified" while GRPO has already
    discarded it. Ungated, that row would suppress the refund for an effectively all-fail
    group. This is why the verdict is computed inside the same loop that applies
    valid_reward_mask, rather than recomputed by the caller.
    """
    ghost = Row("p", status="verified", score=0.0, excess=0.0, valid=False)
    rows = [ghost] + [Row.fail("p", n) for n in range(2, 9)]
    got, stats = run(rows)
    assert stats["lean/attempt_penalty_neutralized_group_rate"] == 1.0
    assert got[0].item() == 0.0  # the invalid row stays zeroed
    want = reference(
        [r.score + r.excess for r in rows], [r.valid for r in rows], [r.uid for r in rows]
    )
    assert got.tolist() == pytest.approx(want, abs=1e-6)


def test_invalid_rows_are_not_resurrected_and_not_counted():
    """An invalid row gets no refund, no advantage, and no place in the metric."""
    rows = [
        Row("p", status="failed", score=-0.08, excess=0.08, valid=False),
        Row.fail("p", 8),
        Row.fail("p", 8),
    ]
    got, stats = run(rows)
    assert got[0].item() == 0.0
    # Two valid rows, each refunded 0.08. An implementation that also refunded the
    # invalid row would report 0.24/3 == 0.08 here.
    assert stats["lean/attempt_penalty_added_back_mean"] == pytest.approx(0.08, abs=1e-7)
    assert stats["lean/attempt_penalty_neutralized_row_rate"] == 1.0


def test_group_with_no_valid_rows_is_excluded_from_the_denominators():
    """A group of nothing but invalid rows has no opinion about whether it was solved."""
    rows = [Row.fail("solved_nothing", 8), Row.fail("solved_nothing", 5)] + [
        Row("all_invalid", status="failed", score=-0.08, excess=0.08, valid=False)
        for _ in range(2)
    ]
    got, stats = run(rows)
    # 1 of 1 group that reached the estimator, not 1 of 2 uids in the batch.
    assert stats["lean/attempt_penalty_neutralized_group_rate"] == 1.0
    assert stats["lean/attempt_penalty_neutralized_row_rate"] == 1.0
    assert got[2].item() == 0.0 and got[3].item() == 0.0


# ------------------------------------------------------------- the silent wrong answers


def test_refund_uses_the_per_row_amount_not_a_constant():
    """Refunding the coefficient would cancel in `score - mean` and change nothing.

    `lean_excess_blocks_penalty_coef` is 0.02 on every row and differs from the applied
    amount by one suffix. Adding a constant to every row in a group shifts the mean by
    the same constant, so the advantages come out bit-identical to today while the
    added-back metric reports a healthy 0.02.
    """
    rows = all_fail_group()
    got, _ = run(rows)
    constant, stats = run(rows, penalty_override=[EXCESS_PER_BLOCK] * len(rows))
    off, _ = run(rows, enabled=False)
    assert torch.equal(constant, off)  # the trap: completely invisible in the advantages
    assert stats["lean/attempt_penalty_added_back_mean"] == pytest.approx(0.02, abs=1e-7)
    assert not torch.equal(got, constant)  # the real implementation is not that


def test_refunding_the_penalty_total_collapses_the_group():
    """Refunding the row's total would cancel the give-up penalty (G) inside all-fail groups.

    `lean_penalty_total` sits two keys away from `lean_excess_blocks_penalty` in the same
    dict literal, and it also carries the non-termination and give-up charges. Refunded,
    every row in this group reconstructs to the same 0.0 and every advantage is exactly
    zero -- the group stops teaching anything at all, which is the opposite of (G)'s
    purpose. The measured target for all-fail groups is corr(attempts, advantage) =
    -0.009 and NOT 0.000 for exactly this reason.
    """
    rows = all_fail_group()
    totals = [-r.score for r in rows]  # what lean_penalty_total holds on these rows
    collapsed, _ = run(rows, penalty_override=totals)
    assert collapsed.tolist() == pytest.approx([0.0] * len(rows), abs=1e-7)
    correct, _ = run(rows)
    assert correct[0].item() < -0.5  # the give-up row is still the one being punished


def test_give_up_row_stays_below_its_group_mean():
    """(G) survives (D): one failed attempt and a stop is still the punished shape."""
    rows = all_fail_group()
    got, _ = run(rows)
    assert got[0].item() < 0.0
    assert got[0].item() < min(a for a in got[1:].tolist())


# --------------------------------------------------------------------------- ordering


def test_std_floor_clamps_the_reconstructed_std():
    """The floor must act on the std computed FROM the refunded scores.

    An all-fail group's spread SHRINKS when the penalty is refunded (0.0309 -> 0.0177
    here), so the floor binds more often after reconstruction, not less. The floor used
    here sits between the two, so flooring the wrong std gives a visibly different answer.
    """
    rows = all_fail_group()
    refunded = [r.score + r.excess for r in rows]
    before = float(np.std([r.score for r in rows], ddof=1))
    after = float(np.std(refunded, ddof=1))
    floor = 0.025
    assert after < floor < before  # the whole point of the chosen value

    got, _ = run(rows, floor=floor)
    want = reference(refunded, [r.valid for r in rows], [r.uid for r in rows], floor=floor)
    assert got.tolist() == pytest.approx(want, abs=1e-6)
    # Flooring before the refund would leave the larger std unclamped and divide by it.
    wrong = [(s - float(np.mean(refunded))) / (max(before, floor) + EPS) for s in refunded]
    assert got.tolist() != pytest.approx(wrong, abs=1e-3)


# ------------------------------------------------------------------- off and fail-open


def test_flag_off_is_byte_identical():
    """With the flag off nothing runs: no refund, no metric, no new float op."""
    rows = all_fail_group()
    off, stats = run(rows, enabled=False)
    assert stats == {}
    want = reference([r.score for r in rows], [r.valid for r in rows], [r.uid for r in rows])
    assert off.tolist() == pytest.approx(want, abs=1e-6)
    # Byte-identical, not merely close, when the feature is on but owes nothing.
    solved = [Row.verified("p", attempts=1)] + [Row.fail("p", n) for n in range(2, 9)]
    assert torch.equal(run(solved, enabled=True)[0], run(solved, enabled=False)[0])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"drop_status": True},
        {"truncate_status": True},
        {"status_override": [None] * 8},
        {"penalty_override": [float("nan")] * 8},
        {"penalty_override": [-0.02] * 8},
    ],
    ids=["missing", "misaligned", "not_strings", "nan", "negative"],
)
def test_bad_columns_fail_open_and_say_so(kwargs):
    """A broken column disables the refund for the batch and reports it.

    Failing the other way -- reading every row as not-verified -- would neutralise EVERY
    group in the batch, the loudest possible wrong answer. A NaN refund would additionally
    poison its group's mean and std, taking every row in the group with it.
    """
    rows = all_fail_group()
    got, stats = run(rows, **kwargs)
    off, _ = run(rows, enabled=False)
    assert torch.equal(got, off)
    assert stats["lean/attempt_penalty_neutralize_unavailable"] == 1.0
    assert "lean/attempt_penalty_neutralized_group_rate" not in stats


def test_healthy_batch_reports_the_feature_as_available():
    """The unavailable series must be 0.0 on a good batch, so a flat 1.0 is visible."""
    _, stats = run(all_fail_group())
    assert stats["lean/attempt_penalty_neutralize_unavailable"] == 0.0


# --------------------------------------------------------------------------- metrics


def test_batch_level_metric_arithmetic():
    """Four groups, hand-counted: two refunded, two not."""
    rows = []
    for uid in ("fail_a", "fail_b"):
        rows += [Row.fail(uid, 8), Row.fail(uid, 5)]  # 0.08 and 0.02 refunded each
    for uid in ("solved_a", "solved_b"):
        rows += [Row.verified(uid, attempts=1), Row.fail(uid, 8)]
    _, stats = run(rows)
    assert stats["lean/attempt_penalty_neutralized_group_rate"] == pytest.approx(0.5)
    assert stats["lean/attempt_penalty_neutralized_row_rate"] == pytest.approx(0.5)
    total = 2 * (0.08 + 0.02)
    assert stats["lean/attempt_penalty_added_back_mean"] == pytest.approx(total / 8, abs=1e-7)
    assert stats["lean/attempt_penalty_added_back_mean_neutralized"] == pytest.approx(
        total / 4, abs=1e-7
    )


# --------------------------------------------------------------------------- config


def test_flag_is_declared_in_the_dataclass_and_defaults_on():
    assert AlgoConfig().neutralize_attempt_penalty_in_all_fail_groups is True


@pytest.mark.parametrize("name", ["ppo_trainer.yaml", "ppo_megatron_trainer.yaml"])
def test_flag_is_declared_in_both_trainer_yamls(name):
    """A key missing from the schema makes a plain override a Hydra struct error.

    The megatron schema is independent of ppo_trainer.yaml, so both need it or a launch
    that overrides the flag dies at composition time rather than at the first step.
    """
    from pathlib import Path

    from omegaconf import OmegaConf

    import verl

    path = Path(verl.__file__).resolve().parent / "trainer" / "config" / name
    cfg = OmegaConf.load(path)
    assert cfg.algorithm.neutralize_attempt_penalty_in_all_fail_groups is True
    OmegaConf.set_struct(cfg, True)
    # The struct-mode assignment a launcher performs; raises if the key is undeclared.
    cfg.algorithm.neutralize_attempt_penalty_in_all_fail_groups = False


def test_launcher_passes_the_flag_through():
    """grpo.sh must both declare the env default and forward it to Hydra."""
    from pathlib import Path

    script = (
        Path(__file__).resolve().parents[1] / "src" / "training" / "grpo" / "grpo.sh"
    ).read_text()
    assert "NEUTRALIZE_ATTEMPT_PENALTY_ALL_FAIL=${NEUTRALIZE_ATTEMPT_PENALTY_ALL_FAIL:-True}" in script
    assert (
        'algorithm.neutralize_attempt_penalty_in_all_fail_groups="${NEUTRALIZE_ATTEMPT_PENALTY_ALL_FAIL}"'
        in script
    )


# --------------------------------------------------------------------------- invariants


def test_verified_always_outranks_every_non_verified_outcome():
    """Asserted numerically, not assumed: the refund must not invert the ladder.

    The refund only ever ADDS to a non-verified row, so the arithmetic that keeps the
    worst verified rollout (0.45) above the best failure (0.0) has to be rechecked here:
    a refunded failure recovers at most its excess penalty and lands back at its
    unshaped 0.0, never above it.
    """
    worst_verified = 1.0 - NO_TERMINATION - EXCESS_CAP
    assert worst_verified == pytest.approx(WORST_VERIFIED)
    for attempts in range(1, 32):
        for give_up in (False, True):
            if give_up and attempts != 1:
                continue
            row = Row.fail("p", attempts, give_up=give_up, terminated=False)
            refunded = row.score + row.excess
            assert refunded <= 0.0
            assert refunded < worst_verified
    # The excess ramp and the give-up penalty are mutually exclusive, so refunding the
    # excess term can never hand a give-up row its 0.05 back.
    assert excess_penalty(1) == 0.0


# ------------------------------------------------- "must not influence the group at all"


def test_attempt_count_cannot_influence_an_all_fail_group_at_all():
    """The requirement stated directly: change only the attempt counts, change nothing.

    Two all-fail groups identical in every priced respect except how many closed blocks
    each rollout used must come out with identical advantages. This is stronger than
    "the correlation drops": it says the excess-attempt term contributes exactly zero to
    the spread, so there is no residual for normalisation to rescale back to full
    strength. The second group's counts run 9..15, well past the cap's knee, so the
    refund is exercised at its ceiling too.
    """
    shallow = [Row.fail("p", 1, give_up=True)] + [Row.fail("p", n) for n in range(2, 9)]
    deep = [Row.fail("q", 1, give_up=True)] + [Row.fail("q", n) for n in range(9, 16)]
    assert [r.excess for r in shallow] != [r.excess for r in deep]
    assert max(r.excess for r in deep) < EXCESS_CAP  # not flattened by the cap alone
    got_shallow, _ = run(shallow)
    got_deep, _ = run(deep)
    assert torch.equal(got_shallow, got_deep)

    # Today the same pair differ sharply -- this is the behaviour being removed.
    assert not torch.equal(run(shallow, enabled=False)[0], run(deep, enabled=False)[0])


def test_non_termination_residual_survives_the_refund():
    """Only the excess term is refunded, so the all-fail residual is not exactly zero.

    The brief's simulated target for all-fail groups is corr(attempts, advantage)
    = -0.009 and NOT 0.000: what is left is the non-termination penalty, which still
    correlates with attempt count because long flailing rollouts run into the generation
    cap. An implementation that refunded the row's whole penalty total would drive that
    residual to exactly zero -- see test_refunding_the_penalty_total_collapses_the_group.
    """
    # Deep-repair rows that also ran out of budget and never stopped cleanly.
    rows = [Row.fail("p", n, terminated=n < 5) for n in range(1, 9)]
    got, _ = run(rows)
    refunded = [r.score + r.excess for r in rows]
    assert refunded == pytest.approx([0.0] * 4 + [-NO_TERMINATION] * 4, abs=1e-7)
    # The non-terminating rows are still pushed down, and the spread is still real.
    assert all(a > 0.0 for a in got[:4].tolist())
    assert all(a < 0.0 for a in got[4:].tolist())
    # Deterministic for this step shape: the residual is real and strongly negative,
    # not the exactly-zero a penalty-total refund would produce.
    assert float(np.corrcoef(range(1, 9), got.tolist())[0, 1]) == pytest.approx(-0.8729, abs=1e-3)
    totals, _ = run(rows, penalty_override=[-r.score for r in rows])
    assert totals.tolist() == pytest.approx([0.0] * 8, abs=1e-7)


def test_non_lean_batch_emits_no_lean_metric():
    """The flag defaults on, so a batch with no Lean columns must stay silent.

    Otherwise every upstream non-Lean run would log lean/... = 1.0 on every step. The
    unavailable signal is gated on the batch carrying some lean_ column, which is what a
    genuine regression (one of the two columns dropped by a filter) still looks like.
    """
    size = 4
    token_level_rewards = torch.zeros(size, 4)
    token_level_rewards[:, -1] = torch.tensor([0.0, 1.0, 0.0, 1.0])
    data = DataProto.from_dict(
        tensors={
            "token_level_rewards": token_level_rewards,
            "response_mask": torch.ones(size, 4),
        },
        non_tensors={"uid": np.array(["p"] * size, dtype=object)},
    )
    out = compute_advantage(
        data,
        adv_estimator=AdvantageEstimator.GRPO,
        num_repeat=size,
        config=AlgoConfig(neutralize_attempt_penalty_in_all_fail_groups=True),
    )
    assert STATS_KEY not in out.meta_info
    assert torch.isfinite(out.batch["advantages"]).all()


def test_works_when_valid_reward_mask_is_absent():
    """A reachable production path: _lean_valid_reward_mask returns None on a short column.

    core_algos then defaults every row to valid, and the refund must use that same
    default rather than assuming the tensor exists.
    """
    rows = all_fail_group()
    size = len(rows)
    token_level_rewards = torch.zeros(size, 4)
    token_level_rewards[:, -1] = torch.tensor([r.score for r in rows], dtype=torch.float32)
    data = DataProto.from_dict(
        tensors={
            "token_level_rewards": token_level_rewards,
            "response_mask": torch.ones(size, 4),
        },
        non_tensors={
            "uid": np.array([r.uid for r in rows], dtype=object),
            "lean_excess_blocks_penalty": np.array([r.excess for r in rows], dtype=object),
            "lean_status": np.array([r.status for r in rows], dtype=object),
        },
    )
    out = compute_advantage(
        data,
        adv_estimator=AdvantageEstimator.GRPO,
        num_repeat=size,
        config=AlgoConfig(neutralize_attempt_penalty_in_all_fail_groups=True),
    )
    got = out.batch["advantages"][:, -1]
    want = reference(
        [r.score + r.excess for r in rows], [True] * size, [r.uid for r in rows]
    )
    assert got.tolist() == pytest.approx(want, abs=1e-6)
    assert out.meta_info[STATS_KEY]["lean/attempt_penalty_neutralized_group_rate"] == 1.0
