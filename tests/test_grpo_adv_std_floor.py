"""Guards for the GRPO group-std floor and the Lean timeout penalty.

The floor exists because GRPO divides by the group's reward spread. When the only
variance in a group comes from a small shaping term -- such as the Lean timeout
penalty -- that spread is itself proportional to the term, so the coefficient
cancels between numerator and denominator and *any* penalty is rescaled to full
strength. Flooring the denominator restores proportionality.

The floor must be a no-op wherever a group has real correctness variance, so it sits
just below the smallest std such a group can have. For a 0/1 reward with k successes
out of G the sample variance is k(G-k)/(G(G-1)), minimised at k=1 or k=G-1 giving 1/G
-- hence 1/sqrt(G). The reward set is no longer binary though: RENAMED_DECLARATION_REWARD
pays 0.7 for the right statement under the wrong name, so the smallest meaningful gap is
0.3 and the floor is MIN_REWARD_GAP / sqrt(G). Using the binary value would suppress the
signal separating an exact proof from a renamed one by 3.3x.

These tests exercise the WIRED path (compute_advantage), not the inner function.
The first version of this change passed a direct-call test while the config was
never forwarded, leaving the floor silently inactive in training.
"""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verl")

from verl.protocol import DataProto  # noqa: E402
from verl.trainer.config.algorithm import AlgoConfig  # noqa: E402
from verl.trainer.ppo.core_algos import AdvantageEstimator  # noqa: E402
from verl.trainer.ppo.ray_trainer import compute_advantage  # noqa: E402

GROUP = 8

# Mirrors grpo.sh. The gap factor is what keeps the floor below the smallest std a
# group with real correctness variance can have; see MIN_REWARD_GAP.
_spec = importlib.util.spec_from_file_location(
    "lcu_for_floor",
    Path(__file__).resolve().parents[1] / "src" / "training" / "grpo" / "lean_code_utils.py",
)
_lcu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_lcu)
FLOOR = _lcu.MIN_REWARD_GAP * (1.0 - 1e-6) / math.sqrt(GROUP)


def _advantages(rewards, floor):
    """Run one group through the real compute_advantage path."""
    size = len(rewards)
    token_level_rewards = torch.zeros(size, 4)
    token_level_rewards[:, -1] = torch.tensor(rewards)
    data = DataProto.from_dict(
        tensors={
            "token_level_rewards": token_level_rewards,
            "response_mask": torch.ones(size, 4),
        },
        non_tensors={"uid": np.array(["prompt"] * size, dtype=object)},
    )
    out = compute_advantage(
        data,
        adv_estimator=AdvantageEstimator.GRPO,
        num_repeat=size,
        config=AlgoConfig(grpo_adv_std_floor=floor),
    )
    return [out.batch["advantages"][i, -1].item() for i in range(size)]


def test_floor_is_reachable_through_compute_advantage():
    """The floor must actually reach the estimator, not sit unread in the config."""
    timeout, failure = _advantages([-0.02] + [0.0] * 7, FLOOR)[:2]
    # Without the floor this group's std collapses to ~0.00707 and the timeout
    # advantage blows up to about -2.47. The floored values are that ratio tamed.
    assert timeout == pytest.approx(-0.049497, abs=1e-4)
    assert failure == pytest.approx(0.007071, abs=1e-4)


def test_floor_disabled_reproduces_the_collapse():
    """Guards the guard: with the floor off the advantage must blow up."""
    timeout = _advantages([-0.02] + [0.0] * 7, 0.0)[0]
    assert timeout == pytest.approx(-2.4745, abs=1e-2)


def test_penalty_coefficient_matters_only_with_the_floor():
    """A 50x change in lambda must be ~invisible without the floor, ~50x with it.

    Not exact cancellation: the estimator adds epsilon=1e-6 to the denominator, so
    the no-floor advantages differ by a fraction of a percent rather than not at all.
    """
    lo, hi = 0.002, 0.1  # 50x apart
    without_lo = _advantages([0.0] * 6 + [-lo] * 2, 0.0)[-1]
    without_hi = _advantages([0.0] * 6 + [-hi] * 2, 0.0)[-1]
    floored_lo = _advantages([0.0] * 6 + [-lo] * 2, FLOOR)[-1]
    floored_hi = _advantages([0.0] * 6 + [-hi] * 2, FLOOR)[-1]

    assert without_hi / without_lo == pytest.approx(1.0, abs=0.02), (
        "without the floor lambda cancels: a 50x change must move the advantage <2%"
    )
    assert floored_hi / floored_lo == pytest.approx(hi / lo, rel=1e-3), (
        "with the floor the advantage must scale linearly with lambda"
    )


@pytest.mark.parametrize("n_verified", [1, 2, 4, 7])
def test_floor_never_touches_a_group_with_correctness_variance(n_verified):
    rewards = [1.0] * n_verified + [0.0] * (GROUP - n_verified)
    assert _advantages(rewards, 0.0) == pytest.approx(_advantages(rewards, FLOOR))


@pytest.mark.parametrize("rewards", [[1.0] * GROUP, [0.0] * GROUP])
def test_uniform_groups_stay_at_zero_advantage(rewards):
    assert _advantages(rewards, FLOOR) == pytest.approx([0.0] * GROUP)


def test_timeout_costs_slightly_more_than_an_honest_failure():
    verified, failure = _advantages([1.0] + [0.0] * 7, FLOOR)[:2]
    mixed = _advantages([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.02, -0.02], FLOOR)
    assert mixed[0] > 0 > mixed[1] > mixed[-1], "verified > failure > timeout"
    ratio = abs(mixed[-1] / mixed[1])
    assert 1.0 < ratio < 1.3, f"timeout should cost a little more than a failure, got {ratio:.2f}x"
    assert verified > 0 and failure < 0


def test_launcher_floor_matches_the_reward_gap():
    """grpo.sh hardcodes 0.3; it must stay equal to 1.0 - RENAMED_DECLARATION_REWARD."""
    launcher = (
        Path(__file__).resolve().parents[1] / "src" / "training" / "grpo" / "grpo.sh"
    ).read_text()
    assert f"repr({_lcu.MIN_REWARD_GAP} * (1.0 - 1e-6) / math.sqrt(" in launcher, (
        "the launcher's floor expression drifted from MIN_REWARD_GAP; if the reward set "
        "gains a tier, the floor must shrink with it or it will suppress the new signal"
    )


def test_floor_tracks_the_smallest_meaningful_reward_gap():
    """The floor must never bind on a group separated by the smallest real gap.

    With a binary reward that gap is 1.0. Reintroducing a partial-credit tier would
    shrink it, and leaving the floor at 1/sqrt(G) would then flatten exactly the signal
    the tier adds -- by 3.3x for a 0.7 tier.
    """
    gap = _lcu.MIN_REWARD_GAP
    rewards = [gap] + [0.0] * (GROUP - 1)
    assert _advantages(rewards, 0.0) == pytest.approx(_advantages(rewards, FLOOR))


def test_the_wasted_budget_rewards_do_not_disturb_the_floor():
    """no_lean_code and lean_timeout share one price, and neither shrinks the reward gap.

    Both mean the rollout burned its whole budget and produced nothing checkable, so
    they are priced identically at -penalty. The smallest MEANINGFUL gap is still the
    1.0 between a failed proof and a verified one, so the floor stays at
    MIN_REWARD_GAP/sqrt(G) and must remain a no-op on any group with real correctness
    variance -- including one that mixes both wasted-budget outcomes with a success.
    """
    mixed = [1.0, 0.0, 0.0, 0.0, -0.02, -0.02, -0.02, 0.0]
    assert _advantages(mixed, 0.0) == pytest.approx(_advantages(mixed, FLOOR))
    verified, failure, wasted = _advantages(mixed, FLOOR)[0], _advantages(mixed, FLOOR)[1], _advantages(mixed, FLOOR)[4]
    assert verified > 0 > failure > wasted, "verified > honest failure > wasted budget"


def test_a_group_of_only_wasted_budget_rows_is_tamed_by_the_floor():
    """All-timeout / all-no-code groups have tiny spread; without the floor lambda cancels."""
    rewards = [-0.02] * 4 + [0.0] * 4
    unfloored = _advantages(rewards, 0.0)[0]
    floored = _advantages(rewards, FLOOR)[0]
    assert abs(floored) < abs(unfloored) / 10, "the floor must damp a shaping-only group"
