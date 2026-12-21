"""The training metric surface: duplicates suppressed, and the solved rate exists.

Two changes are pinned here, both measured on a training run before anything was written:

1. Over its last 15 steps, six critic/* keys were byte-identical twins -- critic/rewards/*
   of critic/score/* (KL is in the loss, so token_level_rewards is a copy) and
   critic/returns/* of critic/advantages/* (GRPO returns ARE advantages) -- plus the whole
   response_length_non_aborted/* family duplicating response_length/* (nothing aborts in a
   synchronous pipeline). compute_data_metrics now suppresses each family exactly while it
   is a verbatim copy, by tensor equality, so configs where the pairs genuinely diverge
   (kl-in-reward, GAE, async aborts) are untouched.

2. No published series answered "how many PROMPTS got at least one verified rollout" --
   lean/status_rate/verified is pass@1 over rollouts and rises when already-solved
   problems get re-solved more often. lean/solved_rate is pass@n over uid groups and rises
   only when a problem gets its FIRST solution.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verl")
pytest.importorskip("lean_interact")

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from training.grpo.lean_reward import mixed_script_corruption  # noqa: E402
from verl import DataProto  # noqa: E402
from verl.trainer.ppo.metric_utils import compute_data_metrics  # noqa: E402
from verl.trainer.ppo.ray_trainer import RayPPOTrainer  # noqa: E402


def _diag(infos: dict, uids=None) -> dict:
    """Call the real method unbound: it touches no instance state."""
    return RayPPOTrainer._lean_reward_diagnostics(None, torch.zeros(1), infos, uids=uids)


class LeanSolvedRateTests(unittest.TestCase):
    # 3 prompts x 4 rollouts. p0 solved once, p1 solved three times, p2 never:
    # solved_rate 2/3, while verified rate is 4/12 -- different numbers by construction.
    UIDS = ["p0"] * 4 + ["p1"] * 4 + ["p2"] * 4
    STATUSES = (
        ["verified", "invalid_proof", "invalid_proof", "lean_timeout"]
        + ["verified", "verified", "verified", "invalid_proof"]
        + ["invalid_proof", "invalid_proof", "lean_timeout", "no_lean_code"]
    )

    def test_solved_rate_is_the_fraction_of_groups_with_a_verified_rollout(self):
        md = _diag({"lean_status": list(self.STATUSES)}, uids=list(self.UIDS))
        self.assertAlmostEqual(md["lean/solved_rate"], 2 / 3)

    def test_it_is_not_the_verified_rate(self):
        """One prompt solved 3x and another 1x contribute equally. If someone 'simplifies'
        this into a mean over rollouts, this catches it."""
        md = _diag({"lean_status": list(self.STATUSES)}, uids=list(self.UIDS))
        self.assertAlmostEqual(md["lean/status_rate/verified"], 4 / 12)
        self.assertNotAlmostEqual(md["lean/solved_rate"], md["lean/status_rate/verified"])

    def test_an_all_fail_batch_reads_zero_and_an_all_solved_batch_reads_one(self):
        md = _diag({"lean_status": ["invalid_proof"] * 4}, uids=["a"] * 2 + ["b"] * 2)
        self.assertEqual(md["lean/solved_rate"], 0.0)
        md = _diag({"lean_status": ["verified"] * 4}, uids=["a"] * 2 + ["b"] * 2)
        self.assertEqual(md["lean/solved_rate"], 1.0)

    def test_absent_without_uids(self):
        """Callers that cannot say which rows share a prompt get no group metric rather
        than a wrong one (every row its own group would read as the verified rate)."""
        md = _diag({"lean_status": list(self.STATUSES)})
        self.assertNotIn("lean/solved_rate", md)

    def test_absent_on_a_length_mismatch(self):
        md = _diag({"lean_status": list(self.STATUSES)}, uids=["p0", "p1"])
        self.assertNotIn("lean/solved_rate", md)


def _batch(
    n=4,
    resp_len=3,
    rewards_equal_scores=True,
    returns_equal_advantages=True,
    with_abort=False,
):
    """The smallest DataProto compute_data_metrics accepts: 2 prompt + 3 response tokens."""
    prompt_len = 2
    attn = torch.ones(n, prompt_len + resp_len, dtype=torch.long)
    if with_abort:
        attn[0, prompt_len:] = 0  # row 0: zero response tokens = aborted
    scores = torch.rand(n, resp_len)
    rewards = scores.clone() if rewards_equal_scores else scores - 0.25
    adv = torch.rand(n, resp_len)
    ret = adv.clone() if returns_equal_advantages else adv + 1.0
    return DataProto.from_dict(
        tensors={
            "token_level_scores": scores,
            "token_level_rewards": rewards,
            "advantages": adv,
            "returns": ret,
            "responses": torch.ones(n, resp_len, dtype=torch.long),
            "attention_mask": attn,
            "response_mask": attn[:, prompt_len:].clone(),
        }
    )


class CriticMetricDedupTests(unittest.TestCase):
    def test_verbatim_twins_are_suppressed(self):
        """The GRPO + kl-in-loss configuration of every run in this programme."""
        md = compute_data_metrics(_batch(), use_critic=False)
        for stat in ("mean", "max", "min"):
            self.assertIn(f"critic/score/{stat}", md)
            self.assertIn(f"critic/advantages/{stat}", md)
            self.assertNotIn(f"critic/rewards/{stat}", md)
            self.assertNotIn(f"critic/returns/{stat}", md)

    def test_rewards_reappear_the_moment_they_differ(self):
        """kl-in-reward configs still get both families, values intact."""
        md = compute_data_metrics(_batch(rewards_equal_scores=False), use_critic=False)
        self.assertIn("critic/rewards/mean", md)
        self.assertAlmostEqual(
            md["critic/rewards/mean"], md["critic/score/mean"] - 0.25 * 3, places=5
        )

    def test_returns_reappear_the_moment_they_differ(self):
        """GAE-style configs still get both families."""
        md = compute_data_metrics(_batch(returns_equal_advantages=False), use_critic=False)
        self.assertIn("critic/returns/mean", md)
        self.assertAlmostEqual(md["critic/returns/mean"], md["critic/advantages/mean"] + 1.0, places=5)

    def test_non_aborted_family_suppressed_without_aborts(self):
        md = compute_data_metrics(_batch(), use_critic=False)
        self.assertIn("response_length/mean", md)
        self.assertNotIn("response_length_non_aborted/mean", md)

    def test_non_aborted_family_present_with_an_abort(self):
        """And genuinely different: the aborted row's zero length skews only the full-batch
        family, which is the reason the second family exists upstream."""
        md = compute_data_metrics(_batch(with_abort=True), use_critic=False)
        self.assertIn("response_length_non_aborted/mean", md)
        self.assertGreater(md["response_length_non_aborted/mean"], md["response_length/mean"])


class MixedScriptCorruptionTests(unittest.TestCase):
    """The mixed-script corruption detector, now live.

    Thresholds are load-bearing: >=3 of the 8 non-Greek script families, >=3 chars each,
    >=30 total, in the FINAL 2,000 chars only. Greek is deliberately not a family --
    Lean proofs are full of it legitimately.
    """

    # 12 chars each of Han, Cyrillic, Arabic = 3 families, 36 total.
    CORRUPT_TAIL = "中文乱码测试中文乱码测试 русскийтексто здесь عربيعربيعربي "

    def test_healthy_lean_with_greek_and_math_is_clean(self):
        proof = ("theorem t (α β γ : ℕ) (h : ∀ ε > 0, α ≤ β + γ) : True := by\n"
                 "  simp [Finset.sum_range_succ]\n  <;> omega\n") * 60
        self.assertFalse(mixed_script_corruption(proof))

    def test_degenerate_mixed_script_tail_is_flagged(self):
        self.assertTrue(mixed_script_corruption("theorem t : True := by trivial\n" + self.CORRUPT_TAIL))

    def test_two_families_are_not_enough(self):
        """A bilingual quote in a comment must never trip the alarm."""
        self.assertFalse(mixed_script_corruption("中文" * 30 + "русский" * 10))

    def test_total_below_thirty_is_not_enough(self):
        # 3 families x 3 chars = 9 total: families pass, total does not.
        self.assertFalse(mixed_script_corruption("中文乱 рус عرب"))

    def test_only_the_final_2000_chars_are_scanned(self):
        """Corruption the model recovered from >2K chars before the end is not a flag --
        the detector targets degenerate TAILS, matching the offline analysis."""
        self.assertFalse(mixed_script_corruption(self.CORRUPT_TAIL + "omega <;> simp\n" * 200))

    def test_the_rate_is_aggregated(self):
        md = _diag({"corruption_flag": [0.0, 0.0, 1.0, 0.0], "lean_status": ["verified"] * 4})
        self.assertAlmostEqual(md["lean/corruption_rate"], 0.25)


def _adv_batch(rows):
    """rows: (advantage, response_tokens, closed_blocks, verified). Builds the post-
    compute_advantage batch shape _lean_advantage_diagnostics reads."""
    n, width = len(rows), 6
    adv = torch.zeros(n, width)
    mask = torch.zeros(n, width)
    for i, (a, tok, _blocks, _v) in enumerate(rows):
        adv[i, :tok] = a
        mask[i, :tok] = 1.0
    batch = DataProto.from_dict(tensors={"advantages": adv, "response_mask": mask})
    batch.non_tensor_batch["lean_closed_blocks"] = np.array([float(b) for _, _, b, _ in rows], dtype=object)
    batch.non_tensor_batch["lean_verified"] = np.array([float(v) for _, _, _, v in rows], dtype=object)
    return batch


class LeanAdvantageDiagnosticsTests(unittest.TestCase):
    """The series both post-mortems needed and had to reconstruct offline -- wrongly, twice
    (pre-refund scores, population std). Reading the real advantages tensor is the fix."""

    def _run(self, batch):
        return RayPPOTrainer._lean_advantage_diagnostics(None, batch)

    def test_class_means_and_counts(self):
        md = self._run(_adv_batch([
            (0.5, 4, 1, True),    # one-shot success
            (0.1, 4, 1, False),   # one-shot fail
            (0.8, 4, 3, True),    # 2-4 repair, success
            (-0.4, 4, 2, False),  # 2-4 repair, fail
            (-0.6, 4, 7, False),  # 5+ flail
        ]))
        self.assertEqual(md["lean/adv/one_shot_n"], 2.0)
        self.assertAlmostEqual(md["lean/adv/one_shot"], 0.3, places=5)
        self.assertEqual(md["lean/adv/repair_2_4_n"], 2.0)
        self.assertAlmostEqual(md["lean/adv/repair_2_4"], 0.2, places=5)
        self.assertEqual(md["lean/adv/repair_5plus_n"], 1.0)
        self.assertAlmostEqual(md["lean/adv/repair_5plus"], -0.6, places=5)
        self.assertAlmostEqual(md["lean/adv/repair_success"], 0.8, places=5)
        self.assertAlmostEqual(md["lean/adv/repair_fail"], -0.5, places=5)

    def test_counts_always_emitted_means_only_when_populated(self):
        """repair_2_4_n hitting zero IS the collapse signal -- the count series must never
        gap, and the mean must never be a NaN standing in for 'nobody repaired'."""
        md = self._run(_adv_batch([(0.5, 4, 1, True)]))
        self.assertEqual(md["lean/adv/repair_2_4_n"], 0.0)
        self.assertEqual(md["lean/adv/repair_5plus_n"], 0.0)
        self.assertNotIn("lean/adv/repair_2_4", md)
        self.assertNotIn("lean/adv/repair_5plus", md)

    def test_zero_token_rows_are_excluded(self):
        md = self._run(_adv_batch([(0.5, 4, 1, True), (9.9, 0, 1, True)]))
        self.assertEqual(md["lean/adv/one_shot_n"], 1.0)
        self.assertAlmostEqual(md["lean/adv/one_shot"], 0.5, places=5)

    def test_length_mismatch_returns_nothing(self):
        batch = _adv_batch([(0.5, 4, 1, True), (0.1, 4, 1, False)])
        batch.non_tensor_batch["lean_closed_blocks"] = np.array([1.0], dtype=object)
        self.assertEqual(self._run(batch), {})

    def test_absent_fields_return_nothing(self):
        batch = _adv_batch([(0.5, 4, 1, True)])
        del batch.non_tensor_batch["lean_verified"]
        self.assertEqual(self._run(batch), {})


if __name__ == "__main__":
    unittest.main()
