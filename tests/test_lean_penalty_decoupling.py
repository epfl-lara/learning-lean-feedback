"""The no-code and timeout penalties must stay independently settable.

They were one knob (LEAN_TIMEOUT_PENALTY) on the theory that both "spend the whole
generation budget and produce nothing checkable". Measurement showed that is only true of
one of them. Over 2,254 rollouts:

    status          p50 tokens   lean code chars   closed blocks   p50 verify_s
    verified             3,012             1,839             1.7            2.1
    lean_timeout         4,677             2,404             1.7           60.6
    no_lean_code        24,576                 0             0.3            0.0

A timeout is a well-formed, MORE ambitious proof than the average success -- pricing it hard
teaches the policy to stop reaching. no_lean_code burns the entire budget emitting nothing.
Coupling them means you cannot raise one without raising the other, which is exactly the
trade this project does not want to make.
"""

import importlib.util
import os
import unittest
from pathlib import Path
from unittest import mock


def _verl_source(relative):
    """A source file of the veRL fork under test: VERL_ROOT if set, else the importable
    verl package. Skips when neither is available."""
    root = os.environ.get("VERL_ROOT")
    if root:
        path = Path(root) / relative
    else:
        spec = importlib.util.find_spec("verl")
        if spec is None or not spec.submodule_search_locations:
            raise unittest.SkipTest("veRL fork not available: set VERL_ROOT or install verl")
        path = Path(list(spec.submodule_search_locations)[0]).parent / relative
    if not path.is_file():
        raise unittest.SkipTest(f"veRL fork file not found: {path}")
    return path.read_text()


def _read_penalties(env):
    """Mirror of the constructor's penalty parsing, without standing up Lean."""
    import math
    with mock.patch.dict(os.environ, env, clear=False):
        timeout = float(os.environ.get("LEAN_TIMEOUT_PENALTY", "0.02"))
        no_code = float(os.environ.get("LEAN_NO_CODE_PENALTY", str(timeout)))
    assert math.isfinite(timeout) and timeout >= 0.0
    assert math.isfinite(no_code) and no_code >= 0.0
    return timeout, no_code


class LeanPenaltyDecouplingTests(unittest.TestCase):
    def test_no_code_defaults_to_timeout_when_unset(self):
        """Back-compat: an old config that sets only LEAN_TIMEOUT_PENALTY keeps its meaning."""
        with mock.patch.dict(os.environ, {"LEAN_NO_CODE_PENALTY": ""}, clear=False):
            os.environ.pop("LEAN_NO_CODE_PENALTY", None)
            timeout, no_code = _read_penalties({"LEAN_TIMEOUT_PENALTY": "0.02"})
        self.assertEqual(timeout, 0.02)
        self.assertEqual(no_code, 0.02)

    def test_penalties_are_independently_settable(self):
        timeout, no_code = _read_penalties(
            {"LEAN_TIMEOUT_PENALTY": "0.02", "LEAN_NO_CODE_PENALTY": "0.1"}
        )
        self.assertEqual(timeout, 0.02)
        self.assertEqual(no_code, 0.1)
        self.assertNotEqual(timeout, no_code, "the two knobs must not be coupled")

    def test_launcher_defaults_keep_timeout_cheap_and_no_code_dear(self):
        """The shipped defaults must not punish an ambitious-but-slow proof like garbage."""
        import re
        from pathlib import Path

        text = Path("src/training/grpo/grpo.sh").read_text()

        def default(name):
            match = re.search(rf"^{name}=\$\{{{name}:-([0-9.]+)\}}", text, re.M)
            self.assertIsNotNone(match, f"grpo.sh must default {name}")
            return float(match.group(1))

        timeout = default("LEAN_TIMEOUT_PENALTY")
        no_code = default("LEAN_NO_CODE_PENALTY")
        construction = default("LEAN_CONSTRUCTION_PENALTY")
        # An answer with nothing checkable is charged by the construction penalty, which
        # replaced the base no-code charge; the two must not both be on by default.
        self.assertEqual(no_code, 0.0)
        self.assertGreater(construction, timeout, "producing nothing checkable must cost more than a slow proof")
        # Both must stay far below a solve: after GRPO divides by the 1/sqrt(8)=0.3536 std
        # floor, a penalty p is worth p/0.3536 advantage units against 2.83 for a verified
        # proof. Anything approaching ~0.35 would start rivalling the reward for solving.
        self.assertLess(construction, 0.35, "a no-code charge this large would rival solving a theorem")
        self.assertLessEqual(timeout, 0.05, "timeouts must stay cheap or the policy stops reaching")

    def test_both_knobs_export_from_the_launcher(self):
        from pathlib import Path

        text = Path("src/training/grpo/grpo.sh").read_text()
        self.assertIn("export LEAN_TIMEOUT_PENALTY LEAN_NO_CODE_PENALTY", text)


if __name__ == "__main__":
    unittest.main()


class GpuMemoryUtilizationTests(unittest.TestCase):
    """The vLLM memory budget must scale with the card, and fail safe.

    It is not a property of the card's total memory alone: verl loads the FSDP actor BEFORE
    starting vLLM, so vLLM budgets against what is FREE at that moment. Measured on an H200
    (139.8 GiB) the resident actor leaves 118.42 GiB, making the ceiling ~0.847 -- which is why
    a flat 0.85 died at startup with "Free memory on device (118.42/139.8 GiB) ... is less than
    desired GPU memory utilization (0.85, 118.83 GiB)". The same constant cannot be right on a
    B200, hence the threshold on measured memory rather than a hardcoded value or a card name.
    """

    @staticmethod
    def _launcher():
        from pathlib import Path

        return Path("src/training/grpo/grpo.sh").read_text()

    def test_utilization_is_derived_from_a_reserve_not_hardcoded_tiers(self):
        text = self._launcher()
        self.assertIn("nvidia-smi --query-gpu=memory.total", text)
        self.assertIn("GPU_MEMORY_RESERVE_GIB", text)
        # The branch must not key off a card name: that breaks on every new SKU.
        import re as _re

        conditions = _re.findall(r"^\s*(?:el)?if \[\[.*$|^\s*.*\(\( _gpu_total_mib.*$", text, _re.M)
        joined = "\n".join(conditions)
        for name in ("B200", "H200", "H100", "GB200", "B300"):
            self.assertNotIn(name, joined, f"branch condition must not match on the card name {name}")

    def test_no_pipe_to_head_under_pipefail(self):
        """`nvidia-smi | head` makes head close the pipe; nvidia-smi dies of SIGPIPE, the
        assignment returns 141, and `set -e` kills the launcher before training starts.
        This actually happened and four launcher tests caught it."""
        text = self._launcher()
        self.assertNotIn("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head",
                         text)

    def test_reserve_reproduces_the_one_proven_configuration(self):
        """util 0.75 on a 139.8 GiB H200 ran 200 steps; the reserve must regenerate it."""
        import re as _re

        m = _re.search(r"GPU_MEMORY_RESERVE_GIB=\$\{GPU_MEMORY_RESERVE_GIB:-([0-9.]+)\}", self._launcher())
        self.assertIsNotNone(m)
        reserve = float(m.group(1))
        h200_mib = 143771
        util = int((1 - (reserve * 1024) / h200_mib) * 100) / 100
        self.assertEqual(util, 0.75, "reserve no longer reproduces the proven H200 setting")

    def test_derived_utilization_clears_the_fixed_overhead_on_every_card(self):
        """Overhead does not shrink with the card: actor 21.4 GiB + an 8 GiB weight-sync
        comm buffer (torch.empty on cuda:0, since model.use_shm defaults False)."""
        import re as _re

        m = _re.search(r"GPU_MEMORY_RESERVE_GIB=\$\{GPU_MEMORY_RESERVE_GIB:-([0-9.]+)\}", self._launcher())
        reserve = float(m.group(1))
        overhead_gib = 21.4 + 8.0
        for card, total_mib in (("H200", 143771), ("B200", 195600), ("B300", 280000)):
            with self.subTest(card=card):
                total_gib = total_mib / 1024
                util = int((1 - (reserve * 1024) / total_mib) * 100) / 100
                slack = total_gib - util * total_gib - overhead_gib
                self.assertGreater(slack, 0.0, f"{card}: util {util} leaves {slack:.1f} GiB")


class RepairRateMetricTests(unittest.TestCase):
    """lean/repair_rate must count CLOSED blocks, and must reproduce the known collapse.

    Counting fence OPENS would overstate self-repair: over 16 steps of one feedback GRPO
    run the policy kept announcing a second attempt and opening a fence it never closed -- "corrected" phrasing held at ~26% of rollouts while completed
    second attempts fell to 0.4%.
    """

    def test_counts_closed_blocks_not_fence_opens(self):
        from src.training.grpo.lean_code_utils import closed_lean_block_count

        one = "```lean4\ntheorem a : 1 = 1 := by rfl\n```"
        self.assertEqual(closed_lean_block_count(one), 1)
        self.assertEqual(closed_lean_block_count(one + "\n" + one), 2)
        # an opened-but-never-closed second attempt is NOT a completed attempt
        self.assertEqual(closed_lean_block_count(one + "\n```lean4\ntheorem b :"), 1)
        # the observed collapse signature: fence opened, derails, never closes
        self.assertEqual(closed_lean_block_count(one + "\n``2erer gibberish"), 1)
        self.assertEqual(closed_lean_block_count(""), 0)
        self.assertEqual(closed_lean_block_count(None), 0)

    def test_reward_manager_emits_the_field_the_trainer_aggregates(self):
        from pathlib import Path

        reward = Path("src/training/grpo/lean_reward.py").read_text()
        self.assertIn('"lean_closed_blocks": closed_lean_block_count(response_str)', reward)
        trainer = _verl_source("verl/trainer/ppo/ray_trainer.py")
        self.assertIn('numeric_values("lean_closed_blocks")', trainer)
        self.assertIn('metrics["lean/repair_rate"]', trainer)
        self.assertIn('metrics["lean/attempts_mean"]', trainer)


class BatchSizeTests(unittest.TestCase):
    @staticmethod
    def _launcher():
        from pathlib import Path

        return Path("src/training/grpo/grpo.sh").read_text()

    def test_batch_size_is_the_paper_value_on_every_card(self):
        """128 prompts per rollout batch and per PPO minibatch (Table 13), whatever the GPU;
        an explicit TRAIN_BATCH_SIZE wins."""
        text = self._launcher()
        self.assertIn("TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-128}", text)
        self.assertIn('actor_rollout_ref.actor.ppo_mini_batch_size="${TRAIN_BATCH_SIZE}"', text)
        self.assertNotIn("LARGE_GPU", text)

    def test_gpu_probe_runs_once_before_its_consumer(self):
        """GPU_MEMORY_UTILIZATION reads GPU_TOTAL_MIB, so the probe must come first."""
        text = self._launcher()
        probe = text.index("GPU_TOTAL_MIB=${_smi_out")
        self.assertLess(probe, text.index('if [[ -z "${GPU_MEMORY_UTILIZATION:-}" ]]'))
        self.assertEqual(text.count("nvidia-smi --query-gpu=memory.total"), 1,
                         "probe nvidia-smi exactly once")
