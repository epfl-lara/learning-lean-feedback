import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
GRPO_SCRIPT = REPO_ROOT / "src" / "training" / "grpo" / "grpo.sh"


def _bash_major() -> int:
    completed = subprocess.run(
        ["bash", "-c", "echo ${BASH_VERSINFO[0]}"], capture_output=True, text=True
    )
    return int(completed.stdout.strip() or 0)


@unittest.skipIf(_bash_major() < 4, "grpo.sh needs bash 4 or newer")
class GrpoLauncherCacheProfileTests(unittest.TestCase):
    def _resolved_profile(
        self,
        feedback_aux: str,
        lean_feedback_aux: str,
        overrides: dict[str, str] | None = None,
    ):
        with TemporaryDirectory() as directory:
            verl_root = Path(directory) / "verl_root"
            package = verl_root / "verl"
            package.mkdir(parents=True)
            (package / "__init__.py").touch()
            # Stop immediately before the launcher performs data preparation or
            # starts Ray, while preserving the exact production config prefix. The
            # prefix runs as a file at the launcher's place in a scratch tree, so it
            # resolves its own directory (BASH_SOURCE) as grpo.sh does.
            script_prefix = GRPO_SCRIPT.read_text(encoding="utf-8").split(
                "REWARD_MANAGER_PATH=", maxsplit=1
            )[0]
            script = Path(directory) / "src" / "training" / "grpo" / "grpo_prefix.sh"
            script.parent.mkdir(parents=True)
            script.write_text(
                script_prefix
                + "\nprintf '%s\\n' \"$LEAN_HEADER_CACHE_MODE\" "
                + "\"$LEAN_WARM_PRIMARY_HEADER\" \"$LEAN_FEEDBACK_AUX_BOOL\" "
                + "\"$LEAN_INCREMENTAL_OPTIMIZATION_BOOL\"\n",
                encoding="utf-8",
            )
            env = {
                **os.environ,
                "VERL_ROOT": str(verl_root),
                "FEEDBACK_AUX": feedback_aux,
                "LEAN_FEEDBACK_AUX": lean_feedback_aux,
                # The standard-prover arm has no default start checkpoint.
                "MODEL_PATH": "example/model",
            }
            for key in (
                "LEAN_HEADER_CACHE_MODE",
                "LEAN_WARM_PRIMARY_HEADER",
                "LEAN_INCREMENTAL_OPTIMIZATION",
            ):
                env.pop(key, None)
            env.update(overrides or {})
            completed = subprocess.run(
                ["bash", str(script)],
                cwd=REPO_ROOT,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
        return completed.stdout.strip().splitlines()[-4:]

    def test_classic_uses_semantics_preserving_adaptive_profile(self):
        self.assertEqual(
            self._resolved_profile("0", "0"),
            ["adaptive", "0", "false", "true"],
        )

    def test_feedback_uses_adaptive_profile(self):
        self.assertEqual(
            self._resolved_profile("1", "1"),
            ["adaptive", "0", "true", "true"],
        )

    def test_lean_feedback_aux_alone_uses_the_feedback_command_profile(self):
        self.assertEqual(
            self._resolved_profile("0", "1"),
            ["adaptive", "0", "true", "true"],
        )

    def test_explicit_off_mode_warms_only_when_incrementality_is_enabled(self):
        self.assertEqual(
            self._resolved_profile(
                "0",
                "0",
                {"LEAN_HEADER_CACHE_MODE": "off"},
            ),
            ["off", "1", "false", "true"],
        )
        self.assertEqual(
            self._resolved_profile(
                "0",
                "0",
                {
                    "LEAN_HEADER_CACHE_MODE": "off",
                    "LEAN_INCREMENTAL_OPTIMIZATION": "0",
                },
            ),
            ["off", "0", "false", "false"],
        )


if __name__ == "__main__":
    unittest.main()
