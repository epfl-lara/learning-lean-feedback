"""The reward module must load both ways it is actually loaded.

Two callers, two very different import mechanics:

* the tests and the benchmark do ``from training.grpo.lean_reward import ...``,
  which works because ``src/`` is on ``sys.path`` and ``training.grpo`` is a
  namespace package (there are no ``__init__.py`` files);
* verl loads it from an absolute path via ``spec_from_file_location`` (see grpo.sh,
  ``reward.reward_manager.source=importlib``). That gives the module a synthetic
  name and NO package, so relative imports raise
  ``ImportError: attempted relative import with no known parent package``, and
  ``src/`` may not be on ``sys.path`` at the time it executes.

The second route is the one that matters for training and the one no other test
covers, so a sibling import written the wrong way would break the run and nothing
else. lean_reward.py therefore puts ``src/`` on ``sys.path`` itself and uses only
absolute imports.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("verl")
pytest.importorskip("lean_interact")

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
REWARD = SRC / "training" / "grpo" / "lean_reward.py"

SIBLINGS = [
    "lean_errors",
    "lean_code_utils",
    "lean_env_cache",
    "lean_feedback_budget",
]


def _purge():
    for name in [k for k in list(sys.modules) if k.startswith(("training", "utils"))]:
        del sys.modules[name]


def _load_by_path(tag, with_src_on_path, reward_path=REWARD):
    """Reproduce verl's loader exactly."""
    saved = list(sys.path)
    _purge()
    try:
        if with_src_on_path:
            sys.path.insert(0, str(SRC))
        spec = importlib.util.spec_from_file_location(f"custom_module_{tag}", reward_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path[:] = saved
        _purge()


@pytest.mark.parametrize("with_src_on_path", [True, False])
@pytest.mark.parametrize("filename,manager", [
    ("lean_reward.py", "LeanRewardManager"),
    ("lean_reward_hybrid.py", "HybridCascadeRewardManager"),
])
def test_verl_path_load_works_with_and_without_src_on_syspath(with_src_on_path, filename, manager):
    module = _load_by_path(f"{filename}_{with_src_on_path}", with_src_on_path, REWARD.with_name(filename))
    assert hasattr(module, manager)
    if filename == "lean_reward.py":
        assert hasattr(module, "is_policy_attributable_timeout")
    else:
        assert module.EvalOutcome(available=True, verdict=True, stage="feedback").verdict


def test_namespace_package_import_still_works():
    saved = list(sys.path)
    _purge()
    try:
        sys.path.insert(0, str(SRC))
        from training.grpo.lean_reward import LeanRewardManager

        assert LeanRewardManager is not None
    finally:
        sys.path[:] = saved
        _purge()


@pytest.mark.parametrize("sibling", SIBLINGS)
def test_siblings_avoid_relative_imports(sibling):
    """A relative import here would work under pytest and fail only in training."""
    source = (SRC / "training" / "grpo" / f"{sibling}.py").read_text()
    assert "\nfrom ." not in source, (
        f"{sibling}.py uses a relative import; verl's spec_from_file_location loader "
        "gives the module no package, so this fails only at training time"
    )


@pytest.mark.parametrize("sibling", SIBLINGS)
def test_each_sibling_loads_standalone(sibling):
    saved = list(sys.path)
    _purge()
    try:
        sys.path.insert(0, str(SRC))
        spec = importlib.util.spec_from_file_location(
            f"solo_{sibling}", SRC / "training" / "grpo" / f"{sibling}.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert module is not None
    finally:
        sys.path[:] = saved
        _purge()


def test_reward_module_still_exposes_its_historical_surface():
    """Names that moved to siblings stay importable from lean_reward."""
    module = _load_by_path("surface", True)
    for name in (
        "LeanRewardManager",
        "LeanInfrastructureError",
        "LeanRunMetrics",
        "ReplayMaterializationError",
        "is_policy_attributable_timeout",
        "_clamp_feedback_blocks",
        "_feedback_spans",
        "_extract_last_lean_code",
        "_build_annotated_lean",
        "_context_key_is_prefix",
    ):
        assert hasattr(module, name), f"lean_reward.{name} disappeared in the split"
