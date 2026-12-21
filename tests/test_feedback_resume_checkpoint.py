"""Preemption resumes only complete full-state checkpoints from the same experiment."""

import importlib.util
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest


GRPO = Path(__file__).resolve().parents[1] / "src/training/grpo"
SPEC = importlib.util.spec_from_file_location("feedback_resume_selector", GRPO / "select_feedback_resume_checkpoint.py")
selector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(selector)


def _archive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", pickle.dumps({"synthetic_test": True}))
        archive.writestr("archive/version", "3\n")


def _checkpoint(path, world_size=8):
    for part in selector.required_checkpoint_files(path, world_size):
        _archive(part)
    return path


def _marker(root, step):
    root.mkdir(parents=True, exist_ok=True)
    (root / "latest_checkpointed_iteration.txt").write_text(str(step))


def test_new_experiment_falls_back_to_full_source_without_creating_directories(tmp_path):
    source = _checkpoint(tmp_path / "source/global_step_60")
    root = tmp_path / "new_experiment"
    selected, notices = selector.select_checkpoint(root, source)
    assert selected == source
    assert "No checkpoint history" in notices[-1]
    assert not root.exists()


def test_incomplete_newest_falls_back_numerically_not_lexically(tmp_path):
    root = tmp_path / "checkpoints"
    old = _checkpoint(root / "global_step_90")
    newest = _checkpoint(root / "global_step_100")
    _marker(root, 100)
    assert selector.select_checkpoint(root, tmp_path / "missing-source")[0] == newest
    (newest / "actor/optim_world_size_8_rank_7.pt").unlink()
    selected, notices = selector.select_checkpoint(root, tmp_path / "missing-source")
    assert selected == old
    assert any("Skipping incomplete step 100" in notice for notice in notices)


@pytest.mark.parametrize("marker", [None, "", "90"])
def test_complete_archive_after_preemption_can_be_newer_than_commit_marker(tmp_path, marker):
    root = tmp_path / "checkpoints"
    newest = _checkpoint(root / "global_step_100")
    if marker is not None:
        _marker(root, marker)
    assert selector.select_checkpoint(root, tmp_path / "missing-source")[0] == newest


@pytest.mark.parametrize("marker", [65, ""])
def test_recorded_checkpoint_history_with_no_usable_files_must_not_reset60(tmp_path, marker):
    root = tmp_path / "checkpoints"
    source = _checkpoint(tmp_path / "source/global_step_60")
    _marker(root, marker)
    with pytest.raises(ValueError, match="Refusing to silently restart"):
        selector.select_checkpoint(root, source)


def test_first_save_interrupted_before_any_completion_uses_source_with_notice(tmp_path):
    root = tmp_path / "checkpoints"
    source = _checkpoint(tmp_path / "source/global_step_60")
    (root / "global_step_70/actor").mkdir(parents=True)
    selected, notices = selector.select_checkpoint(root, source)
    assert selected == source
    assert "No completed save was recorded" in notices[-1]


@pytest.mark.parametrize("part", ["data.pt", "actor/model_world_size_8_rank_0.pt", "actor/extra_state_world_size_8_rank_7.pt"])
def test_nonempty_but_truncated_archives_are_incomplete(tmp_path, part):
    checkpoint = _checkpoint(tmp_path / "global_step_70")
    file = checkpoint / part
    file.write_bytes(file.read_bytes()[:-20])
    assert selector.incomplete_reason(checkpoint) is not None


def test_source_needs_all_eight_ranks_and_optimizer(tmp_path):
    source = _checkpoint(tmp_path / "source/global_step_60", world_size=4)
    with pytest.raises(ValueError, match="Preserved initial checkpoint cannot restore"):
        selector.select_checkpoint(tmp_path / "new", source)


def test_ambiguous_duplicate_step_paths_fail_instead_of_arbitrary_selection(tmp_path):
    root = tmp_path / "checkpoints"
    _checkpoint(root / "global_step_70")
    _checkpoint(root / "global_step_070")
    with pytest.raises(ValueError, match="Ambiguous checkpoint step 70"):
        selector.select_checkpoint(root, tmp_path / "source")


def test_checkpoint_symlink_cannot_adopt_another_experiment(tmp_path):
    target = _checkpoint(tmp_path / "unrelated/global_step_100")
    root = tmp_path / "checkpoints"
    root.mkdir()
    (root / "global_step_100").symlink_to(target, target_is_directory=True)
    _marker(root, 100)
    with pytest.raises(ValueError, match="no complete"):
        selector.select_checkpoint(root, tmp_path / "source")


def test_identity_allows_same_revision_only_and_requires_explicit_fresh_name(tmp_path):
    root, run_root, source = (tmp_path / name for name in ("checkpoint", "run", "source"))
    identity = selector.expected_identity("my-run", root, run_root, source)
    selector.check_identity(root, identity)
    assert not root.exists()
    selector.initialize_identity(root, identity)
    assert json.loads((root / selector.IDENTITY_FILE).read_text()) == identity
    selector.check_identity(root, identity)
    with pytest.raises(ValueError, match="different experiment revision"):
        selector.check_identity(root, {**identity, "revision": "old-kl-only-run"})
    run_root.mkdir()
    (run_root / "old_rollout.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="unrelated runs are never auto-adopted"):
        selector.check_identity(run_root, identity)


# The fork's checkpoint retention loads this selector through GRPO_CHECKPOINT_SELECTOR_PATH
# when trainer.resume_checkpoint_retention is on; the launchers of this repository leave it off.
