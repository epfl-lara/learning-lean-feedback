"""Read-only checkpoint selection for the construction-reward resume launcher.

This intentionally does not import torch or load checkpoint tensors. PyTorch ZIP
directories establish that writes finished structurally; they do not checksum every
gigabyte of tensor payload. The trainer remains responsible for loading the state.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zipfile
from pathlib import Path


IDENTITY_FILE = "feedback_resume_identity.json"
IDENTITY_PENDING = ".feedback_resume_identity.pending"
LOCK_FILE = ".feedback_resume.lock"
REVISION = "construction-0.20-eos-gated-feedback-mask-20260905"


def required_checkpoint_files(path: Path, world_size: int = 8) -> list[Path]:
    return [path / "data.pt"] + [
        path / "actor" / f"{part}_world_size_{world_size}_rank_{rank}.pt"
        for rank in range(world_size)
        for part in ("model", "optim", "extra_state")
    ]


def incomplete_reason(path: Path, world_size: int = 8) -> str | None:
    """Return why a checkpoint cannot restore full state, without tensor loading."""
    if path.is_symlink() or (path / "actor").is_symlink():
        return "checkpoint/actor directory is a symlink; refusing an external candidate"
    for part in required_checkpoint_files(path, world_size):
        try:
            if part.is_symlink() or not part.is_file() or part.stat().st_size == 0:
                return f"missing, empty or symlinked file: {part}"
            with zipfile.ZipFile(part) as archive:
                entries = archive.infolist()
                # torch.save writes data.pkl and version only in a finished archive.
                names = {entry.filename.rsplit("/", 1)[-1] for entry in entries}
                if not {"data.pkl", "version"}.issubset(names):
                    return f"not a complete PyTorch archive: {part}"
                size = part.stat().st_size
                if any(entry.header_offset + entry.compress_size > size for entry in entries):
                    return f"truncated archive member: {part}"
        except (OSError, zipfile.BadZipFile, ValueError) as exc:
            return f"unreadable/incomplete archive {part}: {exc}"
    return None


def select_checkpoint(root: Path, source: Path | None, world_size: int = 8) -> tuple[Path | None, list[str]]:
    """Choose the newest complete local save, or the initial checkpoint/model.

    ``source=None`` supports a fresh model run without a checkpoint-60 fallback.

    In this synchronous FSDP trainer, data.pt is saved after every actor rank has
    finished. The latest-iteration marker is written after data.pt, non-atomically.
    Consequently the marker is evidence of history, not a completeness guarantee;
    a fully written checkpoint newer than a stale marker can be recovered safely.
    """
    notices = []
    candidates: dict[int, Path] = {}
    if root.exists() and not root.is_dir():
        raise ValueError(f"Checkpoint root is not a directory: {root}")
    for path in root.iterdir() if root.exists() else []:
        match = re.fullmatch(r"global_step_(\d+)", path.name)
        if not match:
            continue
        step = int(match.group(1))
        if step in candidates:
            raise ValueError(f"Ambiguous checkpoint step {step}: {candidates[step]} and {path}")
        candidates[step] = path

    marker = root / "latest_checkpointed_iteration.txt"
    marker_step = None
    if marker.exists():
        try:
            value = marker.read_text().strip()
            marker_step = int(value) if re.fullmatch(r"\d+", value) else None
        except OSError as exc:
            raise ValueError(f"Cannot read checkpoint history marker {marker}: {exc}") from exc
        if marker_step is None:
            notices.append(f"Checkpoint marker is incomplete; checking actual archives: {marker}")

    for step, path in sorted(candidates.items(), reverse=True):
        reason = incomplete_reason(path, world_size)
        if reason:
            notices.append(f"Skipping incomplete step {step}: {reason}")
            continue
        if marker_step is not None and step < marker_step:
            notices.append(f"Recorded step {marker_step} is unavailable; restoring complete step {step}.")
        if marker_step is None or step > marker_step:
            notices.append(f"Recovering complete step {step} from archives despite missing/stale marker.")
        return path, notices

    if marker.exists():
        detail = "\n".join(notices)
        restart = "the initial model" if source is None else "step 60"
        raise ValueError(
            f"Checkpoint history exists at {marker}, but no complete {world_size}-rank checkpoint remains. "
            f"Refusing to silently restart from {restart}. Restore the missing files or select a new experiment name."
            + (f"\n{detail}" if detail else "")
        )
    if source is None:
        notices.append(
            "No completed save was recorded; starting from the initial model."
            if candidates else "New experiment; starting from the initial model."
        )
        return None, notices
    reason = incomplete_reason(source, world_size)
    if reason:
        raise ValueError(f"Preserved initial checkpoint cannot restore full state: {reason}")
    if candidates:
        notices.append("No completed save was recorded; restarting from the preserved step-60 source.")
    else:
        notices.append("No checkpoint history for this experiment; starting from the preserved step-60 source.")
    return source, notices


def expected_identity(experiment: str, root: Path, run_root: Path, source: Path) -> dict:
    return {
        "revision": REVISION,
        "experiment": experiment,
        "checkpoint_root": str(root.resolve()),
        "run_root": str(run_root.resolve()),
        "initial_checkpoint": str(source.resolve()),
        "world_size": 8,
        "endpoint": 418,
    }


def check_identity(path: Path, identity: dict) -> None:
    """Do not silently adopt a previous experiment's outputs/checkpoints."""
    if not path.exists():
        return
    if not path.is_dir() or path.is_symlink():
        raise ValueError(f"Run/checkpoint path must be a real directory: {path}")
    marker = path / IDENTITY_FILE
    if marker.exists():
        try:
            actual = json.loads(marker.read_text())
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot validate experiment identity at {marker}: {exc}") from exc
        if actual != identity:
            raise ValueError(f"Existing directory belongs to a different experiment revision: {path}")
        return
    unexpected = [p.name for p in path.iterdir() if p.name not in {LOCK_FILE, IDENTITY_PENDING}]
    if unexpected:
        raise ValueError(
            f"Existing output directory has no matching construction-run identity: {path}. "
            "Choose a fresh RESTART_EXPERIMENT_NAME; unrelated runs are never auto-adopted."
        )


def initialize_identity(path: Path, identity: dict) -> None:
    """Called only on a real launch, while its checkpoint-directory lock is held."""
    check_identity(path, identity)
    path.mkdir(parents=True, exist_ok=True)
    marker = path / IDENTITY_FILE
    if marker.exists():
        return
    pending = path / IDENTITY_PENDING
    with pending.open("w") as stream:
        json.dump(identity, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(marker)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--initialize", action="store_true", help="Claim fresh directories after preflight, under launcher lock")
    args = parser.parse_args(argv)
    try:
        identity = expected_identity(args.experiment, args.checkpoint_root, args.run_root, args.source)
        for path in (args.checkpoint_root, args.run_root):
            check_identity(path, identity)
        selected, notices = select_checkpoint(args.checkpoint_root, args.source)
        for notice in notices:
            print(notice, file=sys.stderr)
        if args.initialize:
            for path in (args.checkpoint_root, args.run_root):
                initialize_identity(path, identity)
        print(selected)
        return 0
    except ValueError as exc:
        print(f"Resume preflight failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
