"""Keys, locks and cached Lean environments for proof verification.

Compiling `import Mathlib` costs far more than checking a proof, so environments are
built once and reused: a header environment per import block, a context environment
per problem preamble, and a problem environment carrying the theorem statement. These
live at CLASS scope on the reward manager, i.e. for the lifetime of a persistent Ray
actor, and are shared across its worker threads -- hence the striped locks here.

The cache keys are the delicate part. A key that is too loose verifies a proof against
the WRONG environment and hands out a reward the proof did not earn; a key that is too
tight throws away the reuse and the run slows to the speed of Mathlib. _context_match_key
and _context_key_is_prefix define that boundary: a candidate whose context is a prefix
of the problem's own context may reuse the problem environment, which is what lets a
model omit a problem-owned helper and still be judged on the theorem it was asked about.
"""

import hashlib
import re
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lean_interact import Command
from lean_interact.sessioncache import ReplaySessionCache

_SRC_ROOT = str(Path(__file__).resolve().parents[2])
if _SRC_ROOT not in sys.path:
    sys.path.append(_SRC_ROOT)

from training.grpo.lean_errors import (  # noqa: E402
    LeanCutoffError,
    ReplayMaterializationError,
    _response_has_errors,
)
from utils.lean_cache_utils import split_leading_import_block  # noqa: E402


def _problem_cache_key(uid: str, problem_lean: str) -> str:
    del uid
    return hashlib.sha256(problem_lean.encode("utf-8")).hexdigest()


class TimedReplaySessionCache(ReplaySessionCache):
    """Replay cache with bounded materialization and optional worker warm-up."""

    def __init__(
        self,
        *,
        replay_timeout: int | float,
        warmup_command: str | None = None,
        warmup_timeout: int | float | None = None,
    ):
        super().__init__(lazy=True)
        self.replay_timeout = replay_timeout
        self.warmup_command = warmup_command
        self.warmup_timeout = warmup_timeout
        self._warmup_lock = threading.Lock()
        self.warmup_stats = {
            "attempts": 0,
            "successes": 0,
            "failures": 0,
            "initial_attempts": 0,
            "initial_successes": 0,
            "initial_failures": 0,
            "restart_attempts": 0,
            "restart_successes": 0,
            "restart_failures": 0,
        }

    def warm_server(self, lean_server: Any, *, restarted: bool) -> bool:
        """Warm one worker without storing its resulting environment."""
        if not self.warmup_command:
            return True
        prefix = "restart" if restarted else "initial"
        with self._warmup_lock:
            self.warmup_stats["attempts"] += 1
            self.warmup_stats[f"{prefix}_attempts"] += 1
        try:
            response = lean_server.run(
                Command(cmd=self.warmup_command),
                timeout=self.warmup_timeout,
                add_to_session_cache=False,
            )
            succeeded = not _response_has_errors(response)
        except LeanCutoffError:
            raise
        except Exception:
            succeeded = False
        outcome = "successes" if succeeded else "failures"
        with self._warmup_lock:
            self.warmup_stats[outcome] += 1
            self.warmup_stats[f"{prefix}_{outcome}"] += 1
        return succeeded

    def reload(
        self,
        lean_server: Any,
        timeout_per_state: int | float | None,
        verbose: bool = False,
    ) -> None:
        """Reset replay IDs and re-prime a restarted worker's import cache."""
        super().reload(lean_server, timeout_per_state, verbose)
        if not self.warmup_command:
            return
        if self.warm_server(lean_server, restarted=True):
            return
        # A timed-out warm-up kills AutoLeanServer. Restart once without warming
        # so the caller's complete source remains a safe cache-miss fallback.
        if not lean_server.is_alive():
            lean_server.start()

    def get_repl_id(self, session_state_id: int, lean_server: Any) -> int | None:
        state = self.__getitem__(session_state_id)
        repl_id = self._get_state_repl_id(state, lean_server)
        if repl_id is None:
            try:
                self._materialize_state(
                    lean_server,
                    state,
                    timeout=self.replay_timeout,
                )
            except LeanCutoffError:
                raise
            except Exception as exc:
                raise ReplayMaterializationError(
                    f"Could not replay Lean session {session_state_id} within "
                    f"{self.replay_timeout}s."
                ) from exc
            repl_id = self._get_state_repl_id(state, lean_server)
        return repl_id


def _context_match_key(code: str) -> str:
    """Ignore normalized imports and comment/blank-line-only layout changes."""
    split = split_leading_import_block(code)
    header = split.canonical if split is not None else ""
    body = split.body if split is not None else code
    significant_lines = [line.rstrip() for line in body.splitlines() if line.strip()]
    return f"{header}\n\0\n" + "\n".join(significant_lines)


_SCOPE_OPEN_RE = re.compile(r"(?m)^\s*(?:namespace|section)\b")
_SCOPE_END_RE = re.compile(r"(?m)^\s*end\b")


def _leaves_scope_open(body: str) -> bool:
    """Whether this context opens more namespaces/sections than it closes."""
    return len(_SCOPE_OPEN_RE.findall(body or "")) > len(_SCOPE_END_RE.findall(body or ""))


def _context_key_is_prefix(prefix: str, full: str) -> bool:
    """Whether two contexts share a header and one's command lines prefix the other."""
    prefix_header, separator, prefix_body = prefix.partition("\n\0\n")
    full_header, full_separator, full_body = full.partition("\n\0\n")
    if not separator or not full_separator or prefix_header != full_header:
        return False
    if not prefix_body or full_body == prefix_body:
        # An exactly reproduced context is always safe, even one that deliberately
        # leaves a namespace open before the target -- the environments agree. This
        # equality MUST be tested before the scope guard below, or a faithful
        # reproduction of such a context is rejected; the train split contains one.
        return True
    if _leaves_scope_open(prefix_body):
        # A STRICT prefix that opens a namespace it never closes would declare its
        # theorem inside that scope (N.target) while the expected environment checks
        # it outside (target). Different declarations.
        return False
    return full_body.startswith(prefix_body + "\n")


def _striped_lock(locks: tuple[threading.Lock, ...], key: str) -> threading.Lock:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return locks[int.from_bytes(digest[:8], "big") % len(locks)]


@dataclass(frozen=True)
class ProblemContext:
    env: int | None
    theorem_decl: str | None
    theorem_name: str | None
    context_code: str = ""
    declaration_signatures: tuple[str, ...] = ()
    # (signature, value) per declaration. Signatures alone cannot detect a redefined
    # body -- `def hard : Prop := False` rewritten as `:= True` keeps its signature --
    # so preservation of the problem's own declarations is checked on both.
    declaration_fingerprints: tuple[tuple[str, str], ...] = ()
    allow_context_replacement: bool = False
    transient_failure_until_s: float = 0.0


@dataclass(frozen=True)
class ProblemLookup:
    context: ProblemContext
    cache_hit: bool
    context_cache_hit: bool
    elapsed_s: float


@dataclass(frozen=True)
class ContextLookup:
    env: int | None
    cache_hit: bool
