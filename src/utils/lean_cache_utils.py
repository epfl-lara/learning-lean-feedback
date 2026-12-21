"""Small helpers for safe Lean import-prefix and replay-cache reuse."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
import re
import signal
import threading
import time
from typing import Any, Iterable


IMPORT_COMMAND_RE = re.compile(r"^import(?:\s+(.+?))?\s*$")
DECLARATION_START_RE = re.compile(
    r"(?m)^\s*(?:@\[[^\n]*\]\s*)*"
    r"(?:(?:private|protected|noncomputable|unsafe|local)\s+)*"
    r"(?:theorem|lemma|example)\b"
)
DECLARATION_NAME_RE = re.compile(
    r"(?m)^\s*(?:@\[[^\n]*\]\s*)*"
    r"(?:(?:private|protected|noncomputable|unsafe|local)\s+)*"
    r"(?:theorem|lemma)\s+([^\s:\(\{\[\|]+)"
)
MAX_HEARTBEATS_RE = re.compile(r"(?m)(\bset_option\s+maxHeartbeats\s+)(\d[\d_]*)\b")
SORRY_RE = re.compile(r"(?<![A-Za-z0-9_'])sorry(?![A-Za-z0-9_'])", re.IGNORECASE)
ADMIT_RE = re.compile(r"(?<![A-Za-z0-9_'])admit(?![A-Za-z0-9_'])", re.IGNORECASE)
ESCAPE_HATCH_RE = re.compile(
    r"(?m)^\s*(?:@\[[^\n]*\]\s*)*"
    r"(?:(?:private|protected|noncomputable|local)\s+)*"
    r"(?P<declaration>axiom|constant|opaque)\b"
    r"|(?<![A-Za-z0-9_'])(?P<unsafe>unsafe)(?![A-Za-z0-9_'])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LeadingImportBlock:
    """A normalized leading import block and its line-preserving remainder."""

    commands: tuple[str, ...]
    canonical: str
    body: str
    import_line_indices: tuple[int, ...]


def _blank_source_line(line: str) -> str:
    if line.endswith("\r\n"):
        return "\r\n"
    if line.endswith("\n"):
        return "\n"
    return ""


def split_leading_import_block(source: str) -> LeadingImportBlock | None:
    """Split top-of-file imports from ``source`` without shifting body lines.

    Empty lines before or between import commands are accepted. Import command
    whitespace is normalized for cache keys, while the returned body replaces
    only import-command text with blank lines.
    """
    if not isinstance(source, str) or not source.strip():
        return None

    lines = source.splitlines(keepends=True)
    body_lines = list(lines)
    commands: list[str] = []
    import_indices: list[int] = []
    started = False

    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue

        match = IMPORT_COMMAND_RE.fullmatch(stripped)
        if match is None:
            break

        payload = (match.group(1) or "").split("--", 1)[0].strip()
        if not payload:
            break

        started = True
        command = f"import {' '.join(payload.split())}"
        commands.append(command)
        import_indices.append(index)
        body_lines[index] = _blank_source_line(line)

    if not started:
        return None

    normalized = tuple(commands)
    return LeadingImportBlock(
        commands=normalized,
        canonical="\n".join(normalized),
        body="".join(body_lines),
        import_line_indices=tuple(import_indices),
    )


def canonical_import_header(modules: str | Iterable[str]) -> str:
    """Build a canonical one-import-per-line header from module names."""
    if isinstance(modules, str):
        values = modules.split(",")
    else:
        values = list(modules)
    names = [str(value).strip() for value in values if str(value).strip()]
    if not names:
        raise ValueError("At least one Lean import module is required.")
    return "\n".join(f"import {name}" for name in names)


def _mask_lean_lexical_regions(source: str, *, strings: bool) -> str:
    """Blank comments and optionally strings without changing source offsets."""
    text = source or ""
    out: list[str] = []
    index = 0
    in_string = False

    while index < len(text):
        char = text[index]
        if in_string:
            out.append(" " if strings and char != "\n" else char)
            if char == "\\" and index + 1 < len(text):
                escaped = text[index + 1]
                out.append(" " if strings and escaped != "\n" else escaped)
                index += 2
                continue
            if char == '"':
                in_string = False
            index += 1
            continue

        if char == '"':
            in_string = True
            out.append(" " if strings else char)
            index += 1
            continue

        if text.startswith("--", index):
            out.extend((" ", " "))
            index += 2
            while index < len(text) and text[index] != "\n":
                out.append(" ")
                index += 1
            if index < len(text):
                out.append("\n")
                index += 1
            continue

        if text.startswith("/-", index):
            out.extend((" ", " "))
            depth = 1
            index += 2
            while index < len(text) and depth > 0:
                if text.startswith("/-", index):
                    out.extend((" ", " "))
                    depth += 1
                    index += 2
                elif text.startswith("-/", index):
                    out.extend((" ", " "))
                    depth -= 1
                    index += 2
                else:
                    out.append("\n" if text[index] == "\n" else " ")
                    index += 1
            continue

        out.append(char)
        index += 1

    return "".join(out)


def mask_lean_comments(source: str) -> str:
    """Blank nested Lean comments while preserving strings and positions."""
    return _mask_lean_lexical_regions(source, strings=False)


def mask_lean_comments_and_strings(source: str) -> str:
    """Blank comments and string literals while preserving source positions."""
    return _mask_lean_lexical_regions(source, strings=True)


def strip_lean_comments(source: str) -> str:
    """Remove Lean comments but retain source line numbering."""
    return "\n".join(
        line.rstrip() for line in mask_lean_comments(source).splitlines()
    ).strip()


def canonical_leading_imports(source: str) -> str | None:
    """Return normalized leading imports, ignoring preceding Lean comments."""
    split = split_leading_import_block(mask_lean_comments(source or "").strip())
    return split.canonical if split is not None else None


def contains_lean_import_command(source: str) -> bool:
    """Whether source contains an import command outside Lean comments."""
    return any(
        stripped == "import" or stripped.startswith("import ")
        for stripped in (
            line.lstrip() for line in mask_lean_comments(source or "").splitlines()
        )
    )


def has_nonleading_lean_import(source: str) -> bool:
    """Whether an import appears outside the cacheable leading import block."""
    masked = mask_lean_comments(source or "")
    split = split_leading_import_block(masked)
    if split is None:
        return contains_lean_import_command(masked)
    return contains_lean_import_command(split.body)


def forbidden_proof_construct(source: str) -> str | None:
    """Identify verifier escape hatches outside comments and string literals."""
    masked = mask_lean_comments_and_strings(source or "")
    if SORRY_RE.search(masked):
        return "contains_sorry"
    if ADMIT_RE.search(masked):
        return "contains_admit"
    match = ESCAPE_HATCH_RE.search(masked)
    if match is not None:
        construct = match.group("declaration") or match.group("unsafe")
        return f"contains_{construct.lower()}"
    return None


def has_lean_declaration(source: str) -> bool:
    """Whether source contains a theorem/lemma/example declaration."""
    return (
        DECLARATION_START_RE.search(mask_lean_comments_and_strings(source or ""))
        is not None
    )


def lean_declaration_names(source: str) -> tuple[str, ...]:
    """Return theorem and lemma names declared outside comments/strings."""
    masked = mask_lean_comments_and_strings(source or "")
    return tuple(match.group(1) for match in DECLARATION_NAME_RE.finditer(masked))


def split_lean_context_and_declaration(source: str) -> tuple[str, str, bool]:
    """Split before the first theorem-like declaration outside comments/strings."""
    text = (source or "").strip()
    if not text:
        return "", "", False
    match = DECLARATION_START_RE.search(mask_lean_comments_and_strings(text))
    if match is None:
        return "", text, False
    return text[: match.start()].strip(), text[match.start() :].strip(), True


def replace_max_heartbeats(source: str, max_heartbeats: int) -> str:
    """Clamp explicit unlimited or excessive ``maxHeartbeats`` settings.

    Use :func:`ensure_max_heartbeats` when sources without an explicit setting
    must also be bounded.
    """
    if max_heartbeats <= 0:
        raise ValueError("max_heartbeats must be positive")

    text = source or ""
    masked = mask_lean_comments_and_strings(text)
    replacements: list[tuple[int, int]] = []
    for match in MAX_HEARTBEATS_RE.finditer(masked):
        value = int(match.group(2).replace("_", ""))
        if value == 0 or value > max_heartbeats:
            replacements.append(match.span(2))

    for start, end in reversed(replacements):
        text = f"{text[:start]}{max_heartbeats}{text[end:]}"
    return text


def ensure_max_heartbeats(source: str, max_heartbeats: int) -> str:
    """Clamp existing heartbeat settings or add a source-level setting.

    Source-level insertion is intentional. The Lean REPL's import cache is
    keyed only by imports, so request-level ``setOptions`` can be shadowed by
    a cached header state created with different options. A command in the
    source is reapplied after the cached import header and is therefore stable
    across warm and cold workers.
    """
    text = replace_max_heartbeats(source, max_heartbeats)
    masked = mask_lean_comments_and_strings(text)
    if MAX_HEARTBEATS_RE.search(masked) is not None:
        return text

    split = split_leading_import_block(mask_lean_comments(text))
    option = f"set_option maxHeartbeats {max_heartbeats}\n"
    if split is None:
        return f"{option}{text}"

    lines = text.splitlines(keepends=True)
    insert_at = split.import_line_indices[-1] + 1
    if insert_at > 0 and not lines[insert_at - 1].endswith(("\n", "\r")):
        lines[insert_at - 1] = f"{lines[insert_at - 1]}\n"
    lines.insert(insert_at, option)
    return "".join(lines)


def restore_original_max_heartbeats(
    verified_source: str,
    original_source: str,
    max_heartbeats: int,
) -> str:
    """Undo verifier-only heartbeat edits in source rendered for users/data."""
    text = verified_source
    original_masked = mask_lean_comments_and_strings(original_source)
    original_matches = list(MAX_HEARTBEATS_RE.finditer(original_masked))
    rendered_masked = mask_lean_comments_and_strings(text)
    rendered_matches = list(MAX_HEARTBEATS_RE.finditer(rendered_masked))

    if not original_matches:
        if not rendered_matches:
            return text
        match = rendered_matches[0]
        line_start = text.rfind("\n", 0, match.start()) + 1
        newline = text.find("\n", match.end())
        line_end = len(text) if newline < 0 else newline + 1
        if text[line_start:line_end].strip() == (
            f"set_option maxHeartbeats {max_heartbeats}"
        ):
            return f"{text[:line_start]}{text[line_end:]}"
        return text

    replacements: list[tuple[int, int, str]] = []
    for original_match, rendered_match in zip(original_matches, rendered_matches):
        replacements.append(
            (
                rendered_match.start(2),
                rendered_match.end(2),
                original_match.group(2),
            )
        )
    for start, end, value in reversed(replacements):
        text = f"{text[:start]}{value}{text[end:]}"
    return text


def lean_failure_kind(error: Any) -> str:
    """Classify infrastructure/protocol failures for timeout accounting."""
    text = f"{type(error).__name__}: {error}".lower()
    if isinstance(error, TimeoutError) or re.search(
        r"\b(?:timeout(?:error)?|timed out|deadline exceeded)\b", text
    ):
        return "timeout"
    if re.search(
        r"\b(?:out of memory|memory limit|cannot allocate memory|oom)\b",
        text,
    ):
        return "memory_limit"
    if type(error).__name__ == "LeanError":
        return "lean_protocol_error"
    return "infrastructure_error"


def cpu_affinity_count() -> int:
    """Return CPUs available to this job, respecting scheduler affinity."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def evict_one_shot_environment(
    pool: Any,
    response: Any,
    *,
    retained_envs: Iterable[int | None] = (),
) -> bool:
    """Evict an unused negative environment id from a LeanServerPool cache."""
    env = getattr(response, "env", None)
    if not isinstance(env, int) or isinstance(env, bool) or env >= 0:
        return False
    if env in set(retained_envs):
        return False
    try:
        pool.session_cache.remove(env)
    except KeyError:
        return False
    return True


# ---------------------------------------------------------------------------
# Keeping lean_interact fast and its workers usable inside the reward manager.
#
# Two things go wrong together in a container whose first process does not collect dead
# processes (for example one that runs `sleep` as PID 1):
#
# 1. lean_interact starts Lean as `lake`, which starts `repl`. When it stops a REPL
#    (every Lean timeout does), `lake` goes first, `repl` is handed to PID 1, and its
#    dead entry stays in the process table for as long as the container lives: about 100
#    more per training step.
# 2. Before EVERY Lean command lean_interact checks the REPL's memory
#    (LeanServer._run_dict_backoff, switched on by LEAN_MAX_PROCESS_MEMORY), and it
#    finds the REPL's children by reading the entry of every process on the machine
#    (psutil's children(recursive=True)). The reward manager's Lean workers are
#    threads of one Python process, so these scans queue up behind each other: with
#    3,700 entries, 16 threads complete 4 scans per second between them. That caps
#    the reward manager at 4 Lean commands per second, whatever the number of
#    workers.
#
# The third and fourth are on any machine, and they feed each other:
#
# 3. lean_interact reads a REPL's reply on a helper thread that builds it with
#    `output += line`, which copies everything read so far for every line: 36 s for a
#    real reply of 3.9 million characters. A proof that splits into thousands of cases
#    makes Lean print many MB of tactic records (all_tactics, which the feedback
#    annotation asks for), and such a reply is still being read when the time limit
#    ends. The thread also looks the REPL up again for every line, so one that outlives
#    the REPL's restart would read the new REPL's replies.
# 4. At the time limit lean_interact stops the REPL with LeanServer.kill, which reads
#    the entry of every process on the machine again and then runs a full garbage
#    collection, all under the interpreter lock, while the reader of 3 is still copying
#    its string: next to one such reader a single stop took two to three minutes. So
#    the limit is not enforced, the REPL goes on printing, and the worker is gone for
#    as long as that takes. Workers that reach the limit together wait for each other
#    in the same way (64 at once: 28 to 50 s past the limit each).
#
# keep_lean_processes_cheap() removes all four, for the process it is called in:
#   * a REPL's reply is read by send_and_read_reply: the thread keeps the pipe it was
#     started on, collects the lines in a list, and gives up on a reply longer than
#     LEAN_REPLY_LIMIT, which stops the REPL like a timeout does, within a second;
#   * a REPL is stopped by stop_repl, with one signal to its process group instead of
#     a scan of the process table and a garbage collection;
#   * the memory check reads only the REPL's own descendants, from the kernel's lists
#     of children (/proc/<pid>/task/<tid>/children): about 0.1 ms, whatever else is in
#     the process table, and the same number as before;
#   * the process asks to be handed its orphaned descendants (PR_SET_CHILD_SUBREAPER)
#     and a background thread collects the dead `repl` ones, so the table stops growing.
# The last two are left out on a kernel without those child lists.
# ---------------------------------------------------------------------------

# In characters. The longest reply among 1,188 saved rollouts (all_tactics on) was 1.3
# million, and the longest of a proof at the time limit 8.5 million. A correct proof of
# 16,900 cases gives 18 million: such a proof is scored as a timeout (LeanReplyTooLong is
# a TimeoutError), which is also what it was before, minutes later.
LEAN_REPLY_LIMIT = 16 * 1024 * 1024

_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")
_PR_SET_CHILD_SUBREAPER = 36  # <linux/prctl.h>
_lean_processes_lock = threading.Lock()
_lean_processes_cheap = False


def _child_pids(pid) -> list[int]:
    """The children of a process, from the kernel's list for each of its threads."""
    children = []
    for task in os.listdir(f"/proc/{pid}/task"):
        try:
            with open(f"/proc/{pid}/task/{task}/children") as file:
                children.extend(int(child) for child in file.read().split())
        except (OSError, ValueError):
            pass  # the thread ended meanwhile
    return children


def process_tree_memory(proc) -> int:
    """Resident memory, in bytes, of a process and all its descendants.

    Stands in for lean_interact.utils.get_total_memory_usage: proc is a psutil.Process
    (only its pid is read), and a process that is gone counts as 0.
    """
    total, pending = 0, [proc.pid]
    while pending:
        pid = pending.pop()
        try:
            with open(f"/proc/{pid}/statm") as file:
                total += int(file.read().split()[1]) * _PAGE_SIZE
            pending.extend(_child_pids(pid))
        except (OSError, ValueError, IndexError):
            pass  # gone
    return total


def _collect_dead_repls(period: float) -> None:
    """Collect the dead `repl` processes this process has been handed, every `period` s.

    Only those: `lake`, which lean_interact starts itself and waits for, is left to it.
    """
    me = os.getpid()
    while True:
        time.sleep(period)
        try:
            children = _child_pids(me)
        except OSError:
            continue
        for child in children:
            try:
                with open(f"/proc/{child}/stat") as file:
                    stat = file.read()
                name = stat[stat.index("(") + 1 : stat.rindex(")")]
                state = stat[stat.rindex(")") + 2]
            except (OSError, ValueError, IndexError):
                continue
            if state == "Z" and name == "repl":
                try:
                    os.waitpid(child, os.WNOHANG)
                except OSError:
                    pass  # collected by someone else


class LeanReplyTooLong(TimeoutError):
    """A REPL's reply went past LEAN_REPLY_LIMIT, and the REPL was stopped.

    A TimeoutError, because that is what it replaces: before, such a reply ran into the
    command's time limit while it was being read.
    """


def send_and_read_reply(server, json_query: str, verbose: bool, timeout: float | None) -> str:
    """Send one request to a REPL and return its reply.

    Stands in for lean_interact's LeanServer._execute_cmd_in_repl, with the same
    contract: TimeoutError when the reply is not complete after `timeout` seconds (the
    REPL is stopped), BrokenPipeError when the REPL sends nothing. `verbose` is unused.

    A REPL that has been sent a request and whose reply was not read to its end is
    never left in service: its next reply would be the answer to this request.
    """
    with server._lock:
        proc = server._proc
        assert proc is not None and proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json_query + "\n\n")
        proc.stdin.flush()
        stdout, lines = proc.stdout, []
        ended = []  # how the reader stopped: "complete", "closed", "too long" or an exception

        def reader():
            size = 0
            try:
                while True:
                    # Never more than one character past the limit, also when the
                    # reply is a single line.
                    line = stdout.readline(LEAN_REPLY_LIMIT - size + 1)
                    if not line:
                        ended.append("closed")  # the REPL closed its output
                        return
                    lines.append(line)
                    if line == "\n" and len(lines) > 1:
                        ended.append("complete")  # a blank line ends the reply
                        return
                    size += len(line)
                    if size > LEAN_REPLY_LIMIT:
                        ended.append("too long")
                        return
            except Exception as exc:
                # The pipe was closed under the thread (the REPL was stopped), or the
                # reply is not text.
                ended.append(exc)

        try:
            thread = threading.Thread(target=reader, daemon=True, name="lean-reply-reader")
            thread.start()
            thread.join(timeout)
        except BaseException:
            server.kill()
            raise
        if thread.is_alive():
            server.kill()
            raise TimeoutError(f"The Lean server did not respond in time ({timeout=}) and is now killed.")
        how = ended[0] if ended else RuntimeError("the reader stopped without a result")
        if how == "too long":
            server.kill()
            raise LeanReplyTooLong(
                f"The Lean server's reply is longer than {LEAN_REPLY_LIMIT} characters; it is now killed."
            )
        if isinstance(how, Exception):
            server.kill()
            raise BrokenPipeError(f"The Lean server's reply could not be read ({how!r}); it is now killed.") from how
        output = "".join(lines)
        if output.strip():
            return output
        if how == "complete":
            server.kill()  # alive, and lean_interact would now wait for it to close its output
        raise BrokenPipeError("The Lean server returned no output.")


def stop_repl(server) -> None:
    """Stop a REPL and its `lake` parent, and close the pipes to them.

    Stands in for lean_interact's LeanServer.kill (4 above): one signal to the process
    group instead of a scan of the process table and a garbage collection.
    lean_interact starts `lake` in a session of its own, and `repl` stays in its group.
    """
    proc = server._proc
    if proc is None:
        return
    if proc.poll() is None:
        # `lake` has not been collected, so the group id is still its own.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            proc.wait(timeout=10)
        except Exception:
            pass
    for pipe in (proc.stdin, proc.stdout, proc.stderr):
        try:
            if pipe is not None:
                pipe.close()
        except Exception:
            pass  # stdin still held text for a process that is gone
    server._proc = None


def keep_lean_processes_cheap(period: float = 5.0) -> None:
    """Install the remedies in this process, once."""
    global _lean_processes_cheap
    with _lean_processes_lock:
        if _lean_processes_cheap:
            return
        _lean_processes_cheap = True
        import lean_interact.server

        lean_interact.server.LeanServer._execute_cmd_in_repl = send_and_read_reply
        lean_interact.server.LeanServer.kill = stop_repl
        try:
            _child_pids(os.getpid())
            with open(f"/proc/{os.getpid()}/task/{os.getpid()}/children"):
                pass
        except OSError:
            return  # no child lists in this kernel: the memory check stays as it is
        lean_interact.server.get_total_memory_usage = process_tree_memory
        if ctypes.CDLL("libc.so.6", use_errno=True).prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0:
            threading.Thread(
                target=_collect_dead_repls, args=(period,), daemon=True, name="lean-repl-collector"
            ).start()
