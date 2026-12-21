"""A LeanInteract pool whose current batch can interrupt its own REPL processes.

LeanInteract's normal timeout path may restart/replay a worker and its memory
backoff sleeps are not cancellable. This adapter keeps the existing protocol and
shared replay cache, but checks a batch-scoped Event during I/O, restart and
backoff. Cancellation signals only subprocess groups started by this instance;
it never searches for processes by name or signals a Ray/training process.

No installed LeanInteract files are patched. The adapter uses the installed
LeanServerPool/AutoLeanServer extension points and is exercised with a tiny fake
REPL process in CPU tests, including shared-cache replay after cancellation.

It keeps the remedies of utils.lean_cache_utils.keep_lean_processes_cheap(): a
reply is read with the same LEAN_REPLY_LIMIT bound as send_and_read_reply, kill()
is one signal to the owned process group, and the memory check calls the
get_total_memory_usage that keep_lean_processes_cheap() installed.
"""

import os
import signal
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from time import monotonic, sleep

import psutil
from lean_interact import Command, LeanServerPool
from lean_interact.interface import ProofStep
import lean_interact.server as lean_server
from lean_interact.server import AutoLeanServer, DEFAULT_TIMEOUT, LeanServer
from lean_interact.sessioncache import ReplaySessionCache

from training.grpo.lean_errors import LeanCutoffError
from utils.lean_cache_utils import LEAN_REPLY_LIMIT, LeanReplyTooLong


def _check_cancelled(event: threading.Event | None) -> None:
    if event is not None and event.is_set():
        raise LeanCutoffError("evaluator finished; this Lean check was cancelled")


class CancellableAutoLeanServer(AutoLeanServer):
    """Interruptible I/O with lazy restart of an interrupted REPL."""

    def __init__(self, *args, **kwargs):
        self._lifecycle_lock = threading.RLock()
        self._cancel_event: threading.Event | None = None
        self._process_owner = os.getpid()
        super().__init__(*args, **kwargs)

    def start(self):
        # Serializing publication of _proc with cancel() closes the race in which
        # the cutoff signals an old process while a replacement is being started.
        with self._lifecycle_lock:
            _check_cancelled(self._cancel_event)
            if getattr(self, "_proc", None) is not None and not self.is_alive():
                self.kill()
            super().start()
            self._process_owner = os.getpid()

    def _signal_owned_process(self) -> bool:
        """Send SIGKILL without waiting or closing a pipe used by another thread.

        The caller holds _lifecycle_lock. LeanServer.start uses
        start_new_session=True, so this group contains only this worker's lake /
        REPL descendants. Do not signal an inherited or unexpected process group.
        """
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return False
        if self._process_owner != os.getpid():
            raise RuntimeError("Refusing to stop a Lean process owned by another Python process")
        try:
            if os.getpgid(proc.pid) != proc.pid:
                raise RuntimeError("Lean worker does not own its process group")
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return False
        return True

    def cancel(self, event: threading.Event) -> bool:
        with self._lifecycle_lock:
            if self._cancel_event is not event:
                return False
            return self._signal_owned_process()

    def bind(self, event: threading.Event | None) -> None:
        with self._lifecycle_lock:
            _check_cancelled(event)
            self._cancel_event = event

    def unbind(self) -> None:
        with self._lifecycle_lock:
            self._cancel_event = None

    def kill(self):
        # Do not call LeanServer.kill: its graceful per-process waits and GC can
        # extend the cutoff. Signal first; the owning verifier thread reaps/cleans
        # up, while cancel() itself stays non-blocking for the asyncio loop.
        with self._lifecycle_lock:
            proc = getattr(self, "_proc", None)
            if proc is None:
                return
            self._signal_owned_process()
            self._proc = None
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            # A kernel-stalled process cannot be given a Python wall-time
            # guarantee. Avoid blocking on its pipe locks as well.
            return
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()

    def _execute_cmd_in_repl(self, json_query, verbose, timeout):
        del verbose
        event = self._cancel_event
        _check_cancelled(event)
        with self._lock:
            proc = self._proc
            assert proc is not None and proc.stdin is not None and proc.stdout is not None
            done = threading.Event()
            output = []
            errors = []

            def exchange():
                # Capture proc, not self._proc: cancellation may detach it, and
                # a later request may start a new subprocess on this worker.
                size = 0
                try:
                    proc.stdin.write(json_query + "\n\n")
                    proc.stdin.flush()
                    while True:
                        # Bounded as in send_and_read_reply: never more than one
                        # character past the limit, also for a single-line reply.
                        line = proc.stdout.readline(LEAN_REPLY_LIMIT - size + 1)
                        if not line:
                            break
                        output.append(line)
                        if line == "\n" and len(output) > 1:
                            break
                        size += len(line)
                        if size > LEAN_REPLY_LIMIT:
                            errors.append(LeanReplyTooLong(
                                f"The Lean server's reply is longer than {LEAN_REPLY_LIMIT} "
                                "characters; it is now killed."
                            ))
                            break
                except Exception as exc:
                    errors.append(exc)
                finally:
                    done.set()

            io_thread = threading.Thread(target=exchange, name="lean-repl-io", daemon=True)
            io_thread.start()
            deadline = None if timeout is None else monotonic() + timeout
            try:
                while not done.is_set():
                    _check_cancelled(event)
                    remaining = None if deadline is None else deadline - monotonic()
                    if remaining is not None and remaining <= 0:
                        raise TimeoutError(f"Lean command exceeded {timeout} seconds")
                    done.wait(0.02 if remaining is None else min(0.02, remaining))
                _check_cancelled(event)
                if errors:
                    raise errors[0]
                text = "".join(output)
                if not text.strip():
                    raise BrokenPipeError("Lean REPL returned no output")
                return text
            except BaseException:
                self.kill()
                # SIGKILL to the dedicated process group closes both ends even
                # if lake spawned a child holding the pipes. Never reuse them.
                io_thread.join(timeout=1.0)
                raise

    def _run_dict_backoff(self, request, verbose, timeout, restart_counter=0):
        # Same memory/replay decisions as AutoLeanServer, with cancellable
        # backoff and checks around each operation that can restart a process.
        event = self._cancel_event
        _check_cancelled(event)
        over_memory = psutil.virtual_memory().percent >= 100 * self._max_total_memory
        if not over_memory and self.is_alive() and self.config.memory_hard_limit_mb is not None \
                and self._max_process_memory is not None:
            # Looked up at call time: keep_lean_processes_cheap() replaces it.
            over_memory = lean_server.get_total_memory_usage(psutil.Process(self._proc.pid)) >= (
                self._max_process_memory * self.config.memory_hard_limit_mb * 1024**2
            )
        if over_memory:
            self.kill()
            if restart_counter >= self._max_restart_attempts:
                raise MemoryError("Lean worker exceeded its memory budget after restarts")
            if event is None:
                sleep(2**restart_counter)
            elif event.wait(2**restart_counter):
                _check_cancelled(event)
            return self._run_dict_backoff(request, verbose, timeout, restart_counter + 1)
        _check_cancelled(event)
        if not self.is_alive():
            self.start()
            self._session_cache.reload(self, timeout_per_state=DEFAULT_TIMEOUT, verbose=verbose)
        _check_cancelled(event)
        if request.get("env", 0) < 0:
            request = deepcopy(request)
            request["env"] = self._get_repl_state_id(request["env"])
        if request.get("proofState", 0) < 0:
            request = deepcopy(request)
            request["proofState"] = self._get_repl_state_id(request["proofState"])
        _check_cancelled(event)
        return LeanServer.run_dict(self, request, verbose=verbose, timeout=timeout)


class CancellableLeanServerPool(LeanServerPool):
    """The usual shared-cache scheduler, with cancellation tied to a batch token."""

    def __init__(self, config, num_workers=None, max_total_memory=0.8,
                 max_process_memory=0.8, max_restart_attempts=5):
        # LeanServerPool has no worker factory argument. Keep its initialization
        # contract here, replacing only the server class; reuse its scheduler,
        # environment affinity, close(), and batch helpers.
        self.config = config
        self.num_workers = num_workers or max(1, (os.cpu_count() or 1) - 1)
        self.session_cache = ReplaySessionCache(lazy=True)
        self._lock = threading.Lock()
        self._workers_cond = threading.Condition(self._lock)
        self._async_cond = None
        self._workers = []
        self._free_workers = []
        self._active = {}

        def create(_):
            return CancellableAutoLeanServer(
                config, max_total_memory=max_total_memory,
                max_process_memory=max_process_memory,
                max_restart_attempts=max_restart_attempts, session_cache=self.session_cache,
            )

        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = [executor.submit(create, i) for i in range(self.num_workers)]
            try:
                self._workers = [future.result() for future in futures]
            except BaseException:
                # Reap successful creations too if another worker failed.
                for future in futures:
                    try:
                        future.result().kill()
                    except Exception:
                        pass
                raise
        self._free_workers = list(self._workers)

    def cancel(self, event: threading.Event) -> int:
        event.set()
        with self._workers_cond:
            # Hold the scheduler lock until each owned process is signalled.
            # Completed leases cannot be reused between selection and signal.
            stopped = sum(worker.cancel(event) for worker, token in self._active.items() if token is event)
            self._workers_cond.notify_all()
        return stopped

    def run(self, request, *, verbose=False, timeout=DEFAULT_TIMEOUT, cancel_event=None):
        req_id = request.env if isinstance(request, Command) else (
            request.proof_state if isinstance(request, ProofStep) else None
        )
        with self._workers_cond:
            while True:
                _check_cancelled(cancel_event)
                worker = self._try_acquire_worker(req_id)
                if worker is not None:
                    try:
                        worker.bind(cancel_event)
                    except BaseException:
                        self._free_workers.append(worker)
                        self._workers_cond.notify()
                        raise
                    self._active[worker] = cancel_event
                    break
                self._workers_cond.wait(timeout=0.02)
        try:
            return worker.run(request, verbose=verbose, timeout=timeout, add_to_session_cache=True)
        except Exception as exc:
            # A concurrent signal may surface first as EOF/BrokenPipe. Preserve
            # cancellation provenance so no negative cache or policy penalty is
            # produced for an interrupted command/replay.
            if cancel_event is not None and cancel_event.is_set():
                raise LeanCutoffError("Lean worker cancelled at evaluator completion") from exc
            raise
        finally:
            try:
                if cancel_event is not None and cancel_event.is_set():
                    # cancel() can race with JSON decoding after I/O completed.
                    # Reap that signalled process too; do not leave stale pipes
                    # attached to an otherwise reusable worker.
                    worker.kill()
            finally:
                with self._workers_cond:
                    worker.unbind()
                    self._active.pop(worker, None)
                    self._free_workers.append(worker)
                    self._workers_cond.notify_all()

    async def async_run(self, request, *, verbose=False, timeout=DEFAULT_TIMEOUT, cancel_event=None):
        import asyncio

        return await asyncio.to_thread(
            self.run, request, verbose=verbose, timeout=timeout, cancel_event=cancel_event,
        )
