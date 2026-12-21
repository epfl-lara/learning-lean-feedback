"""Real subprocess/pipe cancellation tests, using Python instead of Lean.

No model, Ray cluster, Mathlib compilation, or existing process is involved.
LeanInteract starts the fake `env` script through sys.executable in a private
temporary directory, exercising its actual process/session and JSON protocol.
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("psutil")
pytest.importorskip("lean_interact")
from lean_interact import Command  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from training.grpo.lean_cancellable_pool import CancellableLeanServerPool  # noqa: E402
from training.grpo.lean_env_cache import TimedReplaySessionCache  # noqa: E402
from training.grpo.lean_errors import LeanCutoffError  # noqa: E402
from utils.lean_cache_utils import LeanReplyTooLong  # noqa: E402


FAKE_REPL = r'''
import json, os, sys, time
from pathlib import Path
states = set()
next_state = 0
for line in sys.stdin:
    if not line.strip():
        continue
    request = json.loads(line)
    command = request["cmd"]
    with open("requests.jsonl", "a") as log:
        log.write(json.dumps({"pid": os.getpid(), "cmd": command, "env": request.get("env")}) + "\n")
    if command == "stall" or Path("block_" + command).exists():
        time.sleep(60)
    if command == "crash":
        sys.exit(0)
    if command == "long":
        print(json.dumps({"env": 0, "messages": [], "pad": "x" * 4096}) + "\n", flush=True)
        continue
    if request.get("env") is not None and request["env"] not in states:
        print(json.dumps({"message": "stale REPL environment"}) + "\n", flush=True)
        continue
    next_state += 1
    states.add(next_state)
    print(json.dumps({"env": next_state, "messages": []}) + "\n", flush=True)
'''


class CancellablePoolTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        (self.root / "env").write_text(FAKE_REPL)
        self.config = SimpleNamespace(
            is_setup=lambda: True,
            lake_path=sys.executable,
            _cache_repl_dir=str(self.root),
            working_dir=str(self.root),
            memory_hard_limit_mb=None,
            enable_incremental_optimization=False,
            enable_parallel_elaboration=False,
        )
        self.pools = []
        self.executor = ThreadPoolExecutor(max_workers=4)

    def tearDown(self):
        for pool in self.pools:
            for event in set(pool._active.values()):
                if event is not None:
                    pool.cancel(event)
            pool.close()
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.directory.cleanup()

    def pool(self, workers=1, **kwargs):
        # Never trigger system-memory backoff due to a busy training machine;
        # the separate backoff test patches the reported usage explicitly.
        pool = CancellableLeanServerPool(self.config, num_workers=workers, max_total_memory=1.1)
        cache = TimedReplaySessionCache(replay_timeout=120, **kwargs)
        pool.session_cache = cache
        for worker in pool._workers:
            worker._session_cache = cache
        self.pools.append(pool)
        return pool

    def requests(self):
        path = self.root / "requests.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def wait_for(self, condition):
        deadline = time.monotonic() + 3
        while not condition():
            if time.monotonic() >= deadline:
                self.fail("fake REPL did not reach the expected state")
            time.sleep(0.005)

    def test_cancel_interrupts_active_process_and_queued_request_but_keeps_idle_worker(self):
        pool = self.pool(workers=2)
        idle, busy = pool._workers
        idle_response = idle.run(Command(cmd="idle_header"), add_to_session_cache=True)
        idle_proc, busy_proc = idle._proc, busy._proc
        unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        event = threading.Event()
        try:
            future = self.executor.submit(pool.run, Command(cmd="stall"), timeout=30, cancel_event=event)
            self.wait_for(lambda: any(r["cmd"] == "stall" for r in self.requests()))
            started = time.monotonic()
            self.assertEqual(pool.cancel(event), 1)
            with self.assertRaises(LeanCutoffError):
                future.result(timeout=2)
            elapsed = time.monotonic() - started
            print(f"\nowned-process cancellation tail: {elapsed:.3f}s", flush=True)
            self.assertLess(elapsed, 2)
            self.assertIsNotNone(busy_proc.poll())
            self.assertIsNone(idle_proc.poll())
            self.assertIsNone(unrelated.poll())
            self.assertEqual(pool.session_cache._get_state_repl_id(pool.session_cache[idle_response.env], idle), 1)
            with self.assertRaises(LeanCutoffError):
                pool.run(Command(cmd="after_cutoff"), cancel_event=event)
            self.assertNotIn("after_cutoff", [r["cmd"] for r in self.requests()])
        finally:
            unrelated.kill()
            unrelated.wait(timeout=2)

    def test_waiting_pool_lease_is_cancelled_without_running_queued_command(self):
        pool = self.pool()
        event = threading.Event()
        active = self.executor.submit(pool.run, Command(cmd="stall"), timeout=30, cancel_event=event)
        self.wait_for(lambda: len(self.requests()) == 1)
        queued = self.executor.submit(pool.run, Command(cmd="queued"), timeout=30, cancel_event=event)
        pool.cancel(event)
        for future in (active, queued):
            with self.assertRaises(LeanCutoffError):
                future.result(timeout=2)
        self.assertEqual([r["cmd"] for r in self.requests()], ["stall"])
        self.assertEqual(len(pool._free_workers), 1)

    def test_cancelled_worker_restarts_lazily_and_replays_cached_environment_next_batch(self):
        pool = self.pool()
        header = pool.run(Command(cmd="header"), timeout=2)
        old_proc = pool._workers[0]._proc
        event = threading.Event()
        active = self.executor.submit(pool.run, Command(cmd="stall", env=header.env), timeout=30, cancel_event=event)
        self.wait_for(lambda: len(self.requests()) == 2)
        pool.cancel(event)
        with self.assertRaises(LeanCutoffError):
            active.result(timeout=2)
        self.assertFalse(pool._workers[0].is_alive(), "cutoff must not restart the worker")
        fresh_event = threading.Event()
        response = pool.run(Command(cmd="next", env=header.env), timeout=2, cancel_event=fresh_event)
        self.assertLess(response.env, 0)
        self.assertNotEqual(old_proc.pid, pool._workers[0]._proc.pid)
        self.assertEqual([r["cmd"] for r in self.requests()], ["header", "stall", "header", "next"])
        next_active = self.executor.submit(pool.run, Command(cmd="stall"), timeout=30, cancel_event=fresh_event)
        self.wait_for(lambda: len(self.requests()) == 5)
        self.assertEqual(pool.cancel(event), 0, "an old batch must not cancel a new worker lease")
        self.assertTrue(pool._workers[0].is_alive())
        pool.cancel(fresh_event)
        with self.assertRaises(LeanCutoffError):
            next_active.result(timeout=2)

    def test_cancel_during_result_decoding_reaps_the_signalled_process_and_its_pipes(self):
        pool = self.pool()
        worker = pool._workers[0]
        proc = worker._proc
        decoding, release = threading.Event(), threading.Event()
        add = pool.session_cache.add

        def delayed_add(*args, **kwargs):
            decoding.set()
            if not release.wait(2):
                raise AssertionError("test did not release the response")
            return add(*args, **kwargs)

        event = threading.Event()
        with patch.object(pool.session_cache, "add", side_effect=delayed_add):
            active = self.executor.submit(pool.run, Command(cmd="finished"), timeout=2, cancel_event=event)
            self.wait_for(decoding.is_set)
            pool.cancel(event)
            release.set()
            self.assertLess(active.result(timeout=2).env, 0)
        self.assertIsNone(worker._proc)
        self.assertTrue(proc.stdin.closed)
        self.assertTrue(proc.stdout.closed)
        self.assertLess(pool.run(Command(cmd="recovered"), timeout=2).env, 0)

    def test_cutoff_interrupts_long_replay_and_restart_warmup_without_poisoning_state(self):
        for phase in ("replay", "warmup"):
            with self.subTest(phase=phase):
                pool = self.pool(warmup_command="warm" if phase == "warmup" else None, warmup_timeout=120)
                header = pool.run(Command(cmd="header"), timeout=2)
                pool._workers[0].kill()
                blocked = "header" if phase == "replay" else "warm"
                marker = self.root / ("block_" + blocked)
                marker.touch()
                baseline = len(self.requests())
                event = threading.Event()
                active = self.executor.submit(pool.run, Command(cmd="next", env=header.env), timeout=30, cancel_event=event)
                self.wait_for(lambda: len(self.requests()) > baseline)
                started = time.monotonic()
                pool.cancel(event)
                with self.assertRaises(LeanCutoffError):
                    active.result(timeout=2)
                self.assertLess(time.monotonic() - started, 2)
                self.assertIn(header.env, pool.session_cache)
                self.assertFalse(pool._workers[0].is_alive())
                marker.unlink()
                recovered = pool.run(Command(cmd="next", env=header.env), timeout=2, cancel_event=threading.Event())
                self.assertLess(recovered.env, 0)
                pool.close()

    def test_memory_backoff_is_interruptible(self):
        pool = self.pool()
        worker = pool._workers[0]
        original_proc = worker._proc
        event = threading.Event()
        with patch("training.grpo.lean_cancellable_pool.psutil.virtual_memory", return_value=SimpleNamespace(percent=200)):
            active = self.executor.submit(pool.run, Command(cmd="never_started"), timeout=30, cancel_event=event)
            self.wait_for(lambda: original_proc.poll() is not None)
            started = time.monotonic()
            pool.cancel(event)
            with self.assertRaises(LeanCutoffError):
                active.result(timeout=2)
            self.assertLess(time.monotonic() - started, 0.5)
        self.assertEqual(self.requests(), [])
        self.assertFalse(worker.is_alive())

    def test_normal_timeout_and_crash_recover_on_the_next_request(self):
        pool = self.pool()
        with self.assertRaises(TimeoutError):
            pool.run(Command(cmd="stall"), timeout=0.1)
        self.assertFalse(pool._workers[0].is_alive())
        self.assertLess(pool.run(Command(cmd="ok"), timeout=2).env, 0)
        with self.assertRaises(ConnectionAbortedError):
            pool.run(Command(cmd="crash"), timeout=2)
        self.assertFalse(pool._workers[0].is_alive())
        self.assertLess(pool.run(Command(cmd="ok"), timeout=2).env, 0)

    def test_overlong_reply_is_a_timeout_and_the_worker_restarts(self):
        # The bound of send_and_read_reply (keep_lean_processes_cheap) holds in this
        # subclass too: reading stops one character past LEAN_REPLY_LIMIT.
        pool = self.pool()
        with patch("training.grpo.lean_cancellable_pool.LEAN_REPLY_LIMIT", 256):
            with self.assertRaises(TimeoutError) as caught:
                pool.run(Command(cmd="long"), timeout=2)
        self.assertIsInstance(caught.exception.__cause__, LeanReplyTooLong)
        self.assertFalse(pool._workers[0].is_alive())
        self.assertLess(pool.run(Command(cmd="ok"), timeout=2).env, 0)

    def test_memory_check_calls_the_installed_usage_function(self):
        # keep_lean_processes_cheap() replaces lean_interact.server.get_total_memory_usage
        # after this module is imported; the per-process check must call the replacement.
        self.config.memory_hard_limit_mb = 1 << 20
        pool = self.pool()
        pid = pool._workers[0]._proc.pid
        with patch("lean_interact.server.get_total_memory_usage", return_value=0) as usage:
            self.assertLess(pool.run(Command(cmd="ok"), timeout=2).env, 0)
        self.assertTrue(usage.called)
        self.assertEqual(usage.call_args_list[0].args[0].pid, pid)

    def test_refuses_to_signal_an_inherited_process(self):
        pool = self.pool()
        worker = pool._workers[0]
        with patch.object(worker, "_process_owner", os.getpid() + 1):
            with self.assertRaisesRegex(RuntimeError, "another Python process"):
                worker.kill()
        self.assertTrue(worker.is_alive())


if __name__ == "__main__":
    unittest.main()
