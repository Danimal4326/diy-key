# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""The AI task queue and its counts (protocol/ucp4/tasks.py)."""
import os
import time
import unittest
from unittest import mock


from diykey.ai.handlers import recognize
from diykey.protocol.ucp4 import actions
from diykey.protocol.ucp4 import tasks as task_queue

# The service environment must not leak into tests; each test sets what it needs.
for _key in [k for k in os.environ if k.startswith("DIYKEY_")]:
    os.environ.pop(_key, None)


class TestTaskQueue(unittest.TestCase):
    """The bounded recognizeKeyFrames/RequestAI pool (replaces a thread per task)."""

    def setUp(self):
        self._orig = (task_queue._task_q, dict(task_queue._task_stats))
        task_queue._task_q = None
        for k in task_queue._task_stats:
            task_queue._task_stats[k] = 0
        self.addCleanup(self._restore)

    def _drain(self, *gates):
        # Release gated tasks and wait for the workers to finish them, so none outlives
        # the test and decrements the counters after _restore/the next setUp zeroed them.
        import time
        for g in gates:
            g.set()
        q = task_queue._task_q
        for _ in range(1000):
            st = task_queue.task_queue_stats()
            if (q is None or q.empty()) and st["queued"] <= 0 and st["running"] == 0:
                break
            time.sleep(0.01)

    def _restore(self):
        task_queue._task_q = self._orig[0]
        task_queue._task_stats.clear()
        task_queue._task_stats.update(self._orig[1])

    def _env(self, **kw):
        return mock.patch.dict(os.environ, {k: str(v) for k, v in kw.items()})

    def test_runs_in_order_and_counts_running(self):
        import threading
        gate, seen, started = threading.Event(), [], threading.Event()
        self.addCleanup(self._drain, gate)

        def task(n):
            started.set()
            gate.wait(5)
            seen.append(n)

        with self._env(DIYKEY_TASK_WORKERS=1, DIYKEY_TASK_QUEUE_MAX=10):
            task_queue._submit_task("recognizeKeyFrames", task, (1,), ram=True)
            self.assertTrue(started.wait(5))
            task_queue._submit_task("RequestAI", task, (2,))
            task_queue._submit_task("recognizeKeyFrames", task, (3,), ram=True)
            stats = task_queue.task_queue_stats()
            self.assertEqual((stats["running"], stats["running_ram"]), (1, 1))
            self.assertEqual((stats["queued"], stats["queued_ram"]), (2, 1))
            gate.set()
            for _ in range(500):
                if len(seen) == 3 and task_queue.task_queue_stats()["running"] == 0:
                    break
                time.sleep(0.01)
        self.assertEqual(seen, [1, 2, 3])
        self.assertEqual(task_queue.task_queue_stats()["queued"], 0)

    def test_full_queue_drops_with_warning(self):
        import threading
        gate, started = threading.Event(), threading.Event()
        self.addCleanup(self._drain, gate)

        def block():
            started.set()
            gate.wait(5)

        with self._env(DIYKEY_TASK_WORKERS=1, DIYKEY_TASK_QUEUE_MAX=2):
            task_queue._submit_task("RequestAI", block, ())
            self.assertTrue(started.wait(5))
            self.assertTrue(task_queue._submit_task("RequestAI", block, ()))
            self.assertTrue(task_queue._submit_task("RequestAI", block, ()))
            with self.assertLogs("diykey.ucp4", "WARNING") as cm:
                self.assertFalse(task_queue._submit_task("recognizeKeyFrames", block, (),
                                                          ram=True))
        self.assertIn("queue full", cm.output[0])
        stats = task_queue.task_queue_stats()
        self.assertEqual((stats["queued"], stats["queued_ram"], stats["dropped"]), (2, 0, 1))

    def test_stale_task_is_discarded(self):
        import queue
        q = queue.Queue()
        ran = []
        task_queue._task_stats.update(queued=1, queued_ram=1)
        q.put((time.monotonic() - 1000, "recognizeKeyFrames",
               lambda: ran.append(1), (), True))

        def stop(*_a, **_k):
            raise SystemExit  # ends the worker loop once the queue is empty

        with self._env(DIYKEY_TASK_DROP_AGE_S=900), \
                mock.patch.object(q, "get", side_effect=[q.get_nowait(), SystemExit]), \
                self.assertLogs("diykey.ucp4", "WARNING") as cm:
            with self.assertRaises(SystemExit):
                task_queue._task_worker(q)
        self.assertEqual(ran, [])
        self.assertIn("dropped", cm.output[0])
        stats = task_queue.task_queue_stats()
        self.assertEqual((stats["queued"], stats["queued_ram"], stats["running"],
                          stats["dropped"]), (0, 0, 0, 1))

    def test_failing_task_does_not_kill_worker(self):
        import queue
        q = queue.Queue()
        ran = []
        task_queue._task_stats.update(queued=2)
        q.put((time.monotonic(), "RequestAI", lambda: 1 / 0, (), False))
        q.put((time.monotonic(), "RequestAI", lambda: ran.append(1), (), False))
        items = [q.get_nowait(), q.get_nowait(), SystemExit]
        with mock.patch.object(q, "get", side_effect=items), \
                self.assertLogs("diykey.ucp4", "ERROR"):
            with self.assertRaises(SystemExit):
                task_queue._task_worker(q)
        self.assertEqual(ran, [1])
        self.assertEqual(task_queue.task_queue_stats()["running"], 0)

    def test_completion_and_failure_counted_once_per_task(self):
        import queue
        q = queue.Queue()
        task_queue._task_stats.update(queued=3)
        now = time.monotonic()
        q.put((now, "recognizeKeyFrames", lambda: None, (), ("ram", "face")))
        q.put((now, "RequestAI", lambda: 1 / 0, (), False))
        q.put((now, "speechToText", lambda: None, (), ("stt",)))
        items = [q.get_nowait(), q.get_nowait(), q.get_nowait(), SystemExit]
        stats = task_queue.task_queue_stats()
        self.assertEqual((stats["completed"], stats["failed"]), (0, 0))
        with mock.patch.object(q, "get", side_effect=items), \
                self.assertLogs("diykey.ucp4", "ERROR"):
            with self.assertRaises(SystemExit):
                task_queue._task_worker(q)
        stats = task_queue.task_queue_stats()
        self.assertEqual((stats["completed"], stats["failed"]), (2, 1))
        self.assertEqual((stats["completed_ram"], stats["completed_face"]), (1, 1))
        self.assertEqual(stats["completed_stt"], 1)
        for _ in range(3):
            again = task_queue.task_queue_stats()
        self.assertEqual((again["completed"], again["failed"]), (2, 1))

    def test_handle_action_queues_instead_of_threading(self):
        submit = mock.Mock(return_value=True)
        device = {"console_host": "192.0.2.5", "mac_nosep": "fcecdaaabbcc"}
        with mock.patch.object(task_queue, "_submit_task", submit):
            self.assertEqual(actions.handle_action(
                {"action": "recognizeKeyFrames"}, {"event": "e1"}, device), {})
            # A RequestAI for a model the key doesn't run is acked, not queued.
            actions.handle_action({"action": "RequestAI"}, {"resUrl": "x"}, device)
        (kind1, fn1, _a1), kw1 = submit.call_args_list[0]
        self.assertEqual((kind1, fn1, kw1), ("recognizeKeyFrames",
                                             recognize._handle_recognize, {"ram": True}))
        self.assertEqual(submit.call_count, 1)


class TestEnhanceGroupCounting(unittest.TestCase):
    def test_worker_counts_group(self):
        import queue
        orig = dict(task_queue._task_stats)
        self.addCleanup(lambda: (task_queue._task_stats.clear(),
                                 task_queue._task_stats.update(orig)))
        for k in task_queue._task_stats:
            task_queue._task_stats[k] = 0
        task_queue._task_stats.update(queued=1, queued_enhance=1)
        seen = []
        q = queue.Queue()
        q.put((time.monotonic(), "enhanceImage",
               lambda: seen.append(dict(task_queue._task_stats)), (), "enhance"))
        with mock.patch.object(q, "get", side_effect=[q.get_nowait(), SystemExit]):
            with self.assertRaises(SystemExit):
                task_queue._task_worker(q)
        self.assertEqual((seen[0]["running_enhance"], seen[0]["queued_enhance"]), (1, 0))
        self.assertEqual(task_queue._task_stats["running_enhance"], 0)


if __name__ == "__main__":
    unittest.main()
