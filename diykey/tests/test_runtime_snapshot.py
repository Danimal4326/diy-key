# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for the runtime.json snapshot shared by ucp4 and the reporter."""
import json
import os
import stat
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _path in (_ROOT, os.path.join(_ROOT, "stage3_wss")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import runtime_snapshot  # noqa: E402
import ucp4_client  # noqa: E402


class TestRuntimeSnapshot(unittest.TestCase):
    def test_build_shape_and_sorting(self):
        now = datetime(2026, 12, 3, 12, 0, 0, tzinfo=timezone.utc)
        snap = runtime_snapshot.build(
            connected=True, console_host="console.example", ai_mode="deep",
            queues={"all": {"queued": 1, "running": 2, "dropped": 0}},
            models=["z", "a"], now=now)
        self.assertEqual(snap["written_at"], "2026-12-03T12:00:00Z")
        self.assertTrue(snap["connected"])
        self.assertEqual(snap["models"], ["a", "z"])
        self.assertEqual(snap["queues"]["all"]["running"], 2)

    def test_write_is_private_json(self):
        with tempfile.TemporaryDirectory() as d:
            path = runtime_snapshot.write(
                d, connected=False, console_host="", ai_mode="",
                queues={"all": {"queued": 0, "running": 0, "dropped": 0,
                                "completed": 4, "failed": 1}},
                models=[])
            self.assertEqual(path, os.path.join(d, "runtime.json"))
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
            with open(path) as f:
                saved = json.load(f)
            self.assertEqual(saved["queues"]["all"]["completed"], 4)
            self.assertEqual(saved["queues"]["all"]["failed"], 1)


class TestQueueSnapshot(unittest.TestCase):
    def test_all_and_nonempty_groups(self):
        stats = {
            "queued": 2, "running": 1, "dropped": 3,
            "queued_ram": 2, "running_ram": 1,
            "queued_face": 0, "running_face": 0,
            "queued_lpr": 1, "running_lpr": 0,
        }
        with mock.patch.object(ucp4_client, "task_queue_stats", return_value=stats):
            snapshot = ucp4_client._queue_snapshot()
        self.assertEqual(snapshot["all"],
                         {"queued": 2, "running": 1, "dropped": 3,
                          "completed": 0, "failed": 0})
        self.assertEqual(snapshot["ram"],
                         {"queued": 2, "running": 1, "dropped": 0,
                          "completed": 0, "failed": 0})
        self.assertEqual(snapshot["lpr"],
                         {"queued": 1, "running": 0, "dropped": 0,
                          "completed": 0, "failed": 0})
        self.assertNotIn("face", snapshot)

    def test_completed_and_failed_groups_stay_visible(self):
        stats = {
            "queued": 0, "running": 0, "dropped": 0,
            "completed": 3, "failed": 1,
            "completed_face": 2, "failed_face": 1,
            "completed_ram": 2, "failed_ram": 0,
            "completed_stt": 1, "failed_stt": 0,
        }
        with mock.patch.object(ucp4_client, "task_queue_stats", return_value=stats):
            snapshot = ucp4_client._queue_snapshot()
        self.assertEqual(snapshot["all"]["completed"], 3)
        self.assertEqual(snapshot["all"]["failed"], 1)
        self.assertEqual(snapshot["face"], {"queued": 0, "running": 0, "dropped": 0,
                                            "completed": 2, "failed": 1})
        self.assertEqual(snapshot["ram"]["completed"], 2)
        self.assertEqual(snapshot["stt"]["completed"], 1)
        self.assertNotIn("lpr", snapshot)


if __name__ == "__main__":
    unittest.main()
