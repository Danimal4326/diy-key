# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for the bounded task activity log."""
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone


from diykey.host import activity


class TestActivity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name

    def test_records_counters_stages_and_mode(self):
        now = datetime.now(timezone.utc)
        activity.record(self.d, "recognizeKeyFrames", camera="cam1", detail="person,car",
                        total_ms=1200, stages={"clip": 100, "tags": 900}, at=now)
        activity.record(self.d, "summary", ok=False, total_ms=3000,
                        stages={"clip": 300, "tags": 1800}, at=now)
        events, counters, stages = activity.read(self.d, limit=10, now=now)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["kind"], "summary")  # newest first
        self.assertEqual(counters["tags"], {"ok": 1, "failed": 0})
        self.assertEqual(counters["describe"], {"ok": 0, "failed": 1})
        self.assertEqual(stages["clip"], 200)
        self.assertEqual(stages["tags"], 1350)
        mode = os.stat(os.path.join(self.d, activity.FILE_NAME)).st_mode & 0o777
        self.assertEqual(mode, 0o600)

    def test_find_searches_the_whole_file(self):
        now = datetime.now(timezone.utc)
        activity.record(self.d, "enhanceImage", at=now - timedelta(minutes=30))
        for i in range(30):
            activity.record(self.d, "recognizeKeyFrames", ok=i != 3, at=now)
        activity.record(self.d, "deleteModel", at=now)
        faces = activity.find(self.d, caps=["faces"])
        self.assertEqual([e["kind"] for e in faces], ["enhanceImage"])
        self.assertEqual([e["kind"] for e in activity.find(self.d, kinds=["deleteModel"])],
                         ["deleteModel"])
        failed = activity.find(self.d, failed=True)
        self.assertEqual(len(failed), 1)
        self.assertIs(failed[0]["ok"], False)
        newest = activity.find(self.d, limit=5)
        self.assertEqual(len(newest), 5)
        self.assertEqual(newest[0]["kind"], "deleteModel")
        self.assertEqual(len(activity.find(self.d, limit="junk")), 32)

    def test_old_events_count_but_are_not_averaged(self):
        now = datetime.now(timezone.utc)
        activity.record(self.d, "summary", total_ms=10, at=now - timedelta(days=2))
        activity.record(self.d, "summary", total_ms=20, at=now)
        events, counters, stages = activity.read(self.d, now=now)
        self.assertEqual(len(events), 2)
        self.assertEqual(counters["describe"], {"ok": 1, "failed": 0})
        self.assertEqual(stages, {})

    def test_bad_lines_and_bad_stage_values_are_ignored(self):
        path = os.path.join(self.d, activity.FILE_NAME)
        stamp = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
        with open(path, "w") as f:
            f.write("not json\n")
            f.write('{"at":"' + stamp + '","cap":"tags","ok":true,'
                    '"stages":{"clip":"bad"}}\n')
        events, counters, stages = activity.read(self.d)
        self.assertEqual(len(events), 1)
        self.assertEqual(counters["tags"], {"ok": 1, "failed": 0})
        self.assertEqual(stages, {})

    def test_clear(self):
        activity.record(self.d, "summary")
        activity.clear(self.d)
        self.assertFalse(os.path.exists(os.path.join(self.d, activity.FILE_NAME)))
        activity.clear(self.d)  # absent is fine


if __name__ == "__main__":
    unittest.main()
