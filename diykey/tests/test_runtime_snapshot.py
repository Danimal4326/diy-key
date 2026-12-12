# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for the runtime.json snapshot shared by ucp4 and the reporter."""
import json
import os
import stat
import tempfile
import unittest
from datetime import datetime, timezone
from unittest import mock


from diykey.host import runtime_snapshot
from diykey.ai import face_recog
from diykey.ai import reid_model
from diykey.ai.handlers import warmup
from diykey.protocol.ucp4 import actions
from diykey.protocol.ucp4 import flags as feature_flags
from diykey.protocol.ucp4 import snapshot as runtime_status
from diykey.protocol.ucp4 import state as ucp4_state
from diykey.protocol.ucp4 import tasks as task_queue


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


class TestOptionalFields(unittest.TestCase):
    def test_optional_fields_kept_and_none_left_out(self):
        snap = runtime_snapshot.build(
            connected=False, console_host="", ai_mode="", queues={}, models=[],
            workers=2, stages=None, feature_flags={"at": "x", "flags": {"supportStt": False}})
        self.assertEqual(snap["workers"], 2)
        self.assertNotIn("stages", snap)
        self.assertEqual(snap["feature_flags"]["flags"], {"supportStt": False})

    def test_unknown_field_is_an_error(self):
        with self.assertRaises(TypeError):
            runtime_snapshot.build(connected=False, console_host="", ai_mode="", queues={},
                                   models=[], typo=1)


class TestStageWindow(unittest.TestCase):
    def test_empty(self):
        self.assertIsNone(runtime_snapshot.StageWindow("k").summary())

    def test_last_and_average_skip_missing_stages(self):
        w = runtime_snapshot.StageWindow("recognizeKeyFrames", size=3)
        w.add({"clip": 100, "tags": 200}, 10, 320, at="t1")
        w.add({"clip": 300}, 30, 330, at="t2")
        out = w.summary()
        self.assertEqual(out["count"], 2)
        self.assertEqual(out["at"], "t2")
        rows = {r["name"]: r for r in out["rows"]}
        self.assertEqual([r["name"] for r in out["rows"]], ["clip", "tags"])
        self.assertEqual(rows["clip"], {"name": "clip", "last_ms": 300, "avg_ms": 200})
        # The last task skipped "tags": no last value, and its average only counts the first.
        self.assertEqual(rows["tags"], {"name": "tags", "last_ms": None, "avg_ms": 200})
        self.assertEqual(out["wait_ms"], {"last": 30, "avg": 20})
        self.assertEqual(out["total_ms"], {"last": 330, "avg": 325})

    def test_window_drops_oldest(self):
        w = runtime_snapshot.StageWindow("k", size=2)
        for ms in (100, 200, 400):
            w.add({"post": ms}, 0, ms)
        out = w.summary()
        self.assertEqual(out["count"], 2)
        self.assertEqual(out["rows"][0]["avg_ms"], 300)


class TestRuntimeExtra(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self._state = ucp4_state.STATE_DIR
        ucp4_state.STATE_DIR = self.tmp.name
        self.addCleanup(setattr, ucp4_state, "STATE_DIR", self._state)
        self.addCleanup(setattr, feature_flags, "_sent_flags", feature_flags._sent_flags)
        self.addCleanup(setattr, warmup, "_warmup", warmup._warmup)

    def test_feature_flags_are_the_ones_sent(self):
        feature_flags._sent_flags = None
        self.assertIsNone(runtime_status._runtime_extra()["feature_flags"])
        with mock.patch.dict(os.environ, {"DIYKEY_PERSON_REID": "0"}):
            sent = feature_flags._getinfo_feature_flags()
        extra = runtime_status._runtime_extra()
        self.assertEqual(extra["feature_flags"]["flags"], sent)
        self.assertEqual(extra["feature_flags"]["flags"]["supportPersonReId"]["enabled"], False)
        self.assertEqual(extra["feature_flags"]["flags"]["aiMode"], "basic")
        # A copy: the next getInfo can't change a snapshot already handed out.
        extra["feature_flags"]["flags"]["aiMode"] = "x"
        self.assertEqual(feature_flags._sent_flags["flags"]["aiMode"], "basic")

    def test_getinfo_uses_the_recorded_flags(self):
        device = {"mac_nosep": "fcecda000001", "type": "UP-AI-KEY", "version": "2.2.8",
                  "device_id": "dev", "ip": "192.0.2.10"}
        reply = actions.handle_action({"action": "getInfo"}, {}, device)
        self.assertEqual(reply["featureFlags"], feature_flags._sent_flags["flags"])

    def test_warm_one_records_ok_and_failure(self):
        warmup._warmup = {}
        warmup._warm_one("good", lambda: None)

        def bad():
            raise RuntimeError("no such file")

        warmup._warm_one("bad", bad)
        extra = runtime_status._runtime_extra()["warmup"]
        self.assertEqual(extra["good"]["state"], "ok")
        self.assertIn("seconds", extra["good"])
        self.assertEqual(extra["bad"]["state"], "failed")
        self.assertIn("no such file", extra["bad"]["error"])

    def test_warm_up_says_where_a_model_runs(self):
        warmup._warmup = {}
        tagger = mock.Mock(session=mock.Mock(description="NPU (Intel(R) AI Boost, f16)"))
        tagger.plus._session = mock.Mock(spec=["get_providers"])
        tagger.plus._session.get_providers.return_value = ["CPUExecutionProvider"]
        with mock.patch.object(warmup, "_tagger", tagger), \
                mock.patch.object(reid_model, "where", "onnxruntime CPU"):
            for name in ("detector", "RAM++", "re-ID", "LPR"):
                warmup._warm_result(name, "ok", 1)
        self.assertEqual({k: v.get("where") for k, v in warmup._warmup.items()},
                         {"detector": "NPU (Intel(R) AI Boost, f16)", "RAM++": "onnxruntime CPU",
                          "re-ID": "onnxruntime CPU", "LPR": None})

    def test_detector_warm_up_says_when_the_model_did_not_load(self):
        warmup._warmup = {}
        with mock.patch.object(warmup, "_get_tagger", return_value=None):
            with mock.patch.dict(os.environ, {"DIYKEY_RAM_MODEL": "0"}):
                warmup._warm_ram_plus()
            self.assertNotIn("detector", warmup._warmup)
            with mock.patch.dict(os.environ, {"DIYKEY_RAM_MODEL": "/m/yolo.onnx"}):
                warmup._warm_ram_plus()
        self.assertEqual(warmup._warmup["detector"]["state"], "failed")

    def test_face_warm_up_fails_without_models(self):
        with mock.patch.object(face_recog._models, "infer_fn", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "did not load"):
                warmup._warm_face(None)

    def test_extra_fields_are_known_to_the_snapshot(self):
        extra = runtime_status._runtime_extra()
        self.assertTrue(set(extra) <= set(runtime_snapshot.OPTIONAL))
        self.assertEqual(extra["workers"], max(1, task_queue._env_number(
            "DIYKEY_TASK_WORKERS", 1)))
        self.assertIn("used_fraction", extra["search_db"])
        runtime_snapshot.build(connected=False, console_host="", ai_mode="", queues={},
                               models=[], **extra)

    def test_reporter_fields_survive_a_failing_extra(self):
        with mock.patch.object(runtime_status, "_runtime_extra",
                               side_effect=RuntimeError("boom")):
            runtime_status._write_runtime_snapshot(self.tmp.name)
        with open(os.path.join(self.tmp.name, "runtime.json")) as f:
            saved = json.load(f)
        for key in ("written_at", "connected", "queues", "models", "ai_mode"):
            self.assertIn(key, saved)
        self.assertNotIn("feature_flags", saved)
        runtime_status._write_runtime_snapshot(self.tmp.name)
        with open(os.path.join(self.tmp.name, "runtime.json")) as f:
            self.assertIn("workers", json.load(f))

    def test_module_states(self):
        env = {"DIYKEY_RAM_MODEL": "/m/yolo.onnx", "DIYKEY_FACE": "0", "DIYKEY_VLM": "openai",
               "DIYKEY_STT": "openai", "DIYKEY_STT_URL": "http://127.0.0.1:8001/v3/x"}
        states = runtime_status._module_states(env)
        self.assertTrue(states["tags"])
        self.assertFalse(states["face"])
        self.assertTrue(states["vlm"])
        self.assertTrue(states["stt"])
        self.assertFalse(states["reid"])
        self.assertFalse(states["e5"])
        for off in ("0", "off", "false", "no", ""):
            self.assertFalse(runtime_status._module_states({"DIYKEY_RAM_MODEL": off})["tags"])


class TestQueueSnapshot(unittest.TestCase):
    def test_all_and_nonempty_groups(self):
        stats = {
            "queued": 2, "running": 1, "dropped": 3,
            "queued_ram": 2, "running_ram": 1,
            "queued_face": 0, "running_face": 0,
            "queued_lpr": 1, "running_lpr": 0,
        }
        with mock.patch.object(task_queue, "task_queue_stats", return_value=stats):
            snapshot = task_queue._queue_snapshot()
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
        with mock.patch.object(task_queue, "task_queue_stats", return_value=stats):
            snapshot = task_queue._queue_snapshot()
        self.assertEqual(snapshot["all"]["completed"], 3)
        self.assertEqual(snapshot["all"]["failed"], 1)
        self.assertEqual(snapshot["face"], {"queued": 0, "running": 0, "dropped": 0,
                                            "completed": 2, "failed": 1})
        self.assertEqual(snapshot["ram"]["completed"], 2)
        self.assertEqual(snapshot["stt"]["completed"], 1)
        self.assertNotIn("lpr", snapshot)


if __name__ == "__main__":
    unittest.main()
