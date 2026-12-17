# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for the diy-key local web UI."""
import json
import os
import re
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
from unittest import mock
from urllib import request

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

from diykey.host import activity
from diykey.targets import envfile
from diykey.orchestrator import settings
from diykey.webui import server as webui
from diykey.webui import status_api
from diykey.webui import access
from diykey.host import system_stats
from diykey.core import env_schema

for _key in [k for k in os.environ if k.startswith(("DIYKEY_ORCHESTRATOR_", "DIYKEY_ORCHESTRATOR_"))]:
    os.environ.pop(_key, None)


class TestBuildStatus(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name
        with open(os.path.join(self.d, "adopt_state.json"), "w") as f:
            json.dump({"hosts": ["console.example:7442"], "token": "x"}, f)
        now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        with open(os.path.join(self.d, "runtime.json"), "w") as f:
            json.dump({
                "written_at": now, "connected": True, "console_host": "console.example",
                "ai_mode": "deep",
                "queues": {"all": {"queued": 1, "running": 1, "dropped": 0}},
                "models": ["yolov9_s"],
            }, f)

    def test_status_shape_and_no_keys(self):
        settings.save(self.d, endpoint="https://orch.example/api/v1/report",
                      report_key="diyo_secret", control_key="diyo_control")
        metrics = {
            "cpu": {"load": 30.0, "temperature": 60.0},
            "gpu": {"load": 10.0, "temperature": 55.0},
            "npu": {"load": None, "temperature": None},
            "ram": {"totalKilobytes": 1024, "usedFraction": 0.5},
            "storage": {"totalBytes": 2048, "usedBytes": 1024},
        }
        with mock.patch.object(system_stats, "collect_instant_metrics", return_value=metrics):
            status = status_api.build_status(self.d, "diy-key-1", "dev-1", {"fw_version": "2.2.6"})
        self.assertEqual(status["instance"]["hostname"], "diy-key-1")
        self.assertTrue(status["instance"]["adopted"])
        self.assertEqual(status["instance"]["firmware"], "2.2.6")
        self.assertEqual(status["queues"]["all"]["running"], 1)
        self.assertEqual(status["models"]["loaded"], ["yolov9_s"])
        self.assertTrue(status["orchestrator"]["report_key_set"])
        self.assertTrue(status["orchestrator"]["control_key_set"])
        blob = json.dumps(status)
        self.assertNotIn("diyo_secret", blob)
        self.assertNotIn("diyo_control", blob)

    def test_status_has_the_new_sections(self):
        env_file = os.path.join(self.d, "diykey.env")
        detector = os.path.join(self.d, "detector.onnx")
        open(detector, "w").close()
        with open(env_file, "w") as f:
            f.write(f"DIYKEY_FACE=1\nDIYKEY_RAM_MODEL={detector}\n")
        with mock.patch.object(system_stats, "collect_instant_metrics", return_value={}):
            status = status_api.build_status(self.d, "diy-key-1", "dev-1", {"fw_version": "2.2.6"},
                                        environ={"DIYKEY_ENV_FILE": env_file},
                                        platform="linux")
        self.assertEqual(status["target"]["env_file"], env_file)
        self.assertEqual(len(status["modules"]), 11)
        self.assertIn("system", status)
        self.assertIn("services", status)
        self.assertIn("activity", status)
        self.assertIsInstance(status["activity"]["counters"], list)
        self.assertGreaterEqual(status["target"]["pending"], 2)
        tags = next(m for m in status["modules"] if m["id"] == "tags")
        self.assertTrue(tags["on"])
        self.assertTrue(tags["ready"])

    def test_shared_inference_is_visible_on_the_feature_rows(self):
        env_file = os.path.join(self.d, "diykey.env")
        open(env_file, "w").close()
        env = {"DIYKEY_ENV_FILE": env_file, "DIYKEY_MODELD_MODE": "remote",
               "DIYKEY_MODELD_URL": "http://shared.example:8092",
               "DIYKEY_FACE_MODE": "remote", "DIYKEY_LPR_MODE": "remote"}
        with mock.patch.object(system_stats, "collect_instant_metrics", return_value={}), \
                mock.patch.object(status_api, "_shared_health", return_value=True):
            status = status_api.build_status(self.d, "diy-key-1", "dev-1",
                                             {"fw_version": "2.2.8"}, environ=env,
                                             platform="linux")
        self.assertEqual(set(status["inference"]), {"tags", "face", "lpr"})
        rows = {m["id"]: m for m in status["modules"]}
        for mid in ("tags", "face", "lpr"):
            self.assertTrue(rows[mid]["shared"]["active"], mid)
            self.assertTrue(rows[mid]["on"], mid)
            self.assertTrue(rows[mid]["ready"], mid)
            self.assertIsNone(rows[mid]["problem"], mid)

    def test_waiting_shared_inference_is_a_problem(self):
        env_file = os.path.join(self.d, "diykey.env")
        open(env_file, "w").close()
        env = {"DIYKEY_ENV_FILE": env_file, "DIYKEY_MODELD_MODE": "remote",
               "DIYKEY_MODELD_URL": "http://shared.example:8092",
               "DIYKEY_FACE_MODE": "remote", "DIYKEY_LPR_MODE": "remote"}
        with mock.patch.object(system_stats, "collect_instant_metrics", return_value={}), \
                mock.patch.object(status_api, "_shared_health", return_value=False):
            status = status_api.build_status(self.d, "diy-key-1", "dev-1",
                                             {"fw_version": "2.2.8"}, environ=env,
                                             platform="linux")
        rows = {m["id"]: m for m in status["modules"]}
        for mid in ("tags", "face", "lpr"):
            self.assertTrue(rows[mid]["shared"]["waiting"], mid)
            self.assertFalse(rows[mid]["ready"], mid)
            self.assertIn("Waiting for shared inference", rows[mid]["problem"]["text"], mid)

    def test_shared_health_rejects_a_different_service(self):
        class Resp:
            def __init__(self, body):
                self.body = json.dumps(body).encode()
            def read(self):
                return self.body
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
        with mock.patch.object(status_api.urls, "urlopen_no_redirect",
                               return_value=Resp({"ok": True, "service": "other", "api": 1})):
            self.assertFalse(status_api._shared_health("http://daemon"))
        with mock.patch.object(status_api.urls, "urlopen_no_redirect",
                               return_value=Resp({"ok": True, "service": "diy-inference", "api": 1})):
            self.assertTrue(status_api._shared_health("http://daemon"))

    def test_redact_scrubs_shared_endpoint_urls(self):
        env_file = os.path.join(self.d, "diykey.env")
        open(env_file, "w").close()
        env = {"DIYKEY_ENV_FILE": env_file, "DIYKEY_MODELD_MODE": "remote",
               "DIYKEY_MODELD_URL": "http://shared.example:8092",
               "DIYKEY_FACE_MODE": "remote", "DIYKEY_LPR_MODE": "remote"}
        with mock.patch.object(system_stats, "collect_instant_metrics", return_value={}), \
                mock.patch.object(status_api, "_shared_health", return_value=True):
            status = status_api.build_status(self.d, "diy-key-1", "dev-1",
                                             {"fw_version": "2.2.8"}, environ=env,
                                             platform="linux")
        view = status_api.redact(status)
        self.assertNotIn("http://shared.example:8092", json.dumps(view))
        self.assertEqual(view["inference"]["tags"]["url"], "")
        rows = {m["id"]: m for m in view["modules"]}
        self.assertEqual(rows["tags"]["shared"]["url"], "")
        self.assertNotIn("http://shared.example:8092", rows["tags"]["ready_detail"])

    def test_auto_mode_does_not_report_a_dead_or_modelless_shared_detector(self):
        env_file = os.path.join(self.d, "diykey.env")
        open(env_file, "w").close()
        env = {"DIYKEY_ENV_FILE": env_file, "DIYKEY_MODELD_MODE": "auto",
               "DIYKEY_MODELD_URL": "http://shared.example:8092"}
        with mock.patch.object(system_stats, "collect_instant_metrics", return_value={}), \
                mock.patch.object(status_api, "_shared_health", return_value=True):
            status = status_api.build_status(self.d, "diy-key-1", "dev-1",
                                             {"fw_version": "2.2.8"}, environ=env,
                                             platform="linux")
        self.assertNotIn("tags", status["inference"])
        local_env = dict(env, DIYKEY_RAM_MODEL="/tmp/local-detector.pt")
        with mock.patch.object(system_stats, "collect_instant_metrics", return_value={}), \
                mock.patch.object(status_api, "_shared_health", return_value=False):
            status = status_api.build_status(self.d, "diy-key-1", "dev-1",
                                             {"fw_version": "2.2.8"}, environ=local_env,
                                             platform="linux")
        self.assertNotIn("tags", status["inference"])
        rows = {m["id"]: m for m in status["modules"]}
        self.assertNotIn("shared", rows["tags"])

    def test_core_passes_the_snapshot_fields_through(self):
        path = os.path.join(self.d, "runtime.json")
        with open(path) as f:
            runtime = json.load(f)
        runtime.update(workers=2, warmup={"CLIP": {"state": "ok", "seconds": 3.2}},
                       feature_flags={"at": "2026-01-01T00:00:00Z", "flags": {"aiMode": "basic"}},
                       not_a_core_field=1)
        with open(path, "w") as f:
            json.dump(runtime, f)
        with mock.patch.object(system_stats, "collect_instant_metrics", return_value={}):
            status = status_api.build_status(self.d, "diy-key-1", "dev-1", {"fw_version": "2.2.8"})
        self.assertEqual(status["core"], {
            "workers": 2, "warmup": {"CLIP": {"state": "ok", "seconds": 3.2}},
            "feature_flags": {"at": "2026-01-01T00:00:00Z", "flags": {"aiMode": "basic"}}})
        self.assertEqual(status["unread"], {})

    def test_core_is_empty_without_a_snapshot(self):
        os.remove(os.path.join(self.d, "runtime.json"))
        with mock.patch.object(system_stats, "collect_instant_metrics", return_value={}):
            status = status_api.build_status(self.d, "diy-key-1", "dev-1", {"fw_version": "2.2.8"})
        self.assertEqual(status["core"], {})

    def test_unread_lists_readings_without_a_reader(self):
        metrics = {
            "cpu": {"load": 30.0, "temperature": 60.0},
            "gpu": {"load": None, "temperature": None},
            "npu": {"load": None, "temperature": None},
            "ram": {"totalKilobytes": 1024, "usedFraction": 0.5},
            "storage": {"totalBytes": 2048, "usedBytes": 1024},
        }
        with mock.patch.object(system_stats, "collect_instant_metrics", return_value=metrics):
            status = status_api.build_status(self.d, "diy-key-1", "dev-1", {"fw_version": "2.2.8"})
        self.assertEqual(sorted(status["unread"]), ["gpu.load", "gpu.temperature",
                                                     "npu.load", "npu.temperature"])
        self.assertEqual(status["unread"]["gpu.load"],
                         system_stats.SOURCES["gpu.load"])

    def test_missing_model_is_not_ready(self):
        env_file = os.path.join(self.d, "diykey.env")
        with open(env_file, "w") as f:
            f.write("DIYKEY_FACE_ENHANCE_MODEL=/nonexistent/gfpgan.onnx\n"
                    "DIYKEY_FACE_MODELS=/nonexistent/faces\n")
        with mock.patch.object(system_stats, "collect_instant_metrics", return_value={}):
            status = status_api.build_status(self.d, "diy-key-1", "dev-1", {"fw_version": "2.2.6"},
                                        environ={"DIYKEY_ENV_FILE": env_file},
                                        platform="linux")
        rows = {m["id"]: m for m in status["modules"]}
        for mid in ("face", "enhance"):
            self.assertTrue(rows[mid]["on"], mid)
            self.assertFalse(rows[mid]["ready"], mid)

    def test_database_setting_reaches_the_services_view(self):
        env_file = os.path.join(self.d, "diykey.env")
        with open(env_file, "w") as f:
            f.write("DIYKEY_PG=0\n")
        with mock.patch.object(system_stats, "collect_instant_metrics", return_value={}):
            status = status_api.build_status(self.d, "diy-key-1", "dev-1",
                                        {"fw_version": "2.2.8"},
                                        environ={"DIYKEY_ENV_FILE": env_file},
                                        platform="linux")
        db = next(s for s in status["services"] if s["id"] == "database")
        self.assertEqual(db["state"], "off")

    def test_core_service_row_comes_from_the_snapshot(self):
        path = os.path.join(self.d, "runtime.json")
        with open(path) as f:
            runtime = json.load(f)
        runtime.update(process_mb=3072, started_at="2026-01-01T00:00:00Z")
        with open(path, "w") as f:
            json.dump(runtime, f)
        with mock.patch.object(system_stats, "collect_instant_metrics", return_value={}):
            status = status_api.build_status(self.d, "diy-key-1", "dev-1", {"fw_version": "2.2.8"},
                                        environ={}, platform="linux")
        core = next(s for s in status["services"] if s["id"] == "core")
        self.assertEqual(core["state"], "running")
        self.assertEqual(core["memory"], 3072 * 1024 * 1024)
        self.assertTrue(core["uptime"])
        os.remove(path)
        with mock.patch.object(system_stats, "collect_instant_metrics", return_value={}):
            status = status_api.build_status(self.d, "diy-key-1", "dev-1", {"fw_version": "2.2.8"},
                                        environ={}, platform="linux")
        core = next(s for s in status["services"] if s["id"] == "core")
        self.assertEqual(core["state"], "not reporting")
        self.assertIsNone(core["memory"])

    def test_counters_are_numbers_when_events_exist(self):
        activity.record(self.d, "recognizeKeyFrames", camera="cam1", total_ms=100,
                        stages={"tags": 80})
        activity.record(self.d, "summary", ok=False, total_ms=50)
        with mock.patch.object(system_stats, "collect_instant_metrics", return_value={}):
            status = status_api.build_status(self.d, "diy-key-1", "dev-1",
                                        {"fw_version": "2.2.8"})
        rows = {row["id"]: row for row in status["activity"]["counters"]}
        self.assertEqual(rows["tags"]["count"], 1)
        self.assertEqual(rows["tags"]["failed"], 0)
        self.assertEqual(rows["describe"]["count"], 0)
        self.assertEqual(rows["describe"]["failed"], 1)
        self.assertIsInstance(rows["tags"]["count"], int)

    def _console_status(self, runtime_extra=None, env_lines="", environ=None):
        path = os.path.join(self.d, "runtime.json")
        if runtime_extra:
            with open(path) as f:
                runtime = json.load(f)
            runtime.update(runtime_extra)
            with open(path, "w") as f:
                json.dump(runtime, f)
        env_file = os.path.join(self.d, "diykey.env")
        with open(env_file, "w") as f:
            f.write(env_lines)
        env = {"DIYKEY_ENV_FILE": env_file, "DIYKEY_CONTAINER": "1", **(environ or {})}
        with mock.patch.object(system_stats, "collect_instant_metrics", return_value={}), \
             mock.patch.object(status_api, "converter", None):
            return status_api.build_status(self.d, "diy-key-1", "dev-1", {"fw_version": "2.2.8"},
                                      environ=env, platform="linux")

    def test_console_fields(self):
        status = self._console_status(
            {"warmup": {"LPR": {"state": "failed",
                                "error": "OSError('OCR model not found: cct')\\nmore"}},
             "feature_flags": {"at": "2026-01-01T00:00:00Z", "flags": {
                 "supportFaceRecognition": {"enabled": False, "version": "v1"},
                 "supportImageSearch": {"enabled": True, "version": "v1"}}}},
            env_lines="DIYKEY_FACE_MIN_PX=80\n")
        self.assertEqual(status["core_reporting"]["state"], "running")
        self.assertEqual(status["apply"]["runtime"], "docker")
        self.assertEqual(status["pending"], [{"key": "DIYKEY_FACE_MIN_PX", "feature": "face",
                                              "label": "Smallest face"}])
        self.assertEqual(status["protect_drift"], {
            "flag": "supportFaceRecognition", "label": "face recognition", "sent": False,
            "now": True, "at": "2026-01-01T00:00:00Z", "flags": ["supportFaceRecognition"]})
        items = {item["id"]: item for item in status["attention"]}
        self.assertEqual(list(items), ["model-failed:lpr", "pending-restart", "protect-drift"])
        self.assertEqual(items["model-failed:lpr"]["level"], "bad")
        self.assertEqual(items["model-failed:lpr"]["detail"],
                         "OSError('OCR model not found: cct')")
        self.assertEqual(items["model-failed:lpr"]["action"],
                         {"kind": "feature", "target": "lpr"})
        self.assertIn("when the container is recreated", items["pending-restart"]["detail"])
        self.assertIn("Smallest face", items["pending-restart"]["detail"])
        self.assertEqual(items["protect-drift"]["action"],
                         {"kind": "protect", "target": "supportFaceRecognition"})
        rows = {m["id"]: m for m in status["modules"]}
        self.assertEqual(rows["lpr"]["fail_reason"], "OSError('OCR model not found: cct')")
        self.assertEqual(rows["clip"]["protect_flag"],
                         {"name": "supportImageSearch", "sent": True, "now": True})
        self.assertEqual(rows["tags"]["model_slots"][0]["key"], "DIYKEY_RAM_MODEL")
        self.assertEqual(rows["tags"]["model_slots"][0]["kind"], "coco-detector")
        core = next(s for s in status["services"] if s["id"] == "core")
        self.assertIn("restart", core["actions"])

    def test_all_good_has_no_attention(self):
        status = self._console_status()
        self.assertEqual(status["attention"], [])
        self.assertIsNone(status["protect_drift"])
        self.assertEqual(status["pending"], [])

    def test_a_silent_core_hides_drift(self):
        status = self._console_status({
            "written_at": "2026-01-01T00:00:00Z",
            "feature_flags": {"at": "2026-01-01T00:00:00Z", "flags": {
                "supportFaceRecognition": {"enabled": False}}}})
        self.assertEqual(status["core_reporting"]["state"], "stale")
        self.assertIsNone(status["protect_drift"])
        self.assertEqual([i["id"] for i in status["attention"]], ["core-silent"])
        self.assertEqual(status["attention"][0]["action"], {"kind": "restart", "target": "core"})
        os.remove(os.path.join(self.d, "runtime.json"))
        status = self._console_status()
        self.assertEqual(status["core_reporting"], {"state": "not reporting", "age_s": None})
        self.assertEqual(status["attention"][0]["detail"], "It has written no status.")

    def test_protect_drift(self):
        now = {flag: True for flag in env_schema.FLAG_LABELS}
        self.assertIsNone(status_api._protect_drift(None, now))
        self.assertIsNone(status_api._protect_drift({"flags": {"aiMode": "basic"}}, now))
        sent = {"at": "t", "flags": {"supportStt": {"enabled": False},
                                     "supportDeepMode": False}}
        out = status_api._protect_drift(sent, now)
        self.assertEqual(out["flag"], "supportStt")
        self.assertEqual(out["flags"], ["supportStt", "supportDeepMode"])

    def test_failed_jobs(self):
        records = [{"id": "j1", "exporter": "osnet", "state": "failed",
                    "error": "sha256 mismatch\ntrace"},
                   {"id": "j2", "exporter": "e5", "status": {"state": "failed", "error": "x"}},
                   {"id": "j3", "exporter": "e5", "state": "done"}, "junk"]
        fake = mock.Mock(recent=lambda state_dir, environ=None: records)
        with mock.patch.object(status_api, "converter", fake):
            jobs = status_api._failed_jobs(self.d)
        self.assertEqual(jobs, [{"id": "j1", "exporter": "osnet", "error": "sha256 mismatch"},
                                {"id": "j2", "exporter": "e5", "error": "x"}])
        broken = mock.Mock(recent=mock.Mock(side_effect=OSError("gone")))
        with mock.patch.object(status_api, "converter", broken):
            self.assertEqual(status_api._failed_jobs(self.d), [])
        with mock.patch.object(status_api, "converter", None):
            self.assertEqual(status_api._failed_jobs(self.d), [])

    def test_attention_order_and_jobs(self):
        reporting = {"state": "stale", "age_s": 130.0}
        modules = [{"id": "tags", "name": "Object tags", "fail_reason": "bad model"},
                   {"id": "clip", "name": "Find Anything", "fail_reason": ""}]
        apply = {"takes_effect": "when the key restarts"}
        drift = {"flag": "supportStt", "sent": True, "now": False}
        items = status_api.attention(reporting, modules,
                                [{"key": "K", "feature": "face", "label": "A"},
                                 {"key": "L", "feature": "face", "label": "B"}],
                                apply, drift,
                                [{"id": "j1", "exporter": "osnet", "error": "boom"}])
        self.assertEqual([i["id"] for i in items], ["core-silent", "model-failed:tags",
                                                    "job-failed:j1", "pending-restart",
                                                    "protect-drift"])
        self.assertEqual(items[0]["detail"], "Its last status is 2 m old.")
        self.assertEqual(items[2]["action"], {"kind": "job", "target": "j1"})
        self.assertEqual(items[3]["detail"],
                         "2 saved settings wait to take effect when the key restarts: A, B.")
        self.assertIn("supportStt: true", items[4]["detail"])

    def test_live_task_feed_is_limited_to_the_last_fifteen(self):
        for i in range(20):
            activity.record(self.d, "summary", total_ms=i)
        with mock.patch.object(system_stats, "collect_instant_metrics", return_value={}):
            status = status_api.build_status(self.d, "diy-key-1", "dev-1",
                                        {"fw_version": "2.2.8"})
        self.assertEqual(status_api.ACTIVITY_FEED_LIMIT, 15)
        self.assertEqual(len(status["activity"]["events"]), 15)

    def test_csrf_tokens(self):
        token = access._new_token()
        self.assertTrue(access._check_token(token))
        self.assertFalse(access._check_token("nope"))

    def test_csrf_eviction_drops_only_the_oldest(self):
        first = access._new_token()
        second = access._new_token()
        for _ in range(access.CSRF_MAX - 1):
            access._new_token()
        self.assertFalse(access._check_token(first))
        self.assertTrue(access._check_token(second))

    def test_ui_token_file_is_created_once(self):
        with mock.patch.dict(os.environ, {"DIYKEY_WEBUI_TOKEN": ""}):
            token = access.load_ui_token(self.d)
            self.assertEqual(access.load_ui_token(self.d), token)
        path = os.path.join(self.d, access.TOKEN_FILE)
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
        with mock.patch.dict(os.environ, {"DIYKEY_WEBUI_TOKEN": "from-env"}):
            self.assertEqual(access.load_ui_token(self.d), "from-env")

    def test_handler_needs_a_token(self):
        with self.assertRaises(ValueError):
            webui.make_handler(self.d, "h", "d", {}, "", ui_token="")


class TestHTTP(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name
        self.env_file = os.path.join(self.d, "diykey.env")
        self._old_env_file = os.environ.get("DIYKEY_ENV_FILE")
        os.environ["DIYKEY_ENV_FILE"] = self.env_file
        self.addCleanup(self._restore_env_file)
        page_path = os.path.join(_ROOT, "webui", "webui.html")
        with open(page_path, encoding="utf-8") as f:
            page = f.read()
        self.ui_token = "ui-secret"
        handler = webui.make_handler(self.d, "diy-key-1", "dev-1",
                                     {"fw_version": "2.2.6"}, page, ui_token=self.ui_token,
                                     extra_hosts=["diykey.lan"])
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _restore_env_file(self):
        if self._old_env_file is None:
            os.environ.pop("DIYKEY_ENV_FILE", None)
        else:
            os.environ["DIYKEY_ENV_FILE"] = self._old_env_file

    def _get(self, path, host=None):
        req = request.Request(self.base + path)
        if host:
            req.add_unredirected_header("Host", host)
        with request.urlopen(req, timeout=5) as r:
            return r.status, r.read()

    def _get_headers(self, path, headers):
        req = request.Request(self.base + path)
        for key, value in headers.items():
            req.add_header(key, value)
        with request.urlopen(req, timeout=5) as r:
            return r.status, r.read()

    def _csrf(self):
        _, page = self._get("/")
        return re.search(rb'name="csrf" content="([^"]+)"', page).group(1).decode()

    def _post(self, path, body, token, ui_token=None):
        req = request.Request(self.base + path, data=json.dumps(body).encode(), method="POST",
                              headers={"Content-Type": "application/json",
                                       "X-CSRF-Token": token,
                                       "X-UI-Token": self.ui_token if ui_token is None
                                       else ui_token})
        with request.urlopen(req, timeout=5) as r:
            return r.status, json.load(r)

    def test_page_save_and_status(self):
        status, page = self._get("/")
        self.assertEqual(status, 200)
        token = re.search(rb'name="csrf" content="([^"]+)"', page).group(1).decode()
        self.assertIn(b"diy-key", page)
        body = {
            "endpoint": "https://orch.example/api/v1/report",
            "report_key": "diyo_secret",
            "control_key": "",
            "interval": 20,
            "ca": "",
        }
        status, out = self._post("/api/config", body, token)
        self.assertEqual(status, 200)
        self.assertTrue(out["ok"])
        self.assertTrue(out["summary"]["report_key_set"])
        status, raw = self._get("/api/status")
        self.assertEqual(status, 200)
        status_json = json.loads(raw)
        self.assertEqual(status_json["orchestrator"]["endpoint"],
                         "https://orch.example/api/v1/report")
        self.assertNotIn("diyo_secret", raw.decode())

    def test_activity_filter_reads_the_whole_file(self):
        for _ in range(20):
            activity.record(self.d, "summary")
        activity.record(self.d, "enhanceImage", ok=False)
        for _ in range(20):
            activity.record(self.d, "summary")
        status, raw = self._get("/api/activity?caps=faces&limit=40")
        self.assertEqual(status, 200)
        self.assertEqual([e["kind"] for e in json.loads(raw)["events"]], ["enhanceImage"])
        events = json.loads(self._get("/api/activity?failed=1")[1])["events"]
        self.assertEqual([e["kind"] for e in events], ["enhanceImage"])
        self.assertEqual(len(json.loads(self._get("/api/activity?limit=500")[1])["events"]), 41)

    def _private_details(self):
        from diykey.ai.cloud import chatgpt_auth, consent
        from diykey.webui import cameras
        cameras.rename(self.d, "cam1", "Back garden")
        consent.update(self.d, {"other": {"url": "https://ai.example/v1", "model": "m"}})
        with open(os.path.join(self.d, chatgpt_auth.FILE_NAME), "w") as f:
            json.dump({"refresh_token": "r", "email": "someone@example.com"}, f)
        activity.record(self.d, "NL_PARSE", capability_name="search", detail="red car at the gate")
        activity.record(self.d, "recognizeKeyFrames", camera="cam1", detail="person")

    def test_status_without_the_token_leaves_out_private_details(self):
        self._private_details()
        for headers in ({}, {"X-UI-Token": "wrong"}):
            _, raw = self._get_headers("/api/status", headers)
            for text in (b"Back garden", b"someone@example.com", b"ai.example/v1", b"red car"):
                self.assertNotIn(text, raw)
            out = json.loads(raw)
            self.assertTrue(out["redacted"])
            self.assertEqual([c["id"] for c in out["cameras"]], ["cam1"])
            self.assertEqual(out["cameras"][0]["name"], "")
            self.assertTrue(out["cloud"]["chatgpt"]["signed_in"])
            self.assertTrue(out["cloud"]["other"]["connected"])
            events = out["activity"]["events"]
            self.assertEqual([e["detail"] for e in events], ["person", ""])
            _, raw = self._get_headers("/api/activity?caps=search", headers)
            self.assertNotIn(b"red car", raw)
            self.assertTrue(json.loads(raw)["redacted"])

    def test_feature_terminology_and_stylesheet_cleanup(self):
        modules = {m["id"]: m["name"] for m in env_schema.MODULES}
        self.assertEqual(modules["e5"], "Deep Analysis search")
        self.assertEqual(modules["vlm"], "AI Summary")
        for key in ("DIYKEY_MODELD_MODE", "DIYKEY_MODELD_URL", "DIYKEY_MODELD_TOKEN",
                    "DIYKEY_MODELD_FALLBACK", "DIYKEY_FACE_MODE", "DIYKEY_FACE_MODELD_URL",
                    "DIYKEY_FACE_MODELD_TOKEN", "DIYKEY_FACE_FALLBACK",
                    "DIYKEY_LPR_MODE", "DIYKEY_LPR_MODELD_URL",
                    "DIYKEY_LPR_MODELD_TOKEN", "DIYKEY_LPR_FALLBACK"):
            self.assertIn(key, env_schema.SETTINGS)
        with open(os.path.join(_ROOT, "webui", "webui.css")) as f:
            css = f.read()
        self.assertNotIn("--line-2", css)
        self.assertNotIn("--font-ui:ui-sans-serif", css)
        self.assertNotIn(".dev-gap{visibility:hidden}", css)
        self.assertIn("safe-area-inset-left", css)
        self.assertIn("safe-area-inset-right", css)

    def test_http_error_is_exported_and_imported_by_its_consumers(self):
        js = os.path.join(_ROOT, "webui", "js")
        with open(os.path.join(js, "http.js")) as f:
            self.assertRegex(f.read(), r"export class HttpError\b")
        for name in ("cloud.js", "model-files.js"):
            with open(os.path.join(js, name)) as f:
                self.assertRegex(
                    f.read(),
                    r'import \{[^}]*\bHttpError\b[^}]*\} from "\./http\.js";')

    def test_status_with_the_token_has_every_detail(self):
        self._private_details()
        headers = {"X-UI-Token": self.ui_token}
        out = json.loads(self._get_headers("/api/status", headers)[1])
        self.assertFalse(out["redacted"])
        self.assertEqual(out["cameras"][0]["name"], "Back garden")
        self.assertEqual(out["cloud"]["chatgpt"]["email"], "someone@example.com")
        self.assertEqual(out["cloud"]["other"]["url"], "https://ai.example/v1")
        self.assertEqual(out["activity"]["events"][1]["detail"], "red car at the gate")
        out = json.loads(self._get_headers("/api/activity?caps=search", headers)[1])
        self.assertEqual(out["events"][0]["detail"], "red car at the gate")

    def test_fonts_come_from_the_key(self):
        req = request.Request(self.base + "/fonts/Geist.woff2")
        with request.urlopen(req, timeout=5) as r:
            self.assertEqual(r.headers["Content-Type"], "font/woff2")
            self.assertEqual(r.read()[:4], b"wOF2")
        for bad in ("/fonts/OFL-Geist.txt", "/fonts/../webui.py", "/fonts/%2e%2e/webui.py"):
            with self.assertRaises(request.HTTPError) as ctx:
                self._get(bad)
            self.assertEqual(ctx.exception.code, 404, bad)
        with request.urlopen(self.base + "/", timeout=5) as r:
            self.assertIn("font-src 'self'", r.headers["Content-Security-Policy"])
            # The script is a file of its own, so no inline script is allowed.
            self.assertIn("script-src 'self';", r.headers["Content-Security-Policy"])
        with request.urlopen(self.base + "/js/main.js", timeout=5) as r:
            self.assertTrue(r.headers["Content-Type"].startswith("text/javascript"))

    def test_post_requires_the_access_token(self):
        token = self._csrf()
        for bad in ("", "wrong"):
            with self.assertRaises(request.HTTPError) as ctx:
                self._post("/api/config/clear", {}, token, ui_token=bad)
            self.assertEqual(ctx.exception.code, 401)
        status, _ = self._post("/api/config/clear", {}, token)
        self.assertEqual(status, 200)

    def test_unlock_checks_the_token_and_changes_nothing(self):
        token = self._csrf()
        with self.assertRaises(request.HTTPError) as ctx:
            self._post("/api/unlock", {}, token, ui_token="wrong")
        self.assertEqual(ctx.exception.code, 401)
        before = sorted(os.listdir(self.d))
        status, out = self._post("/api/unlock", {}, token)
        self.assertEqual((status, out), (200, {"ok": True}))
        self.assertEqual(sorted(os.listdir(self.d)), before)

    def test_rebinding_host_is_refused(self):
        with self.assertRaises(request.HTTPError) as ctx:
            self._get("/api/status", host="attacker.example:8091")
        self.assertEqual(ctx.exception.code, 421)
        for host in ("127.0.0.1:8091", "localhost", "[::1]:8091", "192.0.2.155",
                     "diykey.lan:8091"):
            status, _ = self._get("/api/status", host=host)
            self.assertEqual(status, 200, host)

    def test_post_requires_csrf(self):
        req = request.Request(self.base + "/api/config/clear", data=b"", method="POST")
        with self.assertRaises(request.HTTPError) as ctx:
            request.urlopen(req, timeout=5)
        self.assertEqual(ctx.exception.code, 403)

    def test_env_write_and_secret_masking(self):
        with open(self.env_file, "w") as f:
            f.write("DIYKEY_FACE=1\nDIYKEY_STT_API_KEY=sk-old\n")
        token = self._csrf()
        status, out = self._post("/api/env", {"values": {
            "DIYKEY_FACE": "0",
            "DIYKEY_FACE_MIN_PX": "80",
            "DIYKEY_STT_API_KEY": "sk-new",
        }}, token)
        self.assertEqual(status, 200)
        self.assertIn("DIYKEY_FACE", out["changed"])
        values, _ = envfile.read(self.env_file)
        self.assertEqual(values["DIYKEY_FACE"], "0")
        self.assertEqual(values["DIYKEY_FACE_MIN_PX"], "80")
        self.assertEqual(values["DIYKEY_STT_API_KEY"], "sk-new")

        _, raw = self._get("/api/status")
        self.assertNotIn(b"sk-new", raw)
        self.assertNotIn(b"sk-old", raw)
        status_json = json.loads(raw)
        face = next(m for m in status_json["modules"] if m["id"] == "face")
        self.assertFalse(face["on"])
        px = next(x for x in face["settings"] if x["key"] == "DIYKEY_FACE_MIN_PX")
        self.assertEqual(px["value"], "80")
        stt = next(m for m in status_json["modules"] if m["id"] == "stt")
        key = next(x for x in stt["settings"] if x["key"] == "DIYKEY_STT_API_KEY")
        self.assertTrue(key["set"])
        self.assertEqual(key["value"], "")

    def test_blank_secret_keeps_the_stored_value(self):
        with open(self.env_file, "w") as f:
            f.write("DIYKEY_STT_API_KEY=sk-old\n")
        token = self._csrf()
        status, _ = self._post("/api/env", {"values": {
            "DIYKEY_STT_API_KEY": "",
            "DIYKEY_FACE": "0",
        }}, token)
        self.assertEqual(status, 200)
        values, _ = envfile.read(self.env_file)
        self.assertEqual(values["DIYKEY_STT_API_KEY"], "sk-old")

    def test_env_write_is_refused_when_the_file_is_not_writable(self):
        token = self._csrf()
        with mock.patch.object(webui.targets, "detect", return_value={
                "env_writable": False, "note": "not mounted", "env_file": self.env_file}):
            with self.assertRaises(request.HTTPError) as ctx:
                self._post("/api/env", {"values": {"DIYKEY_FACE": "0"}}, token)
        self.assertEqual(ctx.exception.code, 409)

    def test_env_preview_writes_nothing_and_needs_no_access_token(self):
        with open(self.env_file, "w") as f:
            f.write("DIYKEY_FACE=1\n")
        token = self._csrf()
        with mock.patch.object(webui.targets, "detect", return_value={
                "env_writable": False, "note": "not mounted", "env_file": self.env_file}):
            status, out = self._post("/api/env/preview", {"values": {
                "DIYKEY_FACE": "0", "DIYKEY_STT_API_KEY": ""}}, token, ui_token="")
        self.assertEqual(status, 200)
        self.assertEqual(out["lines"], [{"key": "DIYKEY_FACE", "value": "0", "secret": False}])
        self.assertIn("Turns off Faces.", out["effects"])
        with open(self.env_file) as f:
            self.assertEqual(f.read(), "DIYKEY_FACE=1\n")
        with self.assertRaises(request.HTTPError) as ctx:
            self._post("/api/env/preview", {"values": {}}, "stale", ui_token="")
        self.assertEqual(ctx.exception.code, 403)

    def test_status_offers_device_choices(self):
        status, raw = self._get("/api/status")
        body = json.loads(raw)
        self.assertIn("cpu", body["hardware"])
        rows = {m["id"]: m for m in body["modules"]}
        self.assertIn("DIYKEY_REID_DEVICE", rows["reid"]["device"]["keys"])
        self.assertTrue(rows["reid"]["device"]["choices"][0]["available"])

    def test_env_unknown_key_is_rejected(self):
        token = self._csrf()
        with self.assertRaises(request.HTTPError) as ctx:
            self._post("/api/env", {"values": {"DIYKEY_NOPE": "1"}}, token)
        self.assertEqual(ctx.exception.code, 400)

    def test_env_restart_is_requested(self):
        token = self._csrf()
        with mock.patch.object(webui.targets, "restart",
                               return_value={"ok": True, "scheduled": True,
                                             "message": "restarting"}) as restart:
            status, out = self._post("/api/env", {
                "values": {"DIYKEY_FACE": "0"}, "restart": True}, token)
        self.assertEqual(status, 200)
        self.assertEqual(out["restart"]["message"], "restarting")
        restart.assert_called_once()

    def test_logs_need_the_access_token(self):
        with mock.patch.object(webui.targets.services, "logs",
                               return_value={"ok": True, "text": "hello", "source": "x"}):
            with self.assertRaises(request.HTTPError) as ctx:
                self._get("/api/logs?name=core")
            self.assertEqual(ctx.exception.code, 401)
            status, raw = self._get_headers("/api/logs?name=core",
                                            {"X-UI-Token": self.ui_token})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["text"], "hello")

    def test_logs_route(self):
        headers = {"X-UI-Token": self.ui_token}
        with self.assertRaises(request.HTTPError) as ctx:
            self._get_headers("/api/logs?name=bogus", headers)
        self.assertEqual(ctx.exception.code, 400)
        refused = {"ok": False, "text": "", "source": "",
                   "error": "Docker keeps the database's log; the key can't read it",
                   "hint": "docker compose logs -f postgres"}
        with mock.patch.object(webui.targets.services, "logs", return_value=refused) as logs:
            with self.assertRaises(request.HTTPError) as ctx:
                self._get_headers("/api/logs?name=database&lines=50", headers)
        self.assertEqual(ctx.exception.code, 409)
        self.assertEqual(json.load(ctx.exception)["hint"], "docker compose logs -f postgres")
        self.assertEqual(logs.call_args[0][1:3], ("database", 50))

    def test_restart_a_model_server(self):
        token = self._csrf()
        with self.assertRaises(request.HTTPError) as ctx:
            self._post("/api/restart", {"service": "postgres"}, token)
        self.assertEqual(ctx.exception.code, 400)
        refused = {"ok": False, "scheduled": False, "error": "The key has no Docker socket",
                   "hint": "docker compose restart vlm", "message": "x"}
        with mock.patch.object(webui.targets, "restart", return_value=refused) as restart:
            with self.assertRaises(request.HTTPError) as ctx:
                self._post("/api/restart", {"service": "vlm"}, token)
        self.assertEqual(ctx.exception.code, 409)
        self.assertEqual(json.load(ctx.exception), {
            "ok": False, "error": "The key has no Docker socket",
            "hint": "docker compose restart vlm"})
        self.assertEqual(restart.call_args.kwargs["service"], "vlm")

    def test_restart_endpoint(self):
        token = self._csrf()
        with mock.patch.object(webui.targets, "restart",
                               return_value={"ok": True, "scheduled": True,
                                             "message": "restarting"}) as restart:
            status, out = self._post("/api/restart", {}, token)
        self.assertEqual(status, 200)
        self.assertTrue(out["restart"]["ok"])
        restart.assert_called_once()


if __name__ == "__main__":
    unittest.main()
