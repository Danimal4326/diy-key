# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for the diy-key local web UI."""
import json
import os
import re
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
from unittest import mock
from urllib import request

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _path in (_ROOT, os.path.join(_ROOT, "stage3_wss"),
              os.path.join(_ROOT, "stage6_orchestrator"),
              os.path.join(_ROOT, "stage7_webui")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import activity  # noqa: E402
import envfile  # noqa: E402
import settings  # noqa: E402
import webui  # noqa: E402

for _key in [k for k in os.environ if k.startswith("DIY_ORCHESTRATOR_")]:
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
                "models": ["second_verifier_mlabel"],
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
        with mock.patch.object(webui.system_stats, "collect_instant_metrics", return_value=metrics):
            status = webui.build_status(self.d, "diy-key-1", "dev-1", {"fw_version": "2.2.6"})
        self.assertEqual(status["instance"]["hostname"], "diy-key-1")
        self.assertTrue(status["instance"]["adopted"])
        self.assertEqual(status["instance"]["firmware"], "2.2.6")
        self.assertEqual(status["queues"]["all"]["running"], 1)
        self.assertEqual(status["models"], ["second_verifier_mlabel"])
        self.assertTrue(status["orchestrator"]["report_key_set"])
        self.assertTrue(status["orchestrator"]["control_key_set"])
        blob = json.dumps(status)
        self.assertNotIn("diyo_secret", blob)
        self.assertNotIn("diyo_control", blob)

    def test_status_has_the_new_sections(self):
        env_file = os.path.join(self.d, "diykey.env")
        with open(env_file, "w") as f:
            f.write("DIYKEY_FACE=1\nDIYKEY_RAM_MODEL=/models/detector.onnx\n")
        with mock.patch.object(webui.system_stats, "collect_instant_metrics", return_value={}):
            status = webui.build_status(self.d, "diy-key-1", "dev-1", {"fw_version": "2.2.6"},
                                        environ={"DIYKEY_ENV_FILE": env_file},
                                        platform="linux")
        self.assertEqual(status["target"]["env_file"], env_file)
        self.assertEqual(len(status["modules"]), 12)
        self.assertIn("system", status)
        self.assertIn("services", status)
        self.assertIn("activity", status)
        self.assertIsInstance(status["activity"]["counters"], list)
        self.assertGreaterEqual(status["target"]["pending"], 2)
        tags = next(m for m in status["modules"] if m["id"] == "tags")
        self.assertTrue(tags["on"])
        self.assertTrue(tags["ready"])

    def test_database_setting_reaches_the_services_view(self):
        env_file = os.path.join(self.d, "diykey.env")
        with open(env_file, "w") as f:
            f.write("DIYKEY_PG=0\n")
        with mock.patch.object(webui.system_stats, "collect_instant_metrics", return_value={}):
            status = webui.build_status(self.d, "diy-key-1", "dev-1",
                                        {"fw_version": "2.2.8"},
                                        environ={"DIYKEY_ENV_FILE": env_file},
                                        platform="linux")
        db = next(s for s in status["services"] if s["id"] == "database")
        self.assertEqual(db["state"], "off")

    def test_counters_are_numbers_when_events_exist(self):
        activity.record(self.d, "recognizeKeyFrames", camera="cam1", total_ms=100,
                        stages={"tags": 80})
        activity.record(self.d, "summary", ok=False, total_ms=50)
        with mock.patch.object(webui.system_stats, "collect_instant_metrics", return_value={}):
            status = webui.build_status(self.d, "diy-key-1", "dev-1",
                                        {"fw_version": "2.2.8"})
        rows = {row["id"]: row for row in status["activity"]["counters"]}
        self.assertEqual(rows["tags"]["count"], 1)
        self.assertEqual(rows["tags"]["failed"], 0)
        self.assertEqual(rows["describe"]["count"], 0)
        self.assertEqual(rows["describe"]["failed"], 1)
        self.assertIsInstance(rows["tags"]["count"], int)

    def test_live_task_feed_is_limited_to_the_last_fifteen(self):
        for i in range(20):
            activity.record(self.d, "summary", total_ms=i)
        with mock.patch.object(webui.system_stats, "collect_instant_metrics", return_value={}):
            status = webui.build_status(self.d, "diy-key-1", "dev-1",
                                        {"fw_version": "2.2.8"})
        self.assertEqual(webui.ACTIVITY_FEED_LIMIT, 15)
        self.assertEqual(len(status["activity"]["events"]), 15)

    def test_csrf_tokens(self):
        token = webui._new_token()
        self.assertTrue(webui._check_token(token))
        self.assertFalse(webui._check_token("nope"))

    def test_csrf_eviction_drops_only_the_oldest(self):
        first = webui._new_token()
        second = webui._new_token()
        for _ in range(webui.CSRF_MAX - 1):
            webui._new_token()
        self.assertFalse(webui._check_token(first))
        self.assertTrue(webui._check_token(second))

    def test_ui_token_file_is_created_once(self):
        with mock.patch.dict(os.environ, {"DIYKEY_WEBUI_TOKEN": ""}):
            token = webui.load_ui_token(self.d)
            self.assertEqual(webui.load_ui_token(self.d), token)
        path = os.path.join(self.d, webui.TOKEN_FILE)
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
        with mock.patch.dict(os.environ, {"DIYKEY_WEBUI_TOKEN": "from-env"}):
            self.assertEqual(webui.load_ui_token(self.d), "from-env")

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
        page_path = os.path.join(_ROOT, "stage7_webui", "webui.html")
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

    def test_post_requires_the_access_token(self):
        token = self._csrf()
        for bad in ("", "wrong"):
            with self.assertRaises(request.HTTPError) as ctx:
                self._post("/api/config/clear", {}, token, ui_token=bad)
            self.assertEqual(ctx.exception.code, 401)
        status, _ = self._post("/api/config/clear", {}, token)
        self.assertEqual(status, 200)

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
        with mock.patch.object(webui.targets, "logs",
                               return_value={"ok": True, "text": "hello", "source": "x"}):
            with self.assertRaises(request.HTTPError) as ctx:
                self._get("/api/logs?name=core")
            self.assertEqual(ctx.exception.code, 401)
            status, raw = self._get_headers("/api/logs?name=core",
                                            {"X-UI-Token": self.ui_token})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["text"], "hello")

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
