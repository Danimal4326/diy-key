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

    def test_csrf_tokens(self):
        token = webui._new_token()
        self.assertTrue(webui._check_token(token))
        self.assertFalse(webui._check_token("nope"))


class TestHTTP(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name
        page_path = os.path.join(_ROOT, "stage7_webui", "webui.html")
        with open(page_path, encoding="utf-8") as f:
            page = f.read()
        handler = webui.make_handler(self.d, "diy-key-1", "dev-1",
                                     {"fw_version": "2.2.6"}, page)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _get(self, path):
        with request.urlopen(self.base + path, timeout=5) as r:
            return r.status, r.read()

    def _post(self, path, body, token):
        req = request.Request(self.base + path, data=json.dumps(body).encode(), method="POST",
                              headers={"Content-Type": "application/json",
                                       "X-CSRF-Token": token})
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

    def test_post_requires_csrf(self):
        req = request.Request(self.base + "/api/config/clear", data=b"", method="POST")
        with self.assertRaises(request.HTTPError) as ctx:
            request.urlopen(req, timeout=5)
        self.assertEqual(ctx.exception.code, 403)


if __name__ == "__main__":
    unittest.main()
