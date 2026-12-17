# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for the diy-key orchestrator reporter, payload and control loop."""
import io
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock
from urllib import error


from diykey.orchestrator import client
from diykey import targets
from diykey.orchestrator import control
from diykey.orchestrator import payload

for _key in [k for k in os.environ if k.startswith(("DIYKEY_ORCHESTRATOR_", "DIYKEY_ORCHESTRATOR_"))]:
    os.environ.pop(_key, None)


def runtime(now, connected=True, dropped=0):
    return {
        "written_at": now.isoformat().replace("+00:00", "Z"),
        "connected": connected,
        "console_host": "console.example",
        "ai_mode": "standard",
        "queues": {
            "all": {"queued": 2, "running": 1, "dropped": dropped},
            "ram": {"queued": 2, "running": 1, "dropped": 0},
        },
        "models": ["yolov9_s"],
    }


def metrics():
    return {
        "cpu": {"load": 33.3, "temperature": 61.2},
        "gpu": {"load": 12.0, "temperature": 58.0},
        "npu": {"load": None, "temperature": None},
        "ram": {"totalKilobytes": 1600000, "usedFraction": 0.5},
        "storage": {"totalBytes": 64000000000, "usedBytes": 21000000000},
    }


def identity():
    return {"id": "dev-1", "name": "diy-key-1", "address": "192.0.2.10", "version": "2.2.8"}


class TestPayload(unittest.TestCase):
    def setUp(self):
        self.now = datetime.now(timezone.utc)

    def build(self, rt=None, adopted=True, caps=("host.reboot",), outage=None):
        return payload.build_report(
            runtime=rt, metrics=metrics(), identity=identity(), adopted=adopted,
            console_host="console.example", capabilities=list(caps),
            started_epoch=self.now.timestamp() - 60, now=self.now, outage=outage)

    def test_ok_report(self):
        report = self.build(runtime(self.now))
        self.assertEqual(report["schema"], "diy.info/v1")
        self.assertEqual(report["kind"], "diy-key")
        self.assertEqual(report["instance"]["model"], "UP-AI-KEY")
        self.assertEqual(report["instance"]["health"], "ok")
        self.assertAlmostEqual(report["instance"]["uptime_seconds"], 60, delta=2)
        self.assertEqual(report["capabilities"], ["host.reboot"])
        keys = {m["key"]: m for m in report["metrics"]}
        for key in ("cpu.percent", "gpu.percent", "mem.used_bytes", "mem.total_bytes",
                    "temp.celsius", "storage.used_bytes", "storage.total_bytes",
                    "queue.running", "queue.queued", "queue.dropped",
                    "tasks.completed", "tasks.failed", "tasks.dropped"):
            self.assertIn(key, keys)
        self.assertNotIn("npu.percent", keys)
        self.assertEqual(keys["queue.running"]["value"], 1)
        self.assertEqual(keys["queue.queued"]["value"], 2)
        self.assertEqual(keys["tasks.completed"]["value"], 0)
        self.assertEqual(keys["tasks.failed"]["value"], 0)
        self.assertEqual(keys["tasks.dropped"]["value"], 0)
        self.assertEqual(keys["tasks.completed"]["label"], "Tasks completed (since start)")
        entities = {e["kind"]: e for e in report["entities"]}
        self.assertIn("queue", entities)
        self.assertEqual(
            {e["id"] for e in report["entities"] if e["kind"] == "queue"},
            {"queue-all", "queue-ram"})
        self.assertEqual(
            {e["id"] for e in report["entities"] if e["kind"] == "model"},
            {"model-yolov9_s"})

    def test_outage_summary_is_included(self):
        outage = {"start": "2026-12-04T06:00:00Z", "end": "2026-12-04T10:00:00Z",
                  "failures": 12, "last_error": "connection refused", "restarted": True}
        report = self.build(runtime(self.now), outage=outage)
        self.assertEqual(report["outage"], outage)

    def test_missing_runtime_is_error_when_not_adopted(self):
        report = self.build(rt=None, adopted=False)
        self.assertEqual(report["instance"]["health"], "error")
        self.assertEqual(report["entities"], [])
        states = {s["key"]: s for s in report["states"]}
        self.assertEqual(states["runtime"]["value"], "missing")

    def test_adopted_but_disconnected_is_degraded(self):
        report = self.build(runtime(self.now, connected=False))
        self.assertEqual(report["instance"]["health"], "degraded")
        states = {s["key"]: s for s in report["states"]}
        self.assertEqual(states["console"]["severity"], "warn")

    def test_stale_runtime_is_degraded(self):
        old = self.now - timedelta(seconds=60)
        report = self.build(runtime(old))
        self.assertEqual(report["instance"]["health"], "degraded")
        states = {s["key"]: s for s in report["states"]}
        self.assertEqual(states["runtime"]["value"], "stale")
        self.assertEqual([e for e in report["entities"] if e["kind"] == "queue"], [])
        self.assertNotIn("queue.running", {m["key"] for m in report["metrics"]})

    def test_task_counters_and_group_metrics(self):
        rt = runtime(self.now, dropped=4)
        rt["queues"]["all"].update(completed=12, failed=3)
        rt["queues"]["ram"].update(completed=5, failed=1)
        rt["queues"]["stt"] = {"queued": 0, "running": 0, "dropped": 0,
                               "completed": 2, "failed": 0}
        report = self.build(rt)
        keys = {m["key"]: m for m in report["metrics"]}
        self.assertEqual(keys["tasks.completed"]["value"], 12)
        self.assertEqual(keys["tasks.failed"]["value"], 3)
        self.assertEqual(keys["tasks.dropped"]["value"], 4)
        self.assertEqual(keys["tasks.ram.completed"]["value"], 5)
        self.assertEqual(keys["tasks.ram.failed"]["value"], 1)
        self.assertEqual(keys["tasks.ram.completed"]["label"], "RAM tasks completed")
        self.assertEqual(keys["tasks.ram.failed"]["label"], "RAM tasks failed")
        self.assertEqual(keys["tasks.stt.completed"]["value"], 2)
        self.assertEqual(keys["tasks.stt.completed"]["label"], "STT tasks completed")
        # The existing queue metrics and entities are still present.
        self.assertEqual(keys["queue.running"]["value"], 1)
        self.assertEqual(keys["queue.queued"]["value"], 2)
        self.assertEqual(keys["queue.dropped"]["value"], 4)
        self.assertIn("queue-all", {e["id"] for e in report["entities"]})

    def test_dropped_work_is_degraded(self):
        report = self.build(runtime(self.now, dropped=2))
        self.assertEqual(report["instance"]["health"], "degraded")

    def test_queue_totals_fall_back_to_groups(self):
        totals = payload.queue_totals({
            "ram": {"queued": 2, "running": 1},
            "face": {"queued": 1, "running": 0, "dropped": 3},
        })
        self.assertEqual(totals, {"queued": 3, "running": 1, "dropped": 3})


class TestClientConfig(unittest.TestCase):
    def test_old_setting_names_still_work(self):
        env = {"DIY_ORCHESTRATOR_INTERVAL": "45", "DIYKEY_ORCHESTRATOR_CA": "/new.pem",
               "DIY_ORCHESTRATOR_CA": "/old.pem"}
        self.assertEqual(client.env_setting("INTERVAL", env), "45")
        self.assertEqual(client.env_setting("CA", env), "/new.pem")
        self.assertIsNone(client.env_setting("KEY", env))

    def test_commands_url_from_report(self):
        url = client.commands_url("https://orch.example/api/v1/report", None)
        self.assertEqual(url, "https://orch.example/api/v1/commands")

    def test_explicit_commands_url_wins(self):
        self.assertEqual(
            client.commands_url("https://orch.example/api/v1/report",
                                "https://orch.example/custom/commands"),
            "https://orch.example/custom/commands")

    def test_both_keys_required(self):
        with mock.patch.dict(os.environ, {
                "DIYKEY_ORCHESTRATOR_ENDPOINT": "https://orch.example/api/v1/report",
                "DIYKEY_ORCHESTRATOR_KEY": ""}):
            with self.assertRaises(ValueError):
                client.report_config_from_env()

    def test_disabled_when_neither_set(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(client.report_config_from_env())

    def test_url_rejects_credentials_and_queries(self):
        with self.assertRaises(ValueError):
            client.validate_url("https://" + "u:p" + "@orch.example/api/v1/report")
        with self.assertRaises(ValueError):
            client.validate_url("https://orch.example/api/v1/report?x=1")

    def test_http_allowed_on_loopback_and_private_hosts(self):
        with mock.patch.dict(os.environ, {"DIYKEY_ORCHESTRATOR_ALLOW_HTTP": ""}):
            for url in (
                "http://127.0.0.1:8080/api/v1/report",
                "http://[::1]:8080/api/v1/report",
                "http://localhost:8080/api/v1/report",
                "http://10.0.0.5:8080/api/v1/report",
                "http://172.16.4.2:8080/api/v1/report",
                "http://192.168.1.20:8080/api/v1/report",
                "http://100.64.1.2:8080/api/v1/report",
                "http://[fd00::1]:8080/api/v1/report",
            ):
                client.validate_url(url)

    def test_http_rejected_on_public_and_link_local_hosts(self):
        with mock.patch.dict(os.environ, {"DIYKEY_ORCHESTRATOR_ALLOW_HTTP": ""}):
            for url in (
                "http://8.8.8.8:8080/api/v1/report",
                "http://192.0.2.10:8080/api/v1/report",
                "http://169.254.10.5:8080/api/v1/report",
                "http://orchestrator.lan:8080/api/v1/report",
                "http://diy-orchestrator:8080/api/v1/report",
                "http://orchestrator.example.com/api/v1/report",
            ):
                with self.assertRaises(ValueError):
                    client.validate_url(url)

    def test_http_override_allows_public_hosts(self):
        with mock.patch.dict(os.environ, {"DIYKEY_ORCHESTRATOR_ALLOW_HTTP": "1"}):
            client.validate_url("http://8.8.8.8:8080/api/v1/report")
            client.validate_url("http://orchestrator.example.com/api/v1/report")

    def test_control_key_must_look_like_a_key(self):
        with mock.patch.dict(os.environ, {"DIYKEY_ORCHESTRATOR_CONTROL_KEY": "nope"}):
            with self.assertRaises(ValueError):
                client.control_key_from_env()

    def test_interval_validation(self):
        with mock.patch.dict(os.environ, {
                "DIYKEY_ORCHESTRATOR_ENDPOINT": "https://orch.example/api/v1/report",
                "DIYKEY_ORCHESTRATOR_KEY": "diyo_x",
                "DIYKEY_ORCHESTRATOR_INTERVAL": "0"}):
            with self.assertRaises(ValueError):
                client.report_config_from_env()


class FakeResponse:
    def __init__(self, status=200, body=b"{}", headers=None):
        self.status = status
        self._body = body
        self.headers = headers or {}

    def read(self, _n=-1):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class TestClientRequests(unittest.TestCase):
    def test_post_report_headers_and_body(self):
        seen = {}

        def fake(req, timeout, context):
            seen["url"] = req.full_url
            seen["auth"] = req.get_header("Authorization")
            seen["type"] = req.get_header("Content-type")
            seen["body"] = json.loads(req.data)
            return FakeResponse(202, b'{"accepted":true}')

        cfg = {"endpoint": "https://orch.example/api/v1/report", "key": "diyo_x",
               "interval": 30, "ca": None}
        client.post_report(cfg, {"a": 1}, urlopen=fake)
        self.assertEqual(seen["url"], "https://orch.example/api/v1/report")
        self.assertEqual(seen["auth"], "Bearer diyo_x")
        self.assertEqual(seen["type"], "application/json")
        self.assertEqual(seen["body"], {"a": 1})

    def test_401_is_auth_error(self):
        def fake(req, timeout, context):
            raise error.HTTPError(req.full_url, 401, "unauthorized", {}, io.BytesIO(b"{}"))

        with self.assertRaises(client.Unauthorized):
            client.post_report({"endpoint": "https://o/api/v1/report", "key": "k",
                                "interval": 30, "ca": None}, {}, urlopen=fake)

    def test_204_command_is_none(self):
        def fake(req, timeout, context):
            return FakeResponse(204, b"")

        self.assertIsNone(client.get_command("https://o/api/v1/commands", "k", urlopen=fake))

    def test_result_url_encodes_command_id(self):
        seen = {}

        def fake(req, timeout, context):
            seen["url"] = req.full_url
            seen["body"] = json.loads(req.data)
            return FakeResponse(200, b"{}")

        client.post_result("https://o/api/v1/commands", "k", "cmd/1", "succeeded",
                           {"reboot_scheduled": True}, urlopen=fake)
        self.assertTrue(seen["url"].endswith("/commands/cmd%2F1/result"))
        self.assertEqual(seen["body"]["status"], "succeeded")


class TestClientHardening(unittest.TestCase):
    def test_redirect_is_not_followed_with_the_key(self):
        from urllib import request as urequest
        handler = client._NoRedirect()
        req = urequest.Request("https://o.example/api/v1/report", data=b"{}",
                               headers={"Authorization": "Bearer diyo_x"})
        self.assertIsNone(handler.redirect_request(req, None, 302, "Found", {},
                                                   "http://evil.example/"))

        def fake(req, timeout, context):
            raise error.HTTPError(req.full_url, 302, "Found",
                                  {"Location": "http://evil.example/"}, io.BytesIO(b""))

        with self.assertRaises(client.OrchestratorError) as ctx:
            client.post_report({"endpoint": "https://o/api/v1/report", "key": "k"}, {},
                               urlopen=fake)
        self.assertEqual(ctx.exception.status, 302)

    def test_retry_after_is_capped(self):
        def fake(req, timeout, context):
            raise error.HTTPError(req.full_url, 429, "slow down",
                                  {"Retry-After": "999999"}, io.BytesIO(b""))

        with self.assertRaises(client.RateLimited) as ctx:
            client.post_report({"endpoint": "https://o/api/v1/report", "key": "k"}, {},
                               urlopen=fake)
        self.assertEqual(ctx.exception.retry_after, client.MAX_RETRY_AFTER)

    def test_post_report_returns_the_status(self):
        code = client.post_report({"endpoint": "https://o/api/v1/report", "key": "k"}, {},
                                  urlopen=lambda req, timeout, context: FakeResponse(200))
        self.assertEqual(code, 200)

    def test_non_object_command_is_invalid(self):
        for body in (b"[1]", b'"x"', b'{"command": [1]}'):
            with self.assertRaises(client.Invalid):
                client.get_command("https://o/api/v1/commands", "k",
                                   urlopen=lambda req, timeout, context, b=body:
                                   FakeResponse(200, b))

    def test_wrapped_and_bare_commands(self):
        for body in (b'{"command": {"id": "1", "action": "host.reboot"}}',
                     b'{"id": "1", "action": "host.reboot"}'):
            cmd = client.get_command("https://o/api/v1/commands", "k",
                                     urlopen=lambda req, timeout, context, b=body:
                                     FakeResponse(200, b))
            self.assertEqual(cmd["id"], "1")
        self.assertIsNone(client.get_command(
            "https://o/api/v1/commands", "k",
            urlopen=lambda req, timeout, context: FakeResponse(200, b'{"command": null}')))


class TestRunner(unittest.TestCase):
    def test_reboot_once_and_duplicate_result(self):
        calls = []
        posts = []

        def reboot():
            calls.append("reboot")

        def post(cid, status, result=None, error_text=None):
            posts.append((cid, status, result))

        runner = control.Runner(reboot=reboot)
        cmd = {"id": "cmd-1", "action": "host.reboot"}
        runner.handle(cmd, post)
        runner.handle(cmd, post)
        self.assertEqual(calls, ["reboot"])
        self.assertEqual([p[1] for p in posts], ["succeeded", "succeeded"])
        self.assertTrue(posts[1][2]["duplicate"])

    def test_result_is_posted_before_reboot(self):
        order = []
        runner = control.Runner(reboot=lambda: order.append("reboot"))
        runner.handle({"id": "cmd-1", "action": "host.reboot"},
                      lambda *a, **k: order.append("post"))
        self.assertEqual(order, ["post", "reboot"])

    def test_unknown_action_fails_without_reboot(self):
        calls = []
        posts = []
        runner = control.Runner(reboot=lambda: calls.append("reboot"))
        runner.handle({"id": "cmd-2", "action": "exec"},
                      lambda cid, status, result=None, error_text=None:
                      posts.append((cid, status, error_text)))
        self.assertEqual(calls, [])
        self.assertEqual(posts[0][1], "failed")
        self.assertIn("unsupported_action", posts[0][2])

    def test_rejected_redelivery_posts_the_failure_again(self):
        posts = []
        runner = control.Runner(reboot=lambda: None)
        post = lambda cid, status, result=None, error_text=None: posts.append(status)  # noqa: E731
        runner.handle({"id": "cmd-2", "action": "exec"}, post)
        runner.handle({"id": "cmd-2", "action": "exec"}, post)
        self.assertEqual(posts, ["failed", "failed"])

    def test_seen_survives_a_restart(self):
        with tempfile.TemporaryDirectory() as d:
            calls = []
            cmd = {"id": "cmd-1", "action": "host.reboot"}

            def failing_post(*_a, **_k):
                raise OSError("network down")

            control.Runner(state_dir=d, reboot=lambda: calls.append("reboot")).handle(
                cmd, failing_post)
            posts = []
            control.Runner(state_dir=d, reboot=lambda: calls.append("reboot")).handle(
                cmd, lambda cid, status, result=None, error_text=None:
                posts.append(result))
            self.assertEqual(calls, ["reboot"])
            self.assertTrue(posts[0]["duplicate"])
            self.assertEqual(os.stat(os.path.join(d, control.SEEN_FILE)).st_mode & 0o777,
                             0o600)

    def test_capabilities_is_defined_for_reports(self):
        self.assertEqual(control.CAPABILITIES, [
            "host.reboot", "settings.get", "settings.set", "settings.restart",
            "settings.set_interval",
        ])

    def test_set_interval_updates_saved_config(self):
        from diykey.orchestrator import settings
        with tempfile.TemporaryDirectory() as d:
            _, err = settings.save(
                d, endpoint="https://orch.example/api/v1/report", report_key="diyo_a",
                control_key="diyo_b", interval=30, ca="")
            self.assertEqual(err, "")
            posts = []
            control.Runner(state_dir=d).handle(
                {"id": "int-1", "action": "settings.set_interval",
                 "params": {"seconds": 15}},
                lambda cid, status, result=None, error_text=None:
                posts.append((status, result, error_text)))
            self.assertEqual(posts[0][0], "succeeded", posts)
            self.assertEqual(posts[0][1]["interval"], 15)
            cfg, err = settings.load(d)
            self.assertEqual(err, "")
            self.assertEqual(cfg["interval"], 15)
            self.assertEqual(cfg["command_wait"], 25)

    def test_failed_state_write_does_not_look_scheduled(self):
        with tempfile.TemporaryDirectory() as d:
            calls, posts = [], []
            runner = control.Runner(state_dir=d, reboot=lambda: calls.append("reboot"))
            cmd = {"id": "cmd-1", "action": "host.reboot"}
            post = lambda cid, status, result=None, error_text=None: posts.append(status)  # noqa: E731
            with mock.patch.object(control.config, "atomic_write_json",
                                   side_effect=[OSError("read-only"), None]):
                runner.handle(cmd, post)
                runner.handle(cmd, post)
            self.assertEqual(calls, ["reboot"])
            self.assertEqual(posts, ["failed", "succeeded"])

    def test_corrupt_seen_file_refuses_the_reboot(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, control.SEEN_FILE), "w") as f:
                f.write("{not json")
            calls, posts = [], []
            runner = control.Runner(state_dir=d, reboot=lambda: calls.append("reboot"))
            runner.handle({"id": "cmd-1", "action": "host.reboot"},
                          lambda cid, status, result=None, error_text=None:
                          posts.append((status, error_text)))
            self.assertEqual(calls, [])
            self.assertEqual(posts[0][0], "failed")
            self.assertIn("state_unreadable", posts[0][1])

    def test_rejected_command_posts_failure_when_state_is_unwritable(self):
        with tempfile.TemporaryDirectory() as d:
            calls, posts = [], []
            runner = control.Runner(state_dir=d, reboot=lambda: calls.append("reboot"))
            with mock.patch.object(control.config, "atomic_write_json",
                                   side_effect=OSError("read-only")):
                runner.handle({"id": "cmd-2", "action": "exec"},
                              lambda cid, status, result=None, error_text=None:
                              posts.append((status, error_text)))
            self.assertEqual(calls, [])
            self.assertEqual(posts[0][0], "failed")
            self.assertIn("unsupported_action", posts[0][1])

    def test_unwritable_state_refuses_the_reboot(self):
        with tempfile.TemporaryDirectory() as d:
            calls, posts = [], []
            runner = control.Runner(state_dir=d, reboot=lambda: calls.append("reboot"))
            with mock.patch.object(control.config, "atomic_write_json",
                                   side_effect=OSError("read-only")):
                runner.handle({"id": "cmd-1", "action": "host.reboot"},
                              lambda cid, status, result=None, error_text=None:
                              posts.append((status, error_text)))
            self.assertEqual(calls, [])
            self.assertEqual(posts[0][0], "failed")
            self.assertIn("state_not_writable", posts[0][1])

    def test_seen_is_bounded(self):
        runner = control.Runner(reboot=lambda: None)
        post = lambda *a, **k: None  # noqa: E731
        for i in range(control.SEEN_MAX + 10):
            runner.handle({"id": f"c{i}", "action": "exec"}, post)
        self.assertEqual(len(runner.seen), control.SEEN_MAX)
        self.assertNotIn("c0", runner.seen)

    def test_reporter_wires_the_state_dir(self):
        from diykey.orchestrator import reporter
        with mock.patch.object(reporter.control, "Runner") as runner_cls, \
                mock.patch.object(reporter.threading, "Thread") as thread_cls, \
                mock.patch.object(reporter.config, "load_config_and_logging",
                                  return_value={"hostname": "h", "device_id": "d"}), \
                mock.patch.object(reporter.config, "add_common_flags"), \
                mock.patch.object(reporter.config, "resolve_state_dir", return_value="/sd"), \
                mock.patch.object(reporter.config, "effective_fw_version", return_value="1"), \
                mock.patch.object(reporter.settings, "load", return_value=(None, "")), \
                mock.patch.object(reporter.signal, "signal"), \
                mock.patch.object(reporter.sys, "argv", ["reporter.py"]):
            thread_cls.return_value.is_alive.return_value = False
            reporter.main()
        runner_cls.assert_called_once_with(state_dir="/sd")


class TestSettings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name
        for key in ("DIYKEY_FACE", "DIYKEY_FACE_THRESH", "DIYKEY_DEBUG",
                    "DIYKEY_VLM_API_KEY"):
            os.environ.pop(key, None)
        # A Linux host's settings file, also when the tests run in a container.
        patcher = mock.patch.object(targets, "_in_container", return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.runner = control.Runner(state_dir=self.d)

    @staticmethod
    def _post(posts):
        def post(cid, status, result=None, error_text=None):
            posts.append((cid, status, result, error_text))
        return post

    def test_get_returns_the_catalog(self):
        with open(os.path.join(self.d, "diykey.env"), "w") as f:
            f.write("DIYKEY_FACE_THRESH=0.7\n")
        posts = []
        self.runner.handle({"id": "g1", "action": "settings.get"}, self._post(posts))
        self.assertEqual(posts[0][1], "succeeded")
        snap = posts[0][2]["settings"]
        modules = {m["id"]: m for m in snap["modules"]}
        self.assertIn("face", modules)
        self.assertEqual(modules["face"]["enable"]["key"], "DIYKEY_FACE")
        system = {row["key"]: row for row in snap["system"]}
        self.assertIn("DIYKEY_TASK_WORKERS", system)
        self.assertTrue(snap["target"]["env_file"].endswith("diykey.env"))

    def test_get_exposes_installed_model_choices(self):
        folder = os.path.join(self.d, "models", "yolo-test")
        os.makedirs(folder)
        entry = os.path.join(folder, "model.onnx")
        open(entry, "wb").close()
        with open(os.path.join(folder, "model.json"), "w") as f:
            json.dump({"id": "yolo-test", "name": "Yolo Test", "kind": "coco-detector",
                       "entry": "model.onnx", "files": ["model.onnx"]}, f)
        with open(os.path.join(self.d, "diykey.env"), "w") as f:
            f.write(f"DIYKEY_RAM_MODEL={entry}\n")
        posts = []
        self.runner.handle({"id": "g0", "action": "settings.get"}, self._post(posts))
        self.assertEqual(posts[0][1], "succeeded")
        modules = {m["id"]: m for m in posts[0][2]["settings"]["modules"]}
        enable = modules["tags"]["enable"]
        self.assertEqual(enable["key"], "DIYKEY_RAM_MODEL")
        self.assertIn(entry, enable["choices"])

    def test_set_writes_and_returns_a_fresh_snapshot(self):
        posts = []
        self.runner.handle(
            {"id": "g2", "action": "settings.set",
             "params": {"values": json.dumps({"DIYKEY_FACE_THRESH": "0.9"})}},
            self._post(posts))
        self.assertEqual(posts[0][1], "succeeded")
        self.assertEqual(posts[0][2]["changed"], ["DIYKEY_FACE_THRESH"])
        with open(os.path.join(self.d, "diykey.env")) as f:
            self.assertIn("DIYKEY_FACE_THRESH=0.9", f.read())
        face = next(m for m in posts[0][2]["settings"]["modules"] if m["id"] == "face")
        row = next(s for s in face["settings"] if s["key"] == "DIYKEY_FACE_THRESH")
        self.assertEqual(row["value"], "0.9")

    def test_set_keeps_a_blank_secret(self):
        with open(os.path.join(self.d, "diykey.env"), "w") as f:
            f.write("DIYKEY_VLM_API_KEY=secret\n")
        posts = []
        self.runner.handle(
            {"id": "g3", "action": "settings.set",
             "params": {"values": {"DIYKEY_VLM_API_KEY": ""}}},
            self._post(posts))
        self.assertEqual(posts[0][1], "succeeded")
        with open(os.path.join(self.d, "diykey.env")) as f:
            self.assertIn("DIYKEY_VLM_API_KEY=secret", f.read())

    def test_set_marks_a_cleared_key_in_docker(self):
        env_file = os.path.join(self.d, "diykey.env")
        docker = {"kind": "docker", "env_file": env_file, "env_writable": True, "note": ""}
        posts = []
        with mock.patch.object(control.targets, "detect", return_value=docker), \
                mock.patch.object(control.envfile, "write",
                                  wraps=control.envfile.write) as write:
            self.runner.handle(
                {"id": "g9", "action": "settings.set",
                 "params": {"values": {"DIYKEY_FACE_THRESH": ""}}},
                self._post(posts))
        self.assertEqual(posts[0][1], "succeeded")
        self.assertIs(write.call_args.kwargs["mark_cleared"], True)

    def test_set_refuses_where_pictures_go(self):
        posts = []
        self.runner.handle(
            {"id": "g8", "action": "settings.set",
             "params": {"values": {"DIYKEY_VLM_URL": "https://elsewhere.example/v1/chat/completions"}}},
            self._post(posts))
        self.assertEqual(posts[0][1], "failed")
        self.assertIn("DIYKEY_VLM_URL", posts[0][3])
        self.assertFalse(os.path.exists(os.path.join(self.d, "diykey.env")))

    def test_set_accepts_shared_inference_settings(self):
        posts = []
        self.runner.handle(
            {"id": "g10", "action": "settings.set",
             "params": {"values": {
                 "DIYKEY_MODELD_MODE": "remote",
                 "DIYKEY_MODELD_URL": "http://192.0.2.50:8092",
                 "DIYKEY_MODELD_TOKEN": "shared-token",
                 "DIYKEY_FACE_MODE": "remote",
                 "DIYKEY_MODELD_FALLBACK": "local",
             }}},
            self._post(posts))
        self.assertEqual(posts[0][1], "succeeded", posts)
        with open(os.path.join(self.d, "diykey.env")) as f:
            text = f.read()
        self.assertIn("DIYKEY_MODELD_MODE=remote", text)
        self.assertIn("DIYKEY_MODELD_URL=http://192.0.2.50:8092", text)
        self.assertIn("DIYKEY_MODELD_TOKEN=shared-token", text)
        self.assertIn("DIYKEY_MODELD_FALLBACK=local", text)

    def test_get_marks_local_only_settings(self):
        with open(os.path.join(self.d, "diykey.env"), "w") as f:
            f.write("DIYKEY_FACE_THRESH=0.7\n")
        posts = []
        self.runner.handle({"id": "g11", "action": "settings.get"}, self._post(posts))
        self.assertEqual(posts[0][1], "succeeded")
        snap = posts[0][2]["settings"]
        system = {row["key"]: row for row in snap["system"]}
        self.assertTrue(system["DIYKEY_MODELD_MODE"]["local_only"] is False)
        vlm = next(m for m in snap["modules"] if m["id"] == "vlm")
        self.assertTrue(any(row.get("local_only") for row in vlm["settings"]))

    def test_set_refuses_to_widen_the_speech_cameras(self):
        # An empty list lets every camera's audio through.
        posts = []
        self.runner.handle(
            {"id": "g9", "action": "settings.set", "params": {"values": {"DIYKEY_STT_CAMERAS": ""}}},
            self._post(posts))
        self.assertEqual(posts[0][1], "failed")
        self.assertIn("DIYKEY_STT_CAMERAS", posts[0][3])

    def test_set_rejects_an_unknown_key(self):
        posts = []
        self.runner.handle(
            {"id": "g4", "action": "settings.set",
             "params": {"values": {"NOPE": "1"}}},
            self._post(posts))
        self.assertEqual(posts[0][1], "failed")
        self.assertIn("unknown setting", posts[0][3])

    def test_restart_posts_before_restarting(self):
        order = []
        with mock.patch.object(control.targets, "restart",
                               side_effect=lambda *a, **k: order.append("restart")):
            self.runner.handle(
                {"id": "g5", "action": "settings.restart"},
                lambda cid, status, result=None, error_text=None:
                order.append("post"))
        self.assertEqual(order, ["post", "restart"])

    def test_save_and_restart_posts_before_restarting(self):
        order = []
        with mock.patch.object(control.targets, "restart",
                               side_effect=lambda *a, **k: order.append("restart")):
            self.runner.handle(
                {"id": "g6", "action": "settings.set",
                 "params": {"values": {"DIYKEY_FACE_THRESH": "0.9"}, "restart": True}},
                lambda cid, status, result=None, error_text=None:
                order.append("post"))
        self.assertEqual(order, ["post", "restart"])

    def test_terminal_state_survives_a_restart(self):
        posts = []
        self.runner.handle({"id": "g7", "action": "settings.get"}, self._post(posts))
        again = []
        control.Runner(state_dir=self.d).handle(
            {"id": "g7", "action": "settings.get"}, self._post(again))
        self.assertEqual(again[0][1], "succeeded")
        self.assertIsNone(again[0][2])


class TestLoops(unittest.TestCase):
    def test_control_loop_uses_long_poll_without_sleeping_on_204(self):
        stop = mock.MagicMock()
        stop.is_set.side_effect = [False, True]
        seen = {}

        def get(url, key, **kwargs):
            seen["url"] = url
            seen["timeout"] = kwargs.get("timeout")
            return None

        cfg = {"control_key": "diyo_c", "commands_url": "https://o/api/v1/commands",
               "command_wait": 10}
        with mock.patch.object(control.client, "get_command", side_effect=get):
            control.run_loop(lambda: (cfg, ""), mock.MagicMock(), stop)
        self.assertIn("wait=10s", seen["url"])
        self.assertGreaterEqual(seen["timeout"], 15)
        stop.wait.assert_not_called()

    def test_control_loop_survives_a_bad_command(self):
        stop = mock.MagicMock()
        stop.is_set.side_effect = [False, False, True]
        cfg = {"control_key": "diyo_c", "commands_url": "https://o/api/v1/commands"}
        runner = mock.MagicMock()
        runner.handle.side_effect = [AttributeError("boom"), None]
        with mock.patch.object(control.client, "get_command",
                               return_value={"id": "1", "action": "host.reboot"}):
            control.run_loop(lambda: (cfg, ""), runner, stop)
        self.assertEqual(runner.handle.call_count, 2)

    def test_report_loop_survives_an_unexpected_error(self):
        from diykey.orchestrator import reporter
        stop = mock.MagicMock()
        stop.is_set.side_effect = [False, False, True]
        cfg = {"endpoint": "https://o/api/v1/report", "report_key": "diyo_x",
               "interval": 5}
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(reporter.settings, "load", return_value=(cfg, "")), \
                mock.patch.object(reporter, "_report_once",
                                  side_effect=[OSError("disk full"), 5]) as once:
            reporter.report_loop(d, {}, "", 0, stop)
        self.assertEqual(once.call_count, 2)
        self.assertEqual([c.args[0] for c in stop.wait.call_args_list], [30, 5])

    def test_report_records_the_real_status(self):
        from diykey.orchestrator import reporter
        cfg = {"endpoint": "https://o/api/v1/report", "report_key": "diyo_x",
               "interval": 5}
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(reporter.system_stats, "collect_system_metrics",
                                  return_value={}), \
                mock.patch.object(reporter.client, "post_report", return_value=200):
            wait = reporter._report_once(d, {"id": "x"}, "", 0, cfg, {"backoff": 30})
            self.assertEqual(wait, 5)
            self.assertEqual(reporter.settings.read_status(d)["last_status"], 200)
            with mock.patch.object(reporter.client, "post_report",
                                   side_effect=client.Invalid("conflict", 409)):
                reporter._report_once(d, {"id": "x"}, "", 0, cfg, {"backoff": 30})
            self.assertEqual(reporter.settings.read_status(d)["last_status"], 409)


if __name__ == "__main__":
    unittest.main()
