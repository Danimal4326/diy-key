# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for the file-backed orchestrator settings and status file."""
import json
import os
import stat
import tempfile
import unittest
from unittest import mock


from diykey.orchestrator import settings

for _key in [k for k in os.environ if k.startswith(("DIYKEY_ORCHESTRATOR_", "DIYKEY_ORCHESTRATOR_"))]:
    os.environ.pop(_key, None)


class TestSettings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name

    def save(self, **kw):
        base = {
            "endpoint": "https://orch.example/api/v1/report",
            "report_key": "diyo_a",
            "control_key": "",
            "interval": 15,
            "ca": "",
        }
        base.update(kw)
        return settings.save(self.d, **base)

    def test_save_load_and_summary(self):
        cfg, err = self.save(control_key="diyo_b")
        self.assertEqual(err, "")
        self.assertEqual(cfg["source"], "file")
        self.assertEqual(cfg["commands_url"], "https://orch.example/api/v1/commands")
        self.assertEqual(stat.S_IMODE(os.stat(settings.settings_path(self.d)).st_mode), 0o600)
        loaded, err = settings.load(self.d)
        self.assertEqual(err, "")
        self.assertEqual(loaded["report_key"], "diyo_a")
        summary = settings.summary(self.d)
        self.assertTrue(summary["report_key_set"])
        self.assertTrue(summary["control_key_set"])
        blob = json.dumps(summary)
        self.assertNotIn("diyo_a", blob)
        self.assertNotIn("diyo_b", blob)

    def test_blank_key_keeps_existing(self):
        self.save(control_key="diyo_b")
        cfg, err = self.save(report_key="", control_key="")
        self.assertEqual(err, "")
        self.assertEqual(cfg["report_key"], "diyo_a")
        self.assertEqual(cfg["control_key"], "diyo_b")

    def test_clear_control_key(self):
        self.save(control_key="diyo_b")
        cfg, err = self.save(control_key="", clear_control_key=True)
        self.assertEqual(err, "")
        self.assertEqual(cfg["control_key"], "")

    def test_clear_falls_back_to_environment(self):
        self.save()
        settings.clear(self.d)
        with mock.patch.dict(os.environ, {
                "DIYKEY_ORCHESTRATOR_ENDPOINT": "https://env.example/api/v1/report",
                "DIYKEY_ORCHESTRATOR_KEY": "diyo_env"}):
            cfg, err = settings.load(self.d)
        self.assertEqual(err, "")
        self.assertEqual(cfg["source"], "environment")
        self.assertEqual(cfg["endpoint"], "https://env.example/api/v1/report")

    def test_file_wins_over_environment(self):
        self.save()
        with mock.patch.dict(os.environ, {
                "DIYKEY_ORCHESTRATOR_ENDPOINT": "https://env.example/api/v1/report",
                "DIYKEY_ORCHESTRATOR_KEY": "diyo_env"}):
            cfg, _ = settings.load(self.d)
        self.assertEqual(cfg["source"], "file")
        self.assertEqual(cfg["endpoint"], "https://orch.example/api/v1/report")

    def test_private_http_endpoint_is_allowed(self):
        cfg, err = self.save(endpoint="http://10.0.0.5:9000/api/v1/report")
        self.assertEqual(err, "")
        self.assertEqual(cfg["commands_url"], "http://10.0.0.5:9000/api/v1/commands")

    def test_invalid_save_is_rejected(self):
        for kw in ({"endpoint": ""},
                   {"endpoint": "ftp://orch.example/api/v1/report"},
                   {"endpoint": "http://8.8.8.8/api/v1/report"},
                   {"interval": 0},
                   {"report_key": "not-a-key"}):
            _, err = self.save(**kw)
            self.assertNotEqual(err, "", kw)

    def test_interval_fits_a_wait(self):
        # stop.wait(interval) raises OverflowError past threading.TIMEOUT_MAX.
        _, err = self.save(interval=10 ** 12)
        self.assertIn("at most", err)
        cfg, err = self.save(interval=86400)
        self.assertEqual(err, "")
        self.assertEqual(cfg["interval"], 86400)

    def test_env_interval_fits_a_wait(self):
        with mock.patch.dict(os.environ, {
                "DIYKEY_ORCHESTRATOR_ENDPOINT": "https://orch.example/api/v1/report",
                "DIYKEY_ORCHESTRATOR_KEY": "diyo_env",
                "DIYKEY_ORCHESTRATOR_INTERVAL": str(10 ** 12)}):
            cfg, err = settings.load(self.d)
        self.assertIsNone(cfg)
        self.assertIn("at most", err)

    def test_missing_ca_is_rejected(self):
        _, err = self.save(ca="/does/not/exist/ca.pem")
        self.assertIn("CA bundle", err)

    def test_unloadable_ca_is_rejected(self):
        bogus = os.path.join(self.d, "ca.pem")
        with open(bogus, "w") as f:
            f.write("not a certificate")
        _, err = self.save(ca=bogus)
        self.assertEqual(err, "CA bundle cannot be loaded")

    def test_new_endpoint_needs_the_report_key_again(self):
        self.save()
        _, err = self.save(endpoint="https://other.example/api/v1/report", report_key="")
        self.assertIn("report key again", err)
        cfg, _ = settings.load(self.d)
        self.assertEqual(cfg["endpoint"], "https://orch.example/api/v1/report")

    def test_new_endpoint_needs_the_control_key_again(self):
        self.save(control_key="diyo_b")
        _, err = self.save(endpoint="https://other.example/api/v1/report")
        self.assertIn("control key again", err)
        cfg, err = self.save(endpoint="https://other.example/api/v1/report",
                             clear_control_key=True)
        self.assertEqual(err, "")
        self.assertEqual(cfg["control_key"], "")

    def test_bad_environment_is_an_error_not_an_exception(self):
        env = {"DIYKEY_ORCHESTRATOR_ENDPOINT": "https://o.example/report",
               "DIYKEY_ORCHESTRATOR_KEY": "diyo_x"}
        with mock.patch.dict(os.environ, env):
            cfg, err = settings.load(self.d)
        self.assertIsNone(cfg)
        self.assertIn("/api/v1/report", err)
        with mock.patch.dict(os.environ, {**env, "DIYKEY_ORCHESTRATOR_KEY": "nope",
                                          "DIYKEY_ORCHESTRATOR_ENDPOINT":
                                          "https://o.example/api/v1/report"}):
            cfg, err = settings.load(self.d)
        self.assertIsNone(cfg)
        self.assertIn("diyo_", err)

    def test_environment_commands_endpoint_is_used(self):
        env = {"DIYKEY_ORCHESTRATOR_ENDPOINT": "https://o.example/api/v1/report",
               "DIYKEY_ORCHESTRATOR_KEY": "diyo_x",
               "DIYKEY_ORCHESTRATOR_COMMANDS_ENDPOINT": "https://c.example/cmds"}
        with mock.patch.dict(os.environ, env):
            cfg, err = settings.load(self.d)
        self.assertEqual(err, "")
        self.assertEqual(cfg["commands_url"], "https://c.example/cmds")

    def test_command_wait_from_env_and_file(self):
        env = {"DIYKEY_ORCHESTRATOR_ENDPOINT": "https://orch.example/api/v1/report",
               "DIYKEY_ORCHESTRATOR_KEY": "diyo_env",
               "DIYKEY_ORCHESTRATOR_COMMAND_WAIT": "10s"}
        with mock.patch.dict(os.environ, env):
            cfg, err = settings.load(self.d)
        self.assertEqual(err, "")
        self.assertEqual(cfg["command_wait"], 10)
        cfg, err = self.save(command_wait=15)
        self.assertEqual(err, "")
        self.assertEqual(cfg["command_wait"], 15)
        loaded, err = settings.load(self.d)
        self.assertEqual(err, "")
        self.assertEqual(loaded["command_wait"], 15)
        _, err = self.save(command_wait=30)
        self.assertNotEqual(err, "")

    def test_saved_file_ignores_command_wait_env_when_field_absent(self):
        self.save()
        path = settings.settings_path(self.d)
        with open(path) as f:
            raw = json.load(f)
        raw.pop("command_wait", None)
        with open(path, "w") as f:
            json.dump(raw, f)
        with mock.patch.dict(os.environ, {"DIYKEY_ORCHESTRATOR_COMMAND_WAIT": "bogus"}):
            cfg, err = settings.load(self.d)
        self.assertEqual(err, "")
        self.assertEqual(cfg["source"], "file")
        self.assertEqual(cfg["command_wait"], 25)

    def test_report_only_env_ignores_invalid_command_wait(self):
        with mock.patch.dict(os.environ, {
                "DIYKEY_ORCHESTRATOR_ENDPOINT": "https://orch.example/api/v1/report",
                "DIYKEY_ORCHESTRATOR_KEY": "diyo_env",
                "DIYKEY_ORCHESTRATOR_COMMAND_WAIT": "bogus"}):
            cfg, err = settings.load(self.d)
        self.assertEqual(err, "")
        self.assertEqual(cfg["command_wait"], 25)

    def test_plain_http_url_policy_rejects_numeric_public_aliases(self):
        from diykey.core import urls
        for bad in ("http://134744072:8092", "http://0x08080808:8092",
                    "http://8.8.8.8:8092", "https://user:pass@orch.example"):
            self.assertTrue(urls.url_problem(bad), bad)
        self.assertEqual(urls.url_problem("http://192.0.2.20:8092"), "")
        self.assertEqual(urls.url_problem("https://orch.example"), "")

    def test_status_roundtrip(self):
        settings.write_status(self.d, last_status=202, last_error="")
        settings.write_status(self.d, last_success="2026-12-03T12:00:00Z")
        status = settings.read_status(self.d)
        self.assertEqual(status["last_status"], 202)
        self.assertIn("last_success", status)


if __name__ == "__main__":
    unittest.main()
