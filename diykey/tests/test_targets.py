# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for the deployment-target adapter."""
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _path in (_ROOT, os.path.join(_ROOT, "stage7_webui")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import targets  # noqa: E402


class TestDetect(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name

    def test_linux_state_dir_owns_its_env_file(self):
        info = targets.detect(self.d, {}, "linux")
        self.assertEqual(info["env_file"], os.path.join(self.d, "diykey.env"))
        self.assertIn(info["kind"], ("systemd", "standalone"))

    def test_docker_env_file(self):
        info = targets.detect(self.d, {"DIYKEY_ENV_FILE": "/config/diykey.env"}, "linux")
        self.assertEqual(info["kind"], "docker")
        self.assertEqual(info["env_file"], "/config/diykey.env")

    def test_docker_with_the_mount_is_writable(self):
        real_exists = os.path.exists

        def exists(path):
            if path in ("/.dockerenv", "/config/diykey.env"):
                return True
            if path == "/run/systemd/system":
                return False
            return real_exists(path)

        with mock.patch.object(targets.os.path, "exists", side_effect=exists), \
             mock.patch.object(targets.os, "access", return_value=True):
            info = targets.detect(self.d, {}, "linux")
        self.assertEqual(info["kind"], "docker")
        self.assertEqual(info["env_file"], "/config/diykey.env")
        self.assertTrue(info["env_writable"])

    def test_docker_without_the_mount_is_not_writable(self):
        real_exists = os.path.exists

        def exists(path):
            if path in ("/.dockerenv", "/run/systemd/system"):
                return path == "/.dockerenv"
            if path == "/config/diykey.env":
                return False
            return real_exists(path)

        with mock.patch.object(targets.os.path, "exists", side_effect=exists):
            info = targets.detect(self.d, {}, "linux")
        self.assertEqual(info["kind"], "docker")
        self.assertFalse(info["env_writable"])
        self.assertIn("not mounted", info["note"])

    def test_macos_instance_layout(self):
        state = os.path.join(self.d, "main", "state")
        os.makedirs(state)
        info = targets.detect(state, {}, "darwin")
        self.assertEqual(info["kind"], "launchd")
        self.assertEqual(info["env_file"], os.path.join(self.d, "main", "diykey.env"))
        self.assertEqual(info["instance"], "main")

    def test_systemd_unit_from_environment(self):
        real_exists = os.path.exists

        def exists(path):
            if path == "/.dockerenv":
                return False
            if path in ("/run/systemd/system", "/proc/self/cgroup"):
                return True
            return real_exists(path)

        with mock.patch.object(targets.os.path, "exists", side_effect=exists):
            info = targets.detect(self.d, {
                "DIYKEY_UNIT": "diy-key-instance-lab.service"}, "linux")
        self.assertEqual(info["kind"], "systemd")
        self.assertEqual(info["unit"], "diy-key-instance-lab.service")

    def test_env_file_writability(self):
        info = targets.detect(self.d, {}, "linux")
        self.assertTrue(info["env_writable"])
        with mock.patch.object(targets.os, "access", return_value=False):
            info = targets.detect(self.d, {}, "linux")
        self.assertFalse(info["env_writable"])


class TestRestart(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name

    def test_launchd_touches_the_wrapper_trigger(self):
        trigger = os.path.join(self.d, "restart")
        out = targets.restart(self.d, {"DIYKEY_RESTART_FILE": trigger}, "darwin",
                              delay=0)
        self.assertTrue(out["ok"])
        for _ in range(50):
            if os.path.exists(trigger):
                break
            time.sleep(0.01)
        self.assertTrue(os.path.exists(trigger))

    def test_docker_is_save_plus_recreate(self):
        out = targets.restart(self.d, {"DIYKEY_ENV_FILE": "/config/diykey.env"}, "linux")
        self.assertIn("docker compose up -d", out["message"])

    def test_systemd_without_a_unit_does_not_claim_success(self):
        with mock.patch.object(targets, "_unit_name", return_value=""), \
             mock.patch.object(targets, "_which", return_value=""):
            out = targets.restart(self.d, {"DIYKEY_UNIT": "diy-key-missing.service"},
                                  "linux")
        self.assertFalse(out["ok"])

    def test_systemd_restart_is_scheduled(self):
        calls = []
        with mock.patch.object(targets, "_unit_name", return_value="diy-key.service"), \
             mock.patch.object(targets, "_which", return_value="/bin/systemctl"), \
             mock.patch.object(targets.subprocess, "run",
                               side_effect=lambda *a, **k: calls.append(a)):
            out = targets.restart(self.d, {"DIYKEY_UNIT": "diy-key.service"},
                                  "linux", delay=0)
            time.sleep(0.2)
            self.assertTrue(calls)
        self.assertTrue(out["ok"])
        self.assertTrue(out["scheduled"])


class TestObservations(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name

    def test_database_off(self):
        self.assertEqual(targets.database_state({"DIYKEY_PG": "0"}),
                         ("off", "DIYKEY_PG=0"))

    def test_service_rows_hide_disabled_endpoints(self):
        rows = targets.service_rows(self.d, {"DIYKEY_PG": "0", "DIYKEY_VLM": "off",
                                             "DIYKEY_STT": "off"}, environ={},
                                    platform="linux")
        self.assertEqual([row["id"] for row in rows], ["core", "database"])
        self.assertEqual(rows[1]["state"], "off")

    def test_endpoint_state(self):
        self.assertEqual(targets.endpoint_state("")[0], "off")
        self.assertEqual(targets.endpoint_state("file:///etc/passwd")[0], "bad")
        with mock.patch.object(targets, "_tcp", return_value=(True, "")):
            state, detail = targets.endpoint_state("http://127.0.0.1:8000/v3/chat")
        self.assertEqual(state, "reachable")
        self.assertIn("8000", detail)

    def test_logs_reads_the_launchd_log_and_redacts(self):
        base = os.path.join(self.d, "main")
        state = os.path.join(base, "state")
        os.makedirs(os.path.join(base, "logs"))
        os.makedirs(state)
        with open(os.path.join(base, "logs", "diykey.log"), "w") as f:
            f.write("line one\ntoken=supersecret\nline three\n")
        out = targets.logs(state, "core", 10, environ={}, platform="darwin")
        self.assertTrue(out["ok"])
        self.assertIn("line three", out["text"])
        self.assertNotIn("supersecret", out["text"])

    def test_test_path(self):
        self.assertFalse(targets.test_path("")["ok"])
        self.assertFalse(targets.test_path(os.path.join(self.d, "missing"))["ok"])
        self.assertTrue(targets.test_path(self.d)["ok"])

    def test_hours_minutes(self):
        self.assertEqual(targets.hours_minutes(61), "1 m")
        self.assertEqual(targets.hours_minutes(3661), "1 h 1 m")
        self.assertEqual(targets.hours_minutes(90061), "1 d 1 h")


if __name__ == "__main__":
    unittest.main()
