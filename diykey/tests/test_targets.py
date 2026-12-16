# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for the deployment-target adapter."""
import os
import threading
import signal
import tempfile
import time
import unittest
from datetime import datetime, timezone
from unittest import mock


from diykey import targets


class TestDetect(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name
        # These describe a Linux or macOS host, also when the tests run in a container.
        patcher = mock.patch.object(targets, "_in_container", return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)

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
                mock.patch.object(targets, "_in_container", return_value=True), \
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

        with mock.patch.object(targets.os.path, "exists", side_effect=exists), \
                mock.patch.object(targets, "_in_container", return_value=True):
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
        # These describe a Linux or macOS host, also when the tests run in a container.
        patcher = mock.patch.object(targets, "_in_container", return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)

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
        with mock.patch.object(targets.systemd, "_detected_unit", return_value=""), \
             mock.patch.object(targets, "_which", return_value=""):
            out = targets.restart(self.d, {"DIYKEY_UNIT": "diy-key-missing.service"},
                                  "linux")
        self.assertFalse(out["ok"])

    def test_systemd_restart_is_scheduled(self):
        calls = []
        with mock.patch.object(targets.systemd, "_detected_unit", return_value="diy-key.service"), \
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
        self.assertEqual(targets.services.database_state({"DIYKEY_PG": "0"}),
                         ("off", "DIYKEY_PG=0"))

    def test_service_rows_hide_disabled_endpoints(self):
        rows = targets.services.service_rows(self.d, {"DIYKEY_PG": "0", "DIYKEY_VLM": "off",
                                             "DIYKEY_STT": "off"}, environ={},
                                    platform="linux")
        self.assertEqual([row["id"] for row in rows], ["core", "database"])
        self.assertEqual(rows[1]["state"], "off")

    def test_mlx_speech_is_a_model_in_the_key(self):
        values = {"DIYKEY_PG": "0", "DIYKEY_STT": "mlx"}
        row = targets.services.service_rows(self.d, values, environ={}, platform="darwin")[-1]
        self.assertEqual((row["id"], row["name"], row["state"]), ("stt", "Speech model", "local"))
        out = targets.services.logs(self.d, "stt", environ={}, platform="darwin", values=values)
        self.assertIn("inside the key core (mlx)", out["error"])

    def test_core_row_without_a_snapshot_is_not_reporting(self):
        rows = targets.services.service_rows(self.d, {"DIYKEY_PG": "0"}, environ={},
                                    platform="linux")
        core = rows[0]
        self.assertEqual(core["id"], "core")
        self.assertEqual(core["state"], "not reporting")
        self.assertIsNone(core["memory"])
        self.assertEqual(core["uptime"], "")

    def test_core_row_from_a_fresh_snapshot(self):
        now = datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc)
        runtime = {"written_at": "2026-01-02T11:59:55Z",
                   "started_at": "2026-01-02T09:30:00.123456Z", "process_mb": 2048}
        core = targets.services.core_row(runtime, "Docker", now)
        self.assertEqual(core["state"], "running")
        self.assertEqual(core["memory"], 2048 * 1024 * 1024)
        self.assertEqual(core["uptime"], "2 h 29 m")

    def test_core_row_leaves_unknown_fields_blank(self):
        now = datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc)
        for extra in ({}, {"process_mb": True}, {"process_mb": 0}, {"process_mb": "9"},
                      {"started_at": "yesterday"}, {"started_at": "2026-01-02T13:00:00Z"}):
            core = targets.services.core_row({"written_at": "2026-01-02T11:59:55Z", **extra},
                                    "Docker", now)
            self.assertEqual(core["state"], "running", extra)
            self.assertIsNone(core["memory"], extra)
            self.assertEqual(core["uptime"], "", extra)

    def test_core_row_from_a_stale_snapshot(self):
        now = datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc)
        runtime = {"written_at": "2026-01-02T11:58:00Z",
                   "started_at": "2026-01-02T09:30:00Z", "process_mb": 2048}
        core = targets.services.core_row(runtime, "Docker", now)
        self.assertEqual(core["state"], "stale")
        self.assertIn("2 m", core["detail"])
        self.assertIsNone(core["memory"])
        self.assertEqual(core["uptime"], "")
        self.assertEqual(targets.services.core_row({"written_at": "garbage"}, "Docker", now)["state"],
                         "not reporting")

    def test_endpoint_state(self):
        self.assertEqual(targets.services.endpoint_state("")[0], "off")
        self.assertEqual(targets.services.endpoint_state("file:///etc/passwd")[0], "bad")
        with mock.patch.object(targets.services, "_tcp", return_value=(True, "")):
            state, detail = targets.services.endpoint_state("http://127.0.0.1:8000/v3/chat")
        self.assertEqual(state, "reachable")
        self.assertIn("8000", detail)

    def test_logs_reads_the_launchd_log_and_redacts(self):
        base = os.path.join(self.d, "main")
        state = os.path.join(base, "state")
        os.makedirs(os.path.join(base, "logs"))
        os.makedirs(state)
        with open(os.path.join(base, "logs", "diykey.log"), "w") as f:
            f.write("line one\ntoken=supersecret\nline three\n")
        out = targets.services.logs(state, "core", 10, environ={}, platform="darwin")
        self.assertTrue(out["ok"])
        self.assertIn("line three", out["text"])
        self.assertNotIn("supersecret", out["text"])

    def test_test_path(self):
        self.assertFalse(targets.services.test_path("")["ok"])
        self.assertFalse(targets.services.test_path(os.path.join(self.d, "missing"))["ok"])
        self.assertTrue(targets.services.test_path(self.d)["ok"])

    def test_hours_minutes(self):
        self.assertEqual(targets.services.hours_minutes(61), "1 m")
        self.assertEqual(targets.services.hours_minutes(3661), "1 h 1 m")
        self.assertEqual(targets.services.hours_minutes(90061), "1 d 1 h")


DOCKER = {"DIYKEY_CONTAINER": "1"}


def _info(kind, unit=""):
    return {"kind": kind, "unit": unit, "label": kind, "env_file": "", "env_writable": True,
            "restart": "", "note": "", "instance": "main"}


def _join_restarts():
    for thread in threading.enumerate():
        if thread.name == "diykey-webui-restart":
            thread.join(5)


class TestApply(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(_join_restarts)  # runs first: a late touch would break the clean-up
        self.d = self.tmp.name

    def test_apply_per_runtime(self):
        self.assertEqual(targets.apply_info(self.d, DOCKER, "linux"), {
            "runtime": "docker", "takes_effect": "when the container is recreated",
            "restart_runs": "docker compose up -d", "auto": False})
        trigger = os.path.join(self.d, "restart")
        launchd = targets.apply_info(self.d, {"DIYKEY_RESTART_FILE": trigger}, "darwin")
        self.assertEqual(launchd["runtime"], "launchd")
        self.assertEqual(launchd["takes_effect"], "when the key restarts")
        self.assertEqual(launchd["restart_runs"], f"touch {trigger}")
        systemd = targets.apply_info(self.d, {}, "linux",
                                     _info("systemd", "diy-key-instance-main.service"))
        self.assertEqual(systemd, {"runtime": "systemd",
                                   "takes_effect": "when the service restarts",
                                   "restart_runs": "systemctl restart "
                                                   "diy-key-instance-main.service",
                                   "auto": bool(targets._which("systemctl"))})
        self.assertTrue(launchd["auto"])
        manual = targets.apply_info(self.d, {}, "linux", _info("standalone"))
        self.assertEqual(manual["runtime"], "manual")
        self.assertEqual(manual["restart_runs"], "")

    @mock.patch.object(targets.os, "getppid", lambda: 4242)
    def test_container_restarts_itself_under_its_supervisor(self):
        env_file = os.path.join(self.d, "diykey.env")
        open(env_file, "w").close()
        env = {"DIYKEY_CONTAINER": "1", "DIYKEY_ENV_FILE": env_file,
               "DIYKEY_SUPERVISOR_PID": "4242"}
        info = targets.apply_info(self.d, env, "linux")
        self.assertEqual((info["auto"], info["takes_effect"]), (True, "when the key restarts"))
        with mock.patch.object(targets.os, "kill") as kill:
            self.assertTrue(targets.restart(self.d, env, "linux", delay=0)["scheduled"])
            _join_restarts()
        kill.assert_called_once_with(4242, signal.SIGHUP)
        for pid in ("", "1x", "4243"):
            self.assertFalse(targets.apply_info(
                self.d, dict(env, DIYKEY_SUPERVISOR_PID=pid), "linux")["auto"], pid)

    def test_restart_messages_match_the_apply_text(self):
        out = targets.restart(self.d, DOCKER, "linux")
        self.assertIn("when the container is recreated", out["message"])
        self.assertIn("docker compose up -d", out["message"])
        trigger = os.path.join(self.d, "restart")
        out = targets.restart(self.d, {"DIYKEY_RESTART_FILE": trigger}, "darwin", delay=0)
        self.assertIn(f"touch {trigger}", out["message"])
        self.assertIn("when the key restarts", out["message"])
        with mock.patch.object(targets, "detect", return_value=_info("standalone")):
            out = targets.restart(self.d, {}, "linux")
        self.assertFalse(out["ok"])
        self.assertIn("when the key restarts", out["message"])

    def test_model_servers_cannot_be_restarted_from_the_key(self):
        vlm = {"DIYKEY_VLM": "openai",
               "DIYKEY_VLM_URL": "http://127.0.0.1:8000/v3/chat/completions"}
        out = targets.restart(self.d, DOCKER, "linux", service="vlm", values=vlm)
        self.assertFalse(out["ok"])
        self.assertEqual(out["hint"], "docker compose restart vlm")
        remote = dict(vlm, DIYKEY_VLM_URL="http://192.0.2.5:8000/v1/chat/completions")
        out = targets.restart(self.d, DOCKER, "linux", service="vlm", values=remote)
        self.assertEqual(out["hint"], "Restart it on 192.0.2.5:8000")
        out = targets.restart(self.d, {}, "darwin", service="vlm", values={"DIYKEY_VLM": "mlx"})
        self.assertIn("inside the key core", out["error"])
        out = targets.restart(self.d, DOCKER, "linux", service="stt",
                              values={"DIYKEY_STT": "off"})
        self.assertEqual((out["error"], out["hint"]), ("The speech server is off", ""))


class TestCoreReporting(unittest.TestCase):
    def test_states(self):
        now = datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc)
        self.assertEqual(targets.services.core_reporting({"written_at": "2026-01-02T11:59:58.3Z"}, now),
                         {"state": "running", "age_s": 1.7})
        self.assertEqual(targets.services.core_reporting({"written_at": "2026-01-02T11:58:00Z"}, now),
                         {"state": "stale", "age_s": 120.0})
        self.assertEqual(targets.services.core_reporting(None, now),
                         {"state": "not reporting", "age_s": None})
        self.assertEqual(targets.services.core_state({"written_at": "2026-01-02T11:59:30Z"}, now),
                         ("running", 30.0))


class TestLogs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = os.path.join(self.tmp.name, "main")
        self.state = os.path.join(base, "state")
        self.logs = os.path.join(base, "logs")
        os.makedirs(self.state)
        os.makedirs(self.logs)

    def test_unknown_log(self):
        out = targets.services.logs(self.state, "secrets", environ={}, platform="darwin")
        self.assertFalse(out["ok"])
        self.assertIn("unknown log", out["error"])

    def test_launchd_database_log(self):
        with open(os.path.join(self.logs, "postgres.log"), "w") as f:
            f.write("LOG:  database system is ready\ntoken=hunter2\n")
        out = targets.services.logs(self.state, "database", 10, environ={}, platform="darwin")
        self.assertTrue(out["ok"])
        self.assertIn("ready", out["text"])
        self.assertNotIn("hunter2", out["text"])
        self.assertTrue(out["source"].endswith("postgres.log"))

    def test_database_log_from_the_wrapper(self):
        path = os.path.join(self.tmp.name, "pg.log")
        with open(path, "w") as f:
            f.write("from the wrapper\n")
        out = targets.services.logs(self.state, "database", environ={"DIYKEY_PG_LOG": path},
                           platform="darwin")
        self.assertEqual(out["source"], path)

    def test_docker_logs_give_the_compose_command(self):
        for name, hint in (("core", "docker compose logs -f diykey"),
                           ("database", "docker compose logs -f postgres")):
            out = targets.services.logs(self.state, name, environ=DOCKER, platform="linux")
            self.assertFalse(out["ok"], name)
            self.assertEqual(out["hint"], hint)
            self.assertTrue(out["error"])
        out = targets.services.logs(self.state, "stt", environ=DOCKER, platform="linux", values={
            "DIYKEY_STT": "openai", "DIYKEY_STT_URL": "http://localhost:8001/v3/audio"})
        self.assertEqual(out["hint"], "docker compose logs -f stt")

    def test_database_off(self):
        out = targets.services.logs(self.state, "database", environ={}, platform="darwin",
                           values={"DIYKEY_PG": "0"})
        self.assertFalse(out["ok"])
        self.assertIn("off", out["error"])

    def test_debian_postgres_log_files(self):
        path = os.path.join(self.tmp.name, "postgresql-16-main.log")
        with open(path, "w") as f:
            f.write("checkpoint complete\n")
        info = _info("systemd", "diy-key.service")
        with mock.patch.object(targets.services, "_PG_LOG_GLOB",
                               os.path.join(self.tmp.name, "postgresql-*.log")):
            src = targets.services._log_source(self.state, "database", {}, "linux", info, {})
            self.assertEqual(src, {"file": path})
            with mock.patch.object(targets.os, "access", return_value=False):
                src = targets.services._log_source(self.state, "database", {}, "linux", info, {})
        self.assertEqual(src["hint"], f"sudo tail -n 100 {path}")
        with mock.patch.object(targets.services, "_PG_LOG_GLOB",
                               os.path.join(self.tmp.name, "none-*.log")):
            src = targets.services._log_source(self.state, "database", {}, "linux", info, {})
        self.assertIn("journalctl", src["hint"])

    def test_journal_failure_is_not_ok(self):
        failed = mock.Mock(returncode=1, stdout="", stderr="No journal files were found.\n")
        with mock.patch.object(targets, "detect", return_value=_info("systemd", "dk.service")), \
             mock.patch.object(targets, "_which", return_value="/bin/journalctl"), \
             mock.patch.object(targets.subprocess, "run", return_value=failed):
            out = targets.services.logs(self.state, "core", environ={}, platform="linux")
        self.assertFalse(out["ok"])
        self.assertEqual(out["error"], "No journal files were found.")
        self.assertEqual(out["hint"], "journalctl -u dk.service")


class TestServiceActions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = os.path.join(self.tmp.name, "main")
        self.state = os.path.join(base, "state")
        os.makedirs(self.state)
        os.makedirs(os.path.join(base, "logs"))
        for name in ("diykey.log", "postgres.log"):
            open(os.path.join(base, "logs", name), "w").close()

    def _rows(self, environ, platform, values):
        with mock.patch.object(targets.services, "database_state", return_value=("reachable", "x")), \
             mock.patch.object(targets.services, "endpoint_state", return_value=("reachable", "x")), \
             mock.patch.object(targets.systemd, "_service_unit_state", return_value=""):
            targets.services._CACHE.clear()
            return {row["id"]: row for row in targets.services.service_rows(
                self.state, values, environ=environ, platform=platform)}

    def test_launchd_reads_both_logs(self):
        rows = self._rows({}, "darwin", {"DIYKEY_VLM": "openai",
                                         "DIYKEY_VLM_URL": "http://192.0.2.5:8000/v1"})
        self.assertEqual(rows["core"]["actions"], ["logs", "restart"])
        self.assertEqual(rows["database"]["actions"], ["logs"])
        self.assertEqual(rows["vlm"]["actions"], ["test"])
        self.assertEqual(rows["vlm"]["hints"], {"logs": "Read its log on 192.0.2.5:8000",
                                                "restart": "Restart it on 192.0.2.5:8000"})

    def test_docker_gives_hints(self):
        rows = self._rows(DOCKER, "linux", {"DIYKEY_VLM": "openai",
                                            "DIYKEY_VLM_URL": "http://127.0.0.1:8000/v3"})
        self.assertEqual(rows["core"]["actions"], ["restart"])
        self.assertEqual(rows["core"]["hints"], {"logs": "docker compose logs -f diykey"})
        self.assertEqual(rows["database"]["actions"], [])
        self.assertEqual(rows["database"]["hints"], {"logs": "docker compose logs -f postgres"})
        self.assertEqual(rows["vlm"]["hints"], {"logs": "docker compose logs -f vlm",
                                                "restart": "docker compose restart vlm"})


if __name__ == "__main__":
    unittest.main()
