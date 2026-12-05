# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for run_all.py's stage wiring (no child processes are started)."""
import os
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import run_all  # noqa: E402


class TestStageWiring(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.d, True))

    def _run(self, argv, env=None, make_proc=None, sleep=None):
        proc = mock.MagicMock()
        proc.pid = 1234
        proc.poll.return_value = 1  # triggers one supervised-exit pass
        argv = ["--state-dir", self.d, *argv]  # never touch the real stage1_http/
        # Tests without --mac derive one from the interface. On macOS that runs networksetup
        # through subprocess.run, which would hit the patched Popen below and crash
        # unpacking its MagicMock communicate(); stub the interface MAC instead.
        base_env = {
            "DIY_ORCHESTRATOR_KEY": "",
            "DIYKEY_ORCHESTRATOR": "1",
            "DIYKEY_WEBUI": "1",
        }
        base_env.update(env or {})
        with mock.patch.dict(os.environ, base_env, clear=False), \
                mock.patch.object(run_all.os, "geteuid", return_value=0), \
                mock.patch.object(run_all.config, "load_config_and_logging",
                                  return_value=dict(run_all.config.DEFAULTS)), \
                mock.patch.object(run_all.config, "resolve_ip", return_value="192.0.2.10"), \
                mock.patch.object(run_all.config, "_iface_mac", return_value="AABBCCDDEEFF"), \
                mock.patch.object(run_all.fw_release, "settle_fw_version") as settle, \
                mock.patch.object(run_all.subprocess, "Popen", return_value=proc) as popen, \
                mock.patch.object(run_all.time, "sleep", side_effect=sleep), \
                mock.patch.object(run_all.sys, "argv", ["run_all.py", *argv]):
            def start(*_args, **_kwargs):
                self.assertTrue(settle.called)
                return make_proc(_args[0]) if make_proc else proc

            popen.side_effect = start
            rc = run_all.main()
        settle.assert_called_once()
        self.assertEqual(settle.call_args.args[1], self.d)
        return rc, [c.args[0] for c in popen.call_args_list]

    def test_all_stages_share_identity_and_state(self):
        rc, cmds = self._run(["--iface", "eth0",
                             "--mac", "fixture-mac", "--device-id", "dev-1",
                             "--hostname", "diy-key-test"])
        self.assertEqual(rc, 1)  # the fake child "exits", so supervision stops
        names = [os.path.basename(c[1]) for c in cmds]
        self.assertEqual(names, ["beacon.py", "adopt_http.py", "ucp4_client.py",
                                 "model_server.py", "server.py", "reporter.py",
                                 "webui.py"])
        by_name = dict(zip(names, cmds))
        for stage in ("beacon.py", "adopt_http.py", "ucp4_client.py"):
            args = by_name[stage]
            self.assertIn("--state-dir", args)
            self.assertEqual(args[args.index("--state-dir") + 1], self.d)
            self.assertEqual(args[args.index("--mac") + 1], "fixture-mac")
            self.assertIn("--iface", args)

        # gRPC and the model server do not take --state-dir.
        self.assertNotIn("--state-dir", by_name["server.py"])
        self.assertIn("--bind-ip", by_name["model_server.py"])
        self.assertNotIn("--state-dir", by_name["model_server.py"])

    def test_mac_derived_from_interface_without_flag(self):
        _, cmds = self._run(["--iface", "eth0", "--skip-grpc"])
        wss = [c for c in cmds if os.path.basename(c[1]) == "ucp4_client.py"][0]
        mac = wss[wss.index("--mac") + 1].replace(":", "").upper()
        self.assertEqual(mac, run_all.config.UBNT_OUI + "DDEEFF")

    def test_skip_grpc(self):
        _, cmds = self._run(["--iface", "eth0", "--skip-grpc"])
        names = [os.path.basename(c[1]) for c in cmds]
        self.assertNotIn("server.py", names)
        self.assertIn("reporter.py", names)
        self.assertIn("webui.py", names)

    def test_reporter_and_webui_start_by_default(self):
        _, cmds = self._run(["--iface", "eth0", "--skip-grpc",
                             "--device-id", "dev-1", "--hostname", "diy-key-test"])
        by_name = {os.path.basename(c[1]): c for c in cmds}
        for name in ("reporter.py", "webui.py"):
            self.assertIn(name, by_name)
            args = by_name[name]
            self.assertEqual(args[args.index("--state-dir") + 1], self.d)
            self.assertEqual(args[args.index("--device-id") + 1], "dev-1")
            self.assertEqual(args[args.index("--hostname") + 1], "diy-key-test")
            self.assertNotIn("--mac", args)
        self.assertIn("--bind-ip", by_name["reporter.py"])

    def test_reporter_exit_keeps_the_device_running(self):
        procs = {}

        def make_proc(cmd):
            p = mock.MagicMock()
            p.pid = len(procs) + 100
            name = os.path.basename(cmd[1])
            p.poll.return_value = 1 if name == "reporter.py" else None
            procs[name] = p
            return p

        ticks = iter([None, None, KeyboardInterrupt()])

        def sleep(_):
            tick = next(ticks)
            if tick:
                raise tick

        rc, _ = self._run(["--iface", "eth0", "--skip-grpc"], make_proc=make_proc,
                          sleep=sleep)
        self.assertEqual(rc, 0)  # stopped by Ctrl-C, not by the reporter's exit
        procs["ucp4_client.py"].terminate.assert_called_once()
        procs["reporter.py"].terminate.assert_not_called()

    def test_reporter_can_be_disabled(self):
        _, cmds = self._run(["--iface", "eth0", "--skip-grpc"],
                            env={"DIYKEY_ORCHESTRATOR": "0"})
        names = [os.path.basename(c[1]) for c in cmds]
        self.assertNotIn("reporter.py", names)
        self.assertIn("webui.py", names)

    def test_webui_can_be_disabled(self):
        _, cmds = self._run(["--iface", "eth0", "--skip-grpc"],
                            env={"DIYKEY_WEBUI": "0"})
        names = [os.path.basename(c[1]) for c in cmds]
        self.assertIn("reporter.py", names)
        self.assertNotIn("webui.py", names)

    def test_fallback_from_cli(self):
        _, cmds = self._run(["--iface", "eth0", "--skip-grpc",
                             "--fallback-host-port", "192.0.2.5:7442"])
        wss = [c for c in cmds if os.path.basename(c[1]) == "ucp4_client.py"][0]
        self.assertEqual(wss[wss.index("--fallback-host-port") + 1], "192.0.2.5:7442")

    def test_old_guid_flag_is_accepted_and_not_passed_on(self):
        # Older systemd units and launchd plists still pass --guid.
        rc, cmds = self._run(["--iface", "eth0", "--skip-grpc",
                              "--guid", "00000000-0000-4000-8000-000000000002"])
        self.assertEqual(rc, 1)
        for cmd in cmds:
            self.assertNotIn("--guid", cmd)

    def test_no_fallback_when_console_unset(self):
        # diykey.cfg ships with a blank console host: never hardcode one.
        _, cmds = self._run(["--iface", "eth0", "--skip-grpc"])
        wss = [c for c in cmds if os.path.basename(c[1]) == "ucp4_client.py"][0]
        self.assertNotIn("--fallback-host-port", wss)


class TestStageArgParsers(unittest.TestCase):
    """Every stage run_all starts must accept --config/--debug. The other four
    are covered indirectly by TestStageWiring's argv assertions; model_server is
    the one that previously lacked the common flags, so it gets a direct test."""

    def test_model_server_accepts_common_flags(self):
        stage_dir = os.path.join(_ROOT, "stage4_modelserver")
        if stage_dir not in sys.path:
            sys.path.insert(0, stage_dir)
        import model_server  # noqa: E402

        with mock.patch.object(model_server.http.server, "ThreadingHTTPServer") as srv, \
                mock.patch.object(model_server.sys, "argv", [
                    "model_server.py", "--config", os.path.join(self.tmp, "none.cfg"),
                    "--debug", "--bind-ip", "127.0.0.1", "--port", "17789"]):
            model_server.main()
        srv.return_value.serve_forever.assert_called_once()

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, True))


if __name__ == "__main__":
    unittest.main()
