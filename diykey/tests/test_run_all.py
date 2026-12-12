# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for run_all.py's stage wiring (no child processes are started)."""
import os
import signal
import tempfile
import unittest
from unittest import mock


from diykey import run_all  # noqa: E402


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
            "DIYKEY_ORCHESTRATOR_KEY": "",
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
        names = [c[2] for c in cmds]
        self.assertEqual(names, ["diykey.protocol.discovery", "diykey.protocol.adopt_http",
                                 "diykey.protocol.ucp4.client",
                                 "diykey.orchestrator.reporter", "diykey.webui.server"])
        self.assertTrue(all(c[1] == "-m" for c in cmds))
        by_name = dict(zip(names, cmds))
        for stage in ("diykey.protocol.discovery", "diykey.protocol.adopt_http", "diykey.protocol.ucp4.client"):
            args = by_name[stage]
            self.assertIn("--state-dir", args)
            self.assertEqual(args[args.index("--state-dir") + 1], self.d)
            self.assertEqual(args[args.index("--mac") + 1], "fixture-mac")
            self.assertIn("--iface", args)


    def test_mac_derived_from_interface_without_flag(self):
        _, cmds = self._run(["--iface", "eth0", "--skip-grpc"])
        wss = [c for c in cmds if c[2] == "diykey.protocol.ucp4.client"][0]
        mac = wss[wss.index("--mac") + 1].replace(":", "").upper()
        self.assertEqual(mac, run_all.config.UBNT_OUI + "DDEEFF")

    def test_hangup_restarts_in_place_with_the_original_environment(self):
        env_file = os.path.join(self.d, "diykey.env")
        with open(env_file, "w") as f:
            f.write("DIYKEY_FACE_MIN_PX=64\n")
        seen = {}

        def running(_argv):
            seen["env"] = os.environ.get("DIYKEY_FACE_MIN_PX")
            proc = mock.MagicMock(pid=1234)
            proc.poll.return_value = None
            return proc

        def hang_up(_seconds):
            os.kill(os.getpid(), signal.SIGHUP)

        for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
            self.addCleanup(signal.signal, sig, signal.getsignal(sig))
        with mock.patch.object(run_all.os, "execve", side_effect=SystemExit) as execve, \
                self.assertRaises(SystemExit):
            self._run(["--iface", "eth0"], make_proc=running, sleep=hang_up,
                      env={"DIYKEY_CONTAINER": "1", "DIYKEY_ENV_FILE": env_file,
                           "DIYKEY_FACE_MIN_PX": "40"})
        self.assertEqual(seen["env"], "64")
        self.assertEqual(execve.call_args.args[2]["DIYKEY_FACE_MIN_PX"], "40")
        self.assertNotIn("DIYKEY_SUPERVISOR_PID", execve.call_args.args[2])

    def test_skip_grpc_is_still_accepted(self):
        # Older units and images pass it; there is no gRPC stub to skip any more.
        _, cmds = self._run(["--iface", "eth0", "--skip-grpc"])
        names = [c[2] for c in cmds]
        self.assertNotIn("diykey.protocol.grpc.server", names)
        self.assertIn("diykey.orchestrator.reporter", names)
        self.assertIn("diykey.webui.server", names)

    def test_reporter_and_webui_start_by_default(self):
        _, cmds = self._run(["--iface", "eth0", "--skip-grpc",
                             "--device-id", "dev-1", "--hostname", "diy-key-test"])
        by_name = {c[2]: c for c in cmds}
        for name in ("diykey.orchestrator.reporter", "diykey.webui.server"):
            self.assertIn(name, by_name)
            args = by_name[name]
            self.assertEqual(args[args.index("--state-dir") + 1], self.d)
            self.assertEqual(args[args.index("--device-id") + 1], "dev-1")
            self.assertEqual(args[args.index("--hostname") + 1], "diy-key-test")
            self.assertNotIn("--mac", args)
        self.assertIn("--bind-ip", by_name["diykey.orchestrator.reporter"])

    def test_reporter_exit_keeps_the_device_running(self):
        procs = {}

        def make_proc(cmd):
            p = mock.MagicMock()
            p.pid = len(procs) + 100
            name = cmd[2]
            p.poll.return_value = 1 if name == "diykey.orchestrator.reporter" else None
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
        procs["diykey.protocol.ucp4.client"].terminate.assert_called_once()
        procs["diykey.orchestrator.reporter"].terminate.assert_not_called()

    def test_reporter_can_be_disabled(self):
        _, cmds = self._run(["--iface", "eth0", "--skip-grpc"],
                            env={"DIYKEY_ORCHESTRATOR": "0"})
        names = [c[2] for c in cmds]
        self.assertNotIn("diykey.orchestrator.reporter", names)
        self.assertIn("diykey.webui.server", names)

    def test_webui_can_be_disabled(self):
        _, cmds = self._run(["--iface", "eth0", "--skip-grpc"],
                            env={"DIYKEY_WEBUI": "0"})
        names = [c[2] for c in cmds]
        self.assertIn("diykey.orchestrator.reporter", names)
        self.assertNotIn("diykey.webui.server", names)

    def test_fallback_from_cli(self):
        _, cmds = self._run(["--iface", "eth0", "--skip-grpc",
                             "--fallback-host-port", "192.0.2.5:7442"])
        wss = [c for c in cmds if c[2] == "diykey.protocol.ucp4.client"][0]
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
        wss = [c for c in cmds if c[2] == "diykey.protocol.ucp4.client"][0]
        self.assertNotIn("--fallback-host-port", wss)


if __name__ == "__main__":
    unittest.main()
