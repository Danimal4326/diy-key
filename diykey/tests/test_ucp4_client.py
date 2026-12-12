# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""The ucp4 connection: adopt state, headers, time sync and the reply log (protocol/ucp4/client.py, state.py)."""
import os
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock


from diykey.protocol.ucp4 import client as ucp4_client
from diykey.ai import clip_embed
from diykey.protocol.ucp4 import actions
from diykey.protocol.ucp4 import nl_search_socket
from diykey.protocol.ucp4 import state as ucp4_state
from diykey.protocol.ucp4 import wire
from diykey.core import config

# The service environment must not leak into tests; each test sets what it needs.
for _key in [k for k in os.environ if k.startswith("DIYKEY_")]:
    os.environ.pop(_key, None)
from diykey.tests.ucp4_cases import _StateDirTest, _Stop


class TestAdoptStateWait(_StateDirTest):
    def test_returns_existing_state(self):
        self._adopt()
        state = ucp4_state.wait_for_adopt_state(None, poll_interval=0.01, fallback_after=0.01)
        self.assertEqual(state["token"], "tok")

    def test_falls_back_when_adopted_without_hosts(self):
        config.write_adopt_state(self.d, {"token": "t"})
        state = ucp4_state.wait_for_adopt_state("192.0.2.5:7442", poll_interval=0.01,
                                                fallback_after=0.02)
        self.assertEqual(state, {"hosts": ["192.0.2.5:7442"], "token": None})

    def test_no_fallback_when_state_empty(self):
        config.clear_adopt_state(self.d)
        calls = []
        real_sleep = time.sleep
        def sleep(t):
            calls.append(t)
            if len(calls) > 5:
                config.write_adopt_state(self.d,
                                         {"hosts": ["1.2.3.4:7442"], "token": "n"})
            real_sleep(0)
        with mock.patch.object(time, "sleep", sleep):
            state = ucp4_state.wait_for_adopt_state("192.0.2.5:7442", poll_interval=0.01,
                                                    fallback_after=0.02)
        self.assertEqual(state["hosts"], ["1.2.3.4:7442"])

    def test_factory_reset_clears_state_and_closes(self):
        self._adopt()
        actions._used_tokens.add("tok")
        self.addCleanup(actions._reset_pending.clear)
        nl = mock.Mock()
        with mock.patch.object(nl_search_socket, "_nl_ws", nl):
            for action in ("factoryReset", "restoreDefault"):
                self._adopt()
                self.assertEqual(actions.handle_action(
                    {"action": action}, {}, {}), {})
                self.assertFalse(config.is_adopted(self.d))
        self.assertEqual(actions._used_tokens, set())
        self.assertTrue(actions._reset_pending.is_set())
        nl.close.assert_called()

    def test_consume_closes_after_factory_reset_reply(self):
        self._adopt()
        sent = []
        ws = mock.MagicMock()
        ws.__iter__.return_value = iter([wire.pack_message(
            {"type": "request", "action": "factoryReset", "id": "r1"}, {})])
        ws.send.side_effect = sent.append
        ucp4_client._consume(ws, {})
        self.assertEqual(len(sent), 1)
        ws.close.assert_called_once()
        self.assertFalse(config.is_adopted(self.d))


class TestNoGuid(unittest.TestCase):
    """Protect resolves the AI Key's product guid from UIDB only for a device without one."""

    DEVICE = {"mac_nosep": "fcecdaaabbcc", "type": "UP-AI-KEY", "version": "2.2.6",
              "device_id": "d", "ip": "192.0.2.18", "sysid": "0xa5f0"}

    def test_connect_headers_have_no_guid(self):
        with mock.patch.object(ucp4_state, "build_ssl_context"), \
                mock.patch.object(ucp4_client, "connect", side_effect=_Stop) as connect:
            with self.assertRaises(_Stop):
                ucp4_client.run("192.0.2.1", 7442, "tok", True, dict(self.DEVICE))
        headers = connect.call_args.kwargs["additional_headers"]
        self.assertEqual(headers["X-Sysid"], "0xa5f0")
        self.assertNotIn("x-guid", {k.lower() for k in headers})

    def test_old_guid_flag_is_accepted(self):
        # Older systemd units and launchd plists still pass --guid.
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        for name in ("STATE_DIR", "ADOPT_STATE_FILE", "CERT_PATH", "KEY_PATH"):
            self.addCleanup(setattr, ucp4_state, name, getattr(ucp4_state, name))
        self.addCleanup(setattr, clip_embed, "CACHE_DIR",
                        clip_embed.CACHE_DIR)
        argv = ["the ucp4 client", "--iface", "eth0", "--mac", "FC:EC:DA:00:00:01",
                "--state-dir", d, "--guid", "00000000-0000-4000-8000-000000000002"]
        with mock.patch.object(config, "load_config_and_logging",
                               return_value=dict(config.DEFAULTS)), \
                mock.patch.object(config, "resolve_ip", return_value="192.0.2.18"), \
                mock.patch.object(ucp4_client, "advanced_alarm_gaps", side_effect=_Stop), \
                mock.patch.object(sys, "argv", argv):
            with self.assertRaises(_Stop):  # parsed past argparse, so --guid was accepted
                ucp4_client.main()


class TestSplitHostPort(unittest.TestCase):
    def test_with_port(self):
        self.assertEqual(ucp4_state._split_host_port("192.0.2.5:7442"), ("192.0.2.5", 7442))

    def test_default_port(self):
        self.assertEqual(ucp4_state._split_host_port("192.0.2.5"), ("192.0.2.5", 7442))


class TestTimeSync(unittest.TestCase):
    def setUp(self):
        ucp4_client._time_sync_pending.clear()
        ucp4_client._time_sync_warned = False

    def test_request_shape_and_offset(self):
        ws = mock.Mock()
        ucp4_client._send_time_sync(ws)
        head, body = [r[2] for r in wire.unpack_all_records(ws.send.call_args.args[0])]
        self.assertEqual((head["type"], head["action"]), ("request", "timeSync"))
        self.assertEqual(set(body), {"t0"})
        now = int(time.time() * 1000)
        resp = {"id": head["id"]}
        with self.assertLogs("diykey.ucp4", "INFO") as cm:  # Protect 5 s ahead
            self.assertTrue(ucp4_client._on_time_sync_response(
                resp, {"t0": body["t0"], "t1": now + 5000, "t2": now + 5000}))
        self.assertIn("5.0 s", cm.output[0])
        self.assertFalse(ucp4_client._time_sync_pending)

    def test_other_responses_fall_through(self):
        self.assertFalse(ucp4_client._on_time_sync_response({"id": "x"}, {}))


class TestReplyLog(unittest.TestCase):
    """The reply line a log reader counts error replies from (census.py reads action=(\\S+))."""

    def _replied(self, action, device=None):
        frames = [wire.pack_message({"type": "request", "action": action, "id": "r1"}, {})]
        ws = mock.Mock(send=lambda _b: None)
        ws.__iter__ = lambda self: iter(frames)
        with self.assertLogs("diykey.ucp4", "INFO") as cm, \
                mock.patch.object(actions, "collect_system_metrics", return_value={}):
            ucp4_client._consume(ws, device or {})
        return [m.split(":", 2)[2] for m in cm.output if ">>> replied" in m]

    def test_success_has_error_code_zero(self):
        self.assertEqual(self._replied("locate"),
                         [">>> replied to action=locate id=r1 errorCode=0 body={}"])

    def test_error_reply_carries_its_code(self):
        self.assertEqual(self._replied("bogus"),
                         [">>> replied to action=bogus id=r1 errorCode=-95 body={}"])

    def test_binary_body_is_logged_as_a_size(self):
        [line] = self._replied("getSupportInfo", dict(TestNoGuid.DEVICE))
        self.assertRegex(line, r"^>>> replied to action=getSupportInfo id=r1 errorCode=0 "
                               r"body=<\d+ bytes>$")


if __name__ == "__main__":
    unittest.main()
