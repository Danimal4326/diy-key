# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for adopt_http.py's state handling and cert generation."""
import json
import os
import shutil
import ssl
import stat
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_ROOT, os.path.join(_ROOT, "stage1_http")):
    if p not in sys.path:
        sys.path.insert(0, p)

import adopt_http  # noqa: E402
from core import config  # noqa: E402


class TestPersistAdopt(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)

    def _state(self):
        with open(config.adopt_state_path(self.d)) as f:
            return json.load(f)

    def test_valid_payload_persists(self):
        payload = {"hosts": ["192.0.2.5:7442"], "token": "tok", "protocol": "wss"}
        self.assertTrue(adopt_http.persist_adopt(self.d, payload))
        self.assertEqual(self._state(), payload)
        self.assertEqual(stat.S_IMODE(os.stat(config.adopt_state_path(self.d)).st_mode), 0o600)

    def test_token_only_is_accepted(self):
        self.assertTrue(adopt_http.persist_adopt(self.d, {"token": "tok"}))
        self.assertTrue(config.is_adopted(self.d))

    def test_empty_payload_rejected(self):
        self.assertFalse(adopt_http.persist_adopt(self.d, {}))
        self.assertFalse(adopt_http.persist_adopt(self.d, {"hosts": [], "token": ""}))
        self.assertFalse(config.is_adopted(self.d))

    def test_rejected_payload_keeps_existing_state(self):
        adopt_http.persist_adopt(self.d, {"hosts": ["192.0.2.5:7442"], "token": "old"})
        self.assertFalse(adopt_http.persist_adopt(self.d, {"username": "ubnt"}))
        self.assertEqual(config.read_token(self.d), "old")


class TestInfoPayload(unittest.TestCase):
    """GET/POST /api/info: the fields Protect reads before adoption."""

    def _payload(self):
        cfg = {"mac": "02:00:00:00:00:01", "platform": "UP-AI-KEY", "sysid": 0xa5f0,
               "hostname": "diy-key", "fw_version": "2.2.8", "device_id": "d",
               "ip": "192.0.2.18"}
        handler = mock.Mock(server=mock.Mock(diykey_config=cfg))
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        with mock.patch.object(adopt_http, "STATE_DIR", d):
            return adopt_http.Handler._info_payload(handler)

    def test_version_is_sent_for_protects_reader(self):
        info = self._payload()
        self.assertEqual(info["version"], "2.2.8")
        self.assertEqual(info["firmwareVersion"], info["version"])
        self.assertEqual(info["sysid"], "0xa5f0")

    def test_no_guid(self):
        # Protect resolves the AI Key's product guid from UIDB when the device has none.
        self.assertNotIn("guid", self._payload())


class TestOldGuidFlag(unittest.TestCase):
    def test_accepted_and_not_served(self):
        # Older systemd units and launchd plists still pass --guid.
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        self.addCleanup(setattr, adopt_http, "STATE_DIR", adopt_http.STATE_DIR)
        argv = ["adopt_http.py", "--iface", "eth0", "--mac", "FC:EC:DA:00:00:01",
                "--state-dir", d, "--guid", "00000000-0000-4000-8000-000000000002"]
        with mock.patch.object(adopt_http.config, "load_config_and_logging",
                               return_value=dict(config.DEFAULTS)), \
                mock.patch.object(adopt_http.config, "resolve_ip", return_value="192.0.2.18"), \
                mock.patch.object(adopt_http, "ensure_cert", return_value=("c", "k")), \
                mock.patch.object(adopt_http.ssl, "SSLContext"), \
                mock.patch.object(adopt_http, "Server") as server, \
                mock.patch.object(adopt_http.sys, "argv", argv):
            adopt_http.main()
        served = server.return_value
        served.serve_forever.assert_called_once()
        self.assertNotIn("guid", served.diykey_config)
        self.assertEqual(served.diykey_config["mac"], "FCECDA000001")


class TestEnsureCert(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)

    def test_generates_once_and_is_reusable(self):
        cert, key = adopt_http.ensure_cert(self.d)
        self.assertTrue(os.path.exists(cert))
        self.assertTrue(os.path.exists(key))
        self.assertEqual(stat.S_IMODE(os.stat(key).st_mode), 0o600)

        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)  # parses the keypair

        # A second call must not regenerate: the console pins the fingerprint.
        before = os.stat(cert).st_mtime_ns
        adopt_http.ensure_cert(self.d)
        self.assertEqual(os.stat(cert).st_mtime_ns, before)


class TestInfoPoeType(unittest.TestCase):
    """/api/info poeType: Protect reads it while the key is not connected."""

    CFG = {
        "mac": "02:00:00:00:00:01",
        "platform": "UP-AI-KEY",
        "sysid": 0xa5f0,
        "hostname": "diy-key",
        "fw_version": "2.2.6",
        "device_id": "00000000-0000-4000-8000-000000000001",
        "ip": "192.0.2.18",
    }

    def setUp(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        orig = adopt_http.STATE_DIR
        adopt_http.STATE_DIR = d
        self.addCleanup(setattr, adopt_http, "STATE_DIR", orig)

    def _info(self):
        handler = adopt_http.Handler.__new__(adopt_http.Handler)
        handler.server = type("S", (), {"diykey_config": dict(self.CFG)})()
        return handler._info_payload()

    def test_poe_type_matches_get_info(self):
        # Protect's getInfo falls back to /api/info while the key is not connected and
        # stores poeType from either reply; ucp4 getInfo sends 802.3bt.
        self.assertEqual(self._info()["poeType"], "802.3bt")


if __name__ == "__main__":
    unittest.main()
