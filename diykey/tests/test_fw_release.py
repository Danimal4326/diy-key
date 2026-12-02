# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for core/fw_release.py."""
import os
import shutil
import sys
import tempfile
import threading
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import config, fw_release  # noqa: E402


def _feed(*entries):
    return {"_embedded": {"firmware": [
        {"version": version, "channel": channel, "product": "AI-Key", "platform": "OrinNX256"}
        for version, channel in entries]}}


class TestVersionOrdering(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(fw_release.parse_version("v2.2.8"), (2, 2, 8))
        self.assertEqual(fw_release.parse_version("2.2.8"), (2, 2, 8))
        for bad in (None, "", "v", "2.2.x", "beta"):
            self.assertIsNone(fw_release.parse_version(bad), bad)

    def test_numeric_not_lexical(self):
        self.assertGreater(fw_release.parse_version("v2.2.10"), fw_release.parse_version("v2.2.8"))
        feed = _feed(("v2.2.8", "release"), ("v2.2.10", "release"), ("v2.0.11", "release"))
        self.assertEqual(fw_release.latest_release(feed), "2.2.10")

    def test_release_channel_only(self):
        feed = _feed(("v2.2.8", "release"), ("v2.3.0", "beta"), ("v2.4.0", "rc"))
        self.assertEqual(fw_release.latest_release(feed), "2.2.8")

    def test_unusable_feed(self):
        for feed in (None, [], {}, {"_embedded": None}, {"_embedded": {"firmware": None}},
                     _feed(("v2.3.0", "beta")), _feed(("latest", "release"))):
            self.assertIsNone(fw_release.latest_release(feed), feed)


class TestSettle(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)
        self.cfg_path = os.path.join(self.d, "diykey.cfg")  # absent: nothing set in a file
        self.cfg = dict(config.DEFAULTS)
        self.fetch = mock.Mock(return_value=_feed(("v2.2.8", "release"), ("v2.2.10", "release")))

    def _settle(self, env=None):
        return fw_release.settle_fw_version(self.cfg, self.d, self.cfg_path, env or {},
                                            fetch=self.fetch, timeout=1)

    def test_new_instance_pins_latest_once(self):
        with mock.patch.object(config, "pin_fw_version", wraps=config.pin_fw_version) as pin:
            self.assertEqual(self._settle(), "2.2.10")
            self.assertEqual(self._settle(), "2.2.10")
        self.assertEqual(config.pinned_fw_version(self.d), "2.2.10")
        self.fetch.assert_called_once()
        pin.assert_called_once_with(self.d, "2.2.10")
        self.assertEqual(config.effective_discovery_fw_version(self.cfg, self.d),
                         "aikey.rk3588.v2.2.10.0.emu.260901.0000")

    def test_failure_keeps_default_without_pin(self):
        for error in (OSError("unreachable"), TimeoutError("slow"), ValueError("bad json")):
            self.fetch.side_effect = error
            with self.assertLogs(fw_release.log, "WARNING"):
                self.assertEqual(self._settle(), self.cfg["fw_version"])
            self.assertIsNone(config.pinned_fw_version(self.d))

    def test_feed_without_release_keeps_default(self):
        self.fetch.return_value = _feed(("v9.9.9", "beta"))
        self.assertEqual(self._settle(), self.cfg["fw_version"])
        self.assertIsNone(config.pinned_fw_version(self.d))

    def test_hung_lookup_times_out(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        self.fetch.side_effect = lambda timeout: gate.wait(30)
        # join returns at once, as it would after the deadline with the lookup still hanging.
        with mock.patch.object(fw_release.threading.Thread, "join") as join:
            self.assertEqual(self._settle(), self.cfg["fw_version"])
        join.assert_called_once_with(2)
        self.assertIsNone(config.pinned_fw_version(self.d))

    def test_existing_pin_is_kept(self):
        config.pin_fw_version(self.d, "2.2.6")
        self.assertEqual(self._settle(), "2.2.6")
        self.fetch.assert_not_called()
        self.assertEqual(config.pinned_fw_version(self.d), "2.2.6")

    def test_explicit_env_wins(self):
        self.cfg["fw_version"] = "2.1.3"
        self.assertEqual(self._settle({"DIYKEY_FW_VERSION": "2.1.3"}), "2.1.3")
        self.fetch.assert_not_called()
        self.assertIsNone(config.pinned_fw_version(self.d))

    def test_explicit_cfg_file_wins(self):
        with open(self.cfg_path, "w") as f:
            f.write("[identity]\nfw_version = 2.1.3\n")
        self.cfg["fw_version"] = "2.1.3"
        self.assertEqual(self._settle(), "2.1.3")
        self.fetch.assert_not_called()
        self.assertIsNone(config.pinned_fw_version(self.d))

    def test_commented_cfg_entry_is_not_explicit(self):
        with open(self.cfg_path, "w") as f:
            f.write("[identity]\n# fw_version = 2.1.3\n")
        self.assertEqual(self._settle(), "2.2.10")

    def test_adopted_instance_keeps_its_version(self):
        config.write_adopt_state(self.d, {"token": "t"})
        self.assertEqual(self._settle(), fw_release.PREVIOUS_DEFAULT)
        self.fetch.assert_not_called()
        self.assertEqual(config.pinned_fw_version(self.d), fw_release.PREVIOUS_DEFAULT)

    def test_lookup_switch_off(self):
        for off in ("0", "false", "off"):
            self.assertEqual(self._settle({"DIYKEY_FW_LOOKUP": off}), self.cfg["fw_version"])
        self.fetch.assert_not_called()
        self.assertIsNone(config.pinned_fw_version(self.d))


if __name__ == "__main__":
    unittest.main()
