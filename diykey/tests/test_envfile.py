# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for the diykey.env reader and writer."""
import os
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _path in (_ROOT, os.path.join(_ROOT, "stage7_webui")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import envfile  # noqa: E402


class TestEnvFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "diykey.env")
        self.text = (
            "# header\n"
            "DIYKEY_FACE=1\n"
            "DIYKEY_RAM_MODEL=/models/a.onnx\n"
            "export DIYKEY_STT=off\n"
            "DIYKEY_FACE_MIN_PX=40\n"
            "DIYKEY_FACE_MIN_PX=64\n"
            "UNKNOWN_KEY=kept\n"
            "\n"
            "DIYKEY_VLM_MODEL=\"a b\"\n"
        )
        with open(self.path, "w") as f:
            f.write(self.text)
        os.chmod(self.path, 0o644)

    def test_parse_and_last_value_wins(self):
        values, _ = envfile.read(self.path)
        self.assertEqual(values["DIYKEY_FACE"], "1")
        self.assertEqual(values["DIYKEY_FACE_MIN_PX"], "64")
        self.assertEqual(values["DIYKEY_STT"], "off")
        self.assertEqual(values["DIYKEY_VLM_MODEL"], "a b")

    def test_write_preserves_comments_and_unknown_keys(self):
        changed, backup = envfile.write(self.path, {
            "DIYKEY_FACE": "0",
            "DIYKEY_FACE_MIN_PX": "80",
            "DIYKEY_CLIP": "1",
        })
        self.assertEqual(sorted(changed),
                         ["DIYKEY_CLIP", "DIYKEY_FACE", "DIYKEY_FACE_MIN_PX"])
        with open(self.path) as f:
            text = f.read()
        self.assertIn("# header", text)
        self.assertIn("UNKNOWN_KEY=kept", text)
        self.assertIn("DIYKEY_FACE=0\n", text)
        self.assertIn("DIYKEY_CLIP=1\n", text)
        self.assertEqual(text.count("DIYKEY_FACE_MIN_PX"), 1)
        self.assertIn("DIYKEY_FACE_MIN_PX=80", text)
        self.assertEqual(os.stat(self.path).st_mode & 0o777, 0o600)
        self.assertTrue(os.path.exists(backup))
        self.assertEqual(os.stat(backup).st_mode & 0o777, 0o600)

    def test_clear_removes_line_and_absent_clear_is_noop(self):
        changed, _ = envfile.write(self.path, {"DIYKEY_FACE": ""})
        self.assertEqual(changed, ["DIYKEY_FACE"])
        with open(self.path) as f:
            self.assertNotIn("DIYKEY_FACE=", f.read())
        changed, backup = envfile.write(self.path, {"DIYKEY_CLIP": ""})
        self.assertEqual(changed, [])
        self.assertEqual(backup, "")

    def test_duplicate_keys_collapse(self):
        envfile.write(self.path, {"DIYKEY_FACE_MIN_PX": "12"})
        with open(self.path) as f:
            text = f.read()
        self.assertEqual(text.count("DIYKEY_FACE_MIN_PX="), 1)

    def test_invalid_values_and_keys(self):
        with self.assertRaises(envfile.EnvError):
            envfile.write(self.path, {"DIYKEY_NOPE": "1"})
        with self.assertRaises(envfile.EnvError):
            envfile.write(self.path, {"DIYKEY_FACE": "maybe"})
        with self.assertRaises(envfile.EnvError):
            envfile.write(self.path, {"DIYKEY_RAM_MODEL": "/a#b"})
        with self.assertRaises(envfile.EnvError):
            envfile.write(self.path, {"DIYKEY_FACE": "1\nEVIL=1"})
        with self.assertRaises(envfile.EnvError):
            envfile.write(self.path, "no")

    def test_bind_mounted_file_is_rewritten_in_place(self):
        with mock.patch.object(envfile.os, "replace",
                               side_effect=OSError(16, "Device or resource busy")):
            changed, _ = envfile.write(self.path, {"DIYKEY_FACE": "0"})
        self.assertEqual(changed, ["DIYKEY_FACE"])
        with open(self.path) as f:
            self.assertIn("DIYKEY_FACE=0\n", f.read())
        self.assertEqual(os.stat(self.path).st_mode & 0o777, 0o600)

    def test_missing_file_is_created(self):
        path = os.path.join(self.tmp.name, "new.env")
        changed, backup = envfile.write(path, {"DIYKEY_FACE": "0"})
        self.assertEqual(changed, ["DIYKEY_FACE"])
        self.assertEqual(backup, "")
        with open(path) as f:
            self.assertIn("DIYKEY_FACE=0", f.read())
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)

    def test_secret_is_masked_in_public_values(self):
        envfile.write(self.path, {"DIYKEY_STT_API_KEY": "sk-secret"})
        with mock.patch.dict(os.environ, {"DIYKEY_CLIP": "0"}, clear=False):
            values, error = envfile.public_values(self.path)
        self.assertEqual(error, "")
        self.assertTrue(values["DIYKEY_STT_API_KEY"]["set"])
        self.assertEqual(values["DIYKEY_STT_API_KEY"]["value"], "")
        self.assertFalse(values["DIYKEY_CLIP"]["from_file"])
        self.assertTrue(values["DIYKEY_CLIP"]["from_env"])
        self.assertEqual(values["DIYKEY_CLIP"]["value"], "0")


if __name__ == "__main__":
    unittest.main()
