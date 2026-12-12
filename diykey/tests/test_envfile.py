# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for the diykey.env reader and writer."""
import os
import tempfile
import unittest
from unittest import mock


from diykey.targets import envfile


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

    def test_cleared_keys_return_to_the_image_default(self):
        image = os.path.join(self.tmp.name, "image.env")
        with open(image, "w") as f:
            f.write("DIYKEY_CLIP=0\n")
        envfile.write(self.path, {"DIYKEY_FACE_MIN_PX": "64", "DIYKEY_CLIP": "1"})
        created = {"DIYKEY_FACE_MIN_PX": "64", "DIYKEY_CLIP": "1", "DIYKEY_LPR_THRESH": "0.7",
                   "DIYKEY_BIND_IP": "192.0.2.9"}
        with mock.patch.object(envfile, "IMAGE_ENV", image):
            self.assertNotIn("DIYKEY_FACE_MIN_PX",
                             envfile.container_changes(created, self.path))
            # The last one is only in the container's environment, not in the file.
            clear = {k: "" for k in ("DIYKEY_FACE_MIN_PX", "DIYKEY_CLIP", "DIYKEY_LPR_THRESH")}
            changed, _ = envfile.write(self.path, clear, mark_cleared=True)
            self.assertEqual(sorted(changed), sorted(clear))
            self.assertEqual(envfile.write(self.path, clear, mark_cleared=True)[0], [])
            changes = envfile.container_changes(created, self.path)
            self.assertEqual({k: changes[k] for k in clear}, {
                "DIYKEY_FACE_MIN_PX": None, "DIYKEY_CLIP": "0", "DIYKEY_LPR_THRESH": None})
            envfile.write(self.path, {"DIYKEY_LPR_THRESH": "0.6"}, mark_cleared=True)
            self.assertEqual(envfile.cleared(self.path), {"DIYKEY_FACE_MIN_PX", "DIYKEY_CLIP"})
            self.assertEqual(envfile.container_changes(created, self.path)["DIYKEY_LPR_THRESH"],
                             "0.6")

    def test_container_keeps_settings_the_console_does_not_own(self):
        with open(self.path, "a") as f:
            f.write("DIYKEY_BIND_IP=192.0.2.1\n")
        self.assertNotIn("DIYKEY_BIND_IP", envfile.container_changes({}, self.path))


if __name__ == "__main__":
    unittest.main()
