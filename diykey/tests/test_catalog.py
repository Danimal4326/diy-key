# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for the web UI settings catalog."""
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _path in (_ROOT, os.path.join(_ROOT, "stage7_webui")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import catalog  # noqa: E402


class TestCatalog(unittest.TestCase):
    def test_twelve_modules_and_unique_keys(self):
        self.assertEqual(len(catalog.MODULES), 12)
        keys = [spec["key"] for spec in catalog.SETTINGS.values()]
        self.assertEqual(len(keys), len(set(keys)))
        for module in catalog.MODULES:
            for spec in module["settings"]:
                self.assertIn(spec["key"], catalog.SETTINGS)

    def test_module_state_and_readiness(self):
        values = {
            "DIYKEY_RAM_MODEL": "/models/detector.onnx",
            "DIYKEY_CLIP_MODEL": "",
            "DIYKEY_FACE_ENHANCE_MODEL": "",
            "DIYKEY_VLM": "openai",
            "DIYKEY_VLM_URL": "http://127.0.0.1:8000/v3/chat/completions",
            "DIYKEY_STT": "off",
            "DIYKEY_REID_MODEL": "",
        }
        rows = {row["id"]: row for row in catalog.describe_modules(values)}
        self.assertTrue(rows["tags"]["on"])
        self.assertTrue(rows["tags"]["ready"])
        self.assertTrue(rows["ssv"]["on"])
        self.assertTrue(rows["face"]["on"])
        self.assertFalse(rows["enhance"]["ready"])
        self.assertFalse(rows["reid"]["on"])
        self.assertTrue(rows["vlm"]["on"])
        self.assertTrue(rows["vlm"]["ready"])
        self.assertFalse(rows["stt"]["on"])

    def test_boolean_defaults_are_effective(self):
        rows = {row["id"]: row for row in catalog.describe_modules({})}
        person = next(s for s in rows["ssv"]["settings"]
                      if s["key"] == "DIYKEY_PERSON_REID")
        self.assertTrue(person["set"])
        deep = next(s for s in rows["vlm"]["settings"] if s["key"] == "DIYKEY_DEEP_MODE")
        self.assertFalse(deep["set"])
        self.assertTrue(rows["face"]["on"])       # flags default on
        self.assertFalse(rows["tags"]["on"])      # a path is required
        scale = next(s for s in rows["enhance"]["settings"]
                     if s["key"] == "DIYKEY_FACE_ENHANCE_SCALE")
        self.assertEqual(scale["value"], "2")
        self.assertFalse(scale["set"])

    def test_validate_bool_int_float_select(self):
        self.assertEqual(catalog.validate("DIYKEY_FACE", "off"), ("0", ""))
        self.assertEqual(catalog.validate("DIYKEY_FACE", "yes"), ("1", ""))
        self.assertEqual(catalog.validate("DIYKEY_FACE", True), ("1", ""))
        self.assertEqual(catalog.validate("DIYKEY_FACE_MIN_PX", "64"), ("64", ""))
        self.assertIn("at least", catalog.validate("DIYKEY_FACE_MIN_PX", "-1")[1])
        self.assertEqual(catalog.validate("DIYKEY_VERIFY_OVERRIDE", "0.85"),
                         ("0.85", ""))
        self.assertIn("number", catalog.validate("DIYKEY_VERIFY_OVERRIDE", "high")[1])
        self.assertIn("finite", catalog.validate("DIYKEY_VERIFY_OVERRIDE", "nan")[1])
        self.assertEqual(catalog.validate("DIYKEY_FACE_ENHANCE_SCALE", "3"), ("3", ""))
        self.assertIn("one of", catalog.validate("DIYKEY_FACE_ENHANCE_SCALE", "9")[1])
        self.assertEqual(catalog.validate("DIYKEY_VLM", "openai"), ("openai", ""))
        self.assertIn("one of", catalog.validate("DIYKEY_VLM", "claude")[1])

    def test_validate_paths_urls_and_secrets(self):
        self.assertEqual(catalog.validate("DIYKEY_RAM_MODEL", "/models/a b.onnx"),
                         ("/models/a b.onnx", ""))
        self.assertIn("safely", catalog.validate("DIYKEY_RAM_MODEL", "/models/a#b")[1])
        self.assertEqual(catalog.validate("DIYKEY_STT_URL", "http://127.0.0.1:8001/x"),
                         ("http://127.0.0.1:8001/x", ""))
        self.assertIn("http", catalog.validate("DIYKEY_STT_URL", "file:///etc/passwd")[1])
        self.assertEqual(catalog.validate("DIYKEY_STT_API_KEY", "sk-abc_123"),
                         ("sk-abc_123", ""))
        self.assertIn("token", catalog.validate("DIYKEY_STT_API_KEY", "a b")[1])
        self.assertEqual(catalog.validate("DIYKEY_PACKAGE_CAMERAS", "a1,b2"), ("a1,b2", ""))
        self.assertIn("comma", catalog.validate("DIYKEY_PACKAGE_CAMERAS", "a b")[1])
        self.assertIn("unknown", catalog.validate("DIYKEY_NOPE", "1")[1])


if __name__ == "__main__":
    unittest.main()
