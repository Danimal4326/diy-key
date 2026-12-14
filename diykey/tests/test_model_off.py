# SPDX-License-Identifier: AGPL-3.0-or-later
"""A model setting set to an off value (0/off/false/no) is off: nothing loads it as a path.

DIYKEY_RAM_MODEL is both the detector's path and the switch that hides Recognize Anything,
retroactive processing and reverification, so "0" must hide those flags without the tagger
trying to open a file called "0". The other model paths turn their feature on by being set;
the same values turn them off.
"""
import os
import sys
import types
import unittest
from unittest import mock


from diykey.core import config
from diykey.ai import clip_embed
from diykey.ai import e5_embed
from diykey.ai import package_detect
from diykey.ai import ram_tagger
from diykey.ai import reid_model
from diykey.ai import rerank_server
from diykey.protocol.ucp4 import client as ucp4_client
from diykey.ai.handlers import warmup
from diykey.protocol.ucp4 import flags as feature_flags

OFF = ("0", "off", "OFF", "false", "no", " 0 ")


def _env(**values):
    """os.environ without any DIYKEY_*MODEL / DIYKEY_CLIP setting, plus values."""
    clean = {k: v for k, v in os.environ.items()
             if not (k.startswith("DIYKEY_") and (k.endswith("_MODEL") or k == "DIYKEY_CLIP"))}
    clean.update(values)
    return mock.patch.dict(os.environ, clean, clear=True)


class _Case(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(config, "_off_logged", set())
        patcher.start()
        self.addCleanup(patcher.stop)


class TestModelPath(_Case):
    def test_unset_and_blank_are_empty_and_quiet(self):
        with self.assertNoLogs("diykey.config"):
            self.assertEqual(config.model_path("DIYKEY_X_MODEL", {}), "")
            self.assertEqual(config.model_path("DIYKEY_X_MODEL", {"DIYKEY_X_MODEL": "  "}), "")

    def test_off_values_are_empty(self):
        for value in OFF:
            self.assertEqual(config.model_path("DIYKEY_X_MODEL", {"DIYKEY_X_MODEL": value}), "",
                             value)

    def test_off_is_logged_once_per_key(self):
        env = {"DIYKEY_X_MODEL": "0", "DIYKEY_Y_MODEL": "off"}
        with self.assertLogs("diykey.config", level="INFO") as logs:
            for _ in range(3):
                config.model_path("DIYKEY_X_MODEL", env, what="X")
                config.model_path("DIYKEY_Y_MODEL", env, what="Y")
        self.assertEqual(len(logs.output), 2)
        self.assertIn("X turned off by DIYKEY_X_MODEL=0", logs.output[0])
        self.assertIn("Y turned off by DIYKEY_Y_MODEL=off", logs.output[1])

    def test_path_is_kept_and_expanded(self):
        env = {"DIYKEY_X_MODEL": " /m/model.onnx ", "DIYKEY_Y_MODEL": "~/m.onnx"}
        self.assertEqual(config.model_path("DIYKEY_X_MODEL", env), "/m/model.onnx")
        self.assertEqual(config.model_path("DIYKEY_Y_MODEL", env),
                         os.path.expanduser("~/m.onnx"))

    def test_switched_off(self):
        self.assertFalse(config.switched_off(None))
        self.assertFalse(config.switched_off("1"))
        self.assertFalse(config.switched_off("/m.onnx"))
        for value in OFF + ("",):
            self.assertTrue(config.switched_off(value), value)


class TestRamModelOff(_Case):
    RAM_FLAGS = ("supportRecognizeAnything", "supportRetroactiveProcessing")

    def setUp(self):
        super().setUp()
        for name, value in (("_tagger", None), ("_tagger_warned", False)):
            patcher = mock.patch.object(warmup, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_off_hides_flags_and_loads_nothing(self):
        for value in OFF:
            flags = feature_flags._feature_flags({"DIYKEY_RAM_MODEL": value})
            for name in self.RAM_FLAGS:
                self.assertFalse(flags[name]["enabled"], (value, name))
        with _env(DIYKEY_RAM_MODEL="0"), \
                mock.patch.object(ram_tagger, "RamTagger") as load, \
                self.assertLogs(level="INFO") as logs:
            self.assertIsNone(warmup._get_tagger())
            self.assertIsNone(warmup._get_tagger())
        load.assert_not_called()
        self.assertEqual([line for line in logs.output if "DIYKEY_RAM_MODEL" in line],
                         ["INFO:diykey.config:RAM tagging turned off by DIYKEY_RAM_MODEL=0"])

    def test_off_is_missing_for_advanced_alarms(self):
        env = {"DIYKEY_CLIP": "1", "DIYKEY_RAM_MODEL": "0", "DIYKEY_RAM_TAGS": "/t.csv"}
        self.assertEqual(ucp4_client.advanced_alarm_gaps(env), ["DIYKEY_RAM_MODEL"])

    def test_unset_still_advertises_and_warns(self):
        flags = feature_flags._feature_flags({})
        for name in self.RAM_FLAGS:
            self.assertTrue(flags[name]["enabled"], name)
        with _env(), mock.patch.object(ram_tagger, "RamTagger") as load, \
                self.assertLogs("diykey.ucp4", level="WARNING") as logs:
            self.assertIsNone(warmup._get_tagger())
        load.assert_not_called()
        self.assertIn("DIYKEY_RAM_MODEL is unset", logs.output[0])

    def test_path_loads(self):
        tagger = object()
        with _env(DIYKEY_RAM_MODEL="/m/yolo.onnx", DIYKEY_MODELD_MODE="off"), \
                mock.patch.object(ram_tagger, "RamTagger", return_value=tagger) as load:
            self.assertIs(warmup._get_tagger(), tagger)
        load.assert_called_once_with("/m/yolo.onnx", remote=None, find=None,
                                     fallback_local=False)
        self.assertTrue(feature_flags._feature_flags(
            {"DIYKEY_RAM_MODEL": "/m/yolo.onnx"})["supportRecognizeAnything"]["enabled"])


class TestRamPlusModelOff(_Case):
    def _tagger(self, **env):
        session = mock.Mock()
        session.get_inputs.return_value = [types.SimpleNamespace(name="images",
                                                                 shape=[1, 3, 320, 320])]
        session.get_modelmeta.return_value.custom_metadata_map = {}
        with _env(**env), mock.patch.object(ram_tagger.ov_session, "session",
                                            return_value=session), \
                mock.patch.object(ram_tagger, "RamPlus") as plus:
            tagger = ram_tagger.RamTagger("/m/yolo.onnx")
        return tagger, plus

    def test_off_loads_no_ram_plus(self):
        for value in OFF:
            tagger, plus = self._tagger(DIYKEY_RAM_PLUS_MODEL=value)
            plus.assert_not_called()
            self.assertIsNone(tagger.plus, value)

    def test_unset_and_path_unchanged(self):
        tagger, plus = self._tagger()
        plus.assert_not_called()
        self.assertIsNone(tagger.plus)
        tagger, plus = self._tagger(DIYKEY_RAM_PLUS_MODEL="/m/ram_plus.onnx")
        plus.assert_called_once_with("/m/ram_plus.onnx")
        self.assertIs(tagger.plus, plus.return_value)


class TestClipModelOff(_Case):
    def test_off_does_not_turn_clip_on(self):
        for value in OFF:
            self.assertFalse(clip_embed.enabled({"DIYKEY_CLIP_MODEL": value}), value)
        self.assertTrue(clip_embed.enabled({"DIYKEY_CLIP_MODEL": "/m/clip"}))
        self.assertFalse(clip_embed.enabled({}))

    def test_off_skips_openvino(self):
        # DIYKEY_CLIP=1 with the export turned off goes straight to open_clip.
        with _env(DIYKEY_CLIP="1", DIYKEY_CLIP_MODEL="0"), \
                mock.patch.object(clip_embed, "_model", None), \
                mock.patch.object(clip_embed, "_model_key", None), \
                mock.patch.object(clip_embed, "_load_openvino") as ov, \
                mock.patch.dict(sys.modules, {"open_clip": None}), \
                self.assertLogs("diykey.clip", level="WARNING"):
            self.assertIsNone(clip_embed._load())
        ov.assert_not_called()

    def test_path_uses_openvino(self):
        with _env(DIYKEY_CLIP_MODEL="/m/clip"), \
                mock.patch.object(clip_embed, "_model", None), \
                mock.patch.object(clip_embed, "_model_key", None), \
                mock.patch.object(clip_embed, "_load_openvino",
                                  return_value=mock.Mock(description="CPU")) as ov:
            self.assertIs(clip_embed._load(), ov.return_value)
        ov.assert_called_once_with("/m/clip")

    def test_image_search_flag_still_follows_diykey_clip(self):
        # Advertising is DIYKEY_CLIP's job; the model path only says whether CLIP runs.
        flags = feature_flags._feature_flags({"DIYKEY_CLIP_MODEL": "0"})
        self.assertTrue(flags["supportImageSearch"]["enabled"])


class TestReidModelOff(_Case):
    def test_off_is_disabled_and_loads_nothing(self):
        import numpy as np
        crop = np.zeros((256, 128, 3), np.uint8)
        for value in OFF:
            with _env(DIYKEY_REID_MODEL=value), \
                    mock.patch.object(reid_model, "_load") as load:
                self.assertFalse(reid_model.enabled(), value)
                self.assertIsNone(reid_model.embed_raw(crop))
            load.assert_not_called()

    def test_unset_and_path(self):
        with _env():
            self.assertFalse(reid_model.enabled())
        with _env(DIYKEY_REID_MODEL="/m/osnet.onnx"):
            self.assertTrue(reid_model.enabled())
            self.assertEqual(reid_model.model_path(), "/m/osnet.onnx")


class TestSessionSearchModelsOff(_Case):
    def test_e5_off(self):
        for value in OFF:
            env = {"DIYKEY_E5_MODEL": value}
            self.assertFalse(e5_embed.enabled(env), value)
            self.assertEqual(e5_embed.model_path(env), "")
        self.assertTrue(e5_embed.enabled({"DIYKEY_E5_MODEL": "/m/e5"}))
        self.assertFalse(e5_embed.enabled({}))

    def test_rerank_off_does_not_serve(self):
        for value in OFF:
            self.assertFalse(rerank_server.enabled({"DIYKEY_RERANK_MODEL": value}), value)
        with _env(DIYKEY_RERANK_MODEL="0"), \
                mock.patch.object(rerank_server, "make_server") as make:
            self.assertIsNone(rerank_server.start())
        make.assert_not_called()
        self.assertTrue(rerank_server.enabled({"DIYKEY_RERANK_MODEL": "/m/rerank"}))
        self.assertFalse(rerank_server.enabled({}))


class TestPackageModelOff(_Case):
    def test_off_builds_no_detector(self):
        for value in OFF:
            self.assertFalse(package_detect.enabled({"DIYKEY_PACKAGE_MODEL": value}), value)
            with _env(DIYKEY_PACKAGE_MODEL=value), \
                    mock.patch.object(package_detect, "Detector") as det:
                self.assertIsNone(package_detect.detector())
            det.assert_not_called()
        self.assertTrue(package_detect.enabled({"DIYKEY_PACKAGE_MODEL": "/m/owl.onnx"}))


if __name__ == "__main__":
    unittest.main()
