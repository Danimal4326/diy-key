# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Model warm-up and the shared tagger (ai/handlers/warmup.py)."""
import os
import unittest
from unittest import mock


from diykey.protocol.ucp4 import client as ucp4_client
from diykey.ai.handlers import warmup

# The service environment must not leak into tests; each test sets what it needs.
for _key in [k for k in os.environ if k.startswith("DIYKEY_")]:
    os.environ.pop(_key, None)


class TestTaggerConfig(unittest.TestCase):
    def test_missing_model_is_reported_once(self):
        clean = {k: v for k, v in os.environ.items() if k != "DIYKEY_RAM_MODEL"}
        with mock.patch.dict(os.environ, clean, clear=True), \
                mock.patch.object(warmup, "_tagger_warned", False):
            with self.assertLogs("diykey.ucp4", level="WARNING") as logs:
                self.assertIsNone(warmup._get_tagger())
                self.assertIsNone(warmup._get_tagger())
        self.assertEqual(len([line for line in logs.output if "RAM tagging disabled" in line]), 1)


class TestFootprint(unittest.TestCase):
    """Warm-up lines say what each model added (live 2026-11-10: 13 GB, 2 MB RSS)."""

    def test_footprint_is_this_process(self):
        mb = warmup._footprint_mb()
        self.assertIsNotNone(mb)
        self.assertGreater(mb, 1)

    def test_note_shows_the_delta_and_total(self):
        with mock.patch.object(warmup, "_footprint_mb", return_value=5200.0):
            self.assertEqual(warmup._mem_note(3500.0), ", +1700 MB (process 5200 MB)")
            self.assertEqual(warmup._mem_note(None), "")

    def test_warm_one_logs_it(self):
        with mock.patch.object(warmup, "_footprint_mb", side_effect=[100.0, 400.0]), \
                self.assertLogs(ucp4_client.log, "INFO") as cm:
            warmup._warm_one("CLIP", lambda: None)
        self.assertRegex(cm.output[0], r"CLIP warm-up took [0-9.]+ s, \+300 MB \(process 400 MB\)")


class TestWarmModels(unittest.TestCase):
    ALL = {"DIYKEY_FACE": "1", "DIYKEY_FACE_ENHANCE": "1", "DIYKEY_LPR": "1"}

    def _run(self, env, on=True, describe=None):
        order = []
        step = lambda name: mock.Mock(side_effect=lambda *a: order.append(name))
        c = warmup  # the warm-up code and the model modules it imports
        infer = step("face")
        with mock.patch.dict(os.environ, env or {}), \
                mock.patch.object(c.clip_embed, "enabled", return_value=on), \
                mock.patch.object(c.clip_embed, "text_embed", step("clip")), \
                mock.patch.object(c.clip_embed, "label_matrix", step("labels")), \
                mock.patch.object(c.vlm_describe, "enabled", return_value=on), \
                mock.patch.object(c.vlm_describe, "describe", describe or step("vlm")), \
                mock.patch.object(c.speech_to_text, "enabled", return_value=on), \
                mock.patch.object(c.speech_to_text, "warm_up", step("stt")), \
                mock.patch.object(c.reid_model, "enabled", return_value=on), \
                mock.patch.object(c.reid_model, "embed", step("reid")), \
                mock.patch.object(c.face_recog._models, "infer_fn", return_value=infer), \
                mock.patch.object(c.face_enhance, "warm_up", step("enhance")), \
                mock.patch.object(c.lpr, "lpr_available", return_value=True), \
                mock.patch.object(c.lpr, "_alpr_reader", step("lpr")), \
                mock.patch.object(c, "_warm_ram_plus", step("ram")):
            c._warm_models()
        return order

    def test_every_enabled_model_with_ram_plus_last(self):
        self.assertEqual(self._run(self.ALL),
                         ["clip", "labels", "vlm", "stt", "reid", "face", "enhance", "lpr",
                          "ram"])

    def test_face_lpr_warm_without_env(self):
        order = self._run({})
        for name in ("face", "enhance", "lpr"):
            self.assertIn(name, order)

    def test_disabled_models_are_skipped(self):
        env = {k: "0" for k in self.ALL}
        self.assertEqual(self._run(env, on=False), ["ram"])

    def test_one_failure_does_not_stop_the_rest(self):
        with self.assertLogs(ucp4_client.log, "WARNING") as cm:
            order = self._run(self.ALL, describe=mock.Mock(side_effect=RuntimeError("x")))
        self.assertIn("VLM warm-up failed", cm.output[0])
        self.assertEqual(order[-1], "ram")
        self.assertIn("reid", order)


class TestWarmRamPlus(unittest.TestCase):
    def test_runs_one_blank_frame_through_ram_plus(self):
        tagger = mock.Mock()
        tagger.plus.SIZE = 384
        with mock.patch.object(warmup, "_get_tagger", return_value=tagger):
            warmup._warm_ram_plus()
        tagger.plus.tags.assert_called_once()
        self.assertEqual(tagger.plus.tags.call_args.args[0].shape, (384, 384, 3))

    def test_nothing_without_ram_plus(self):
        for tagger in (None, mock.Mock(plus=None)):
            with mock.patch.object(warmup, "_get_tagger", return_value=tagger):
                warmup._warm_ram_plus()

    def test_failure_is_only_a_warning(self):
        with mock.patch.object(warmup, "_get_tagger", side_effect=RuntimeError("x")), \
                self.assertLogs(ucp4_client.log, "WARNING"):
            warmup._warm_ram_plus()


if __name__ == "__main__":
    unittest.main()
