# SPDX-License-Identifier: AGPL-3.0-or-later
"""clip_embed's OpenVINO path: tokenizer and preprocessing against open_clip's own output
(fixtures/clip_golden.json, from open_clip 4.2.2 in the diy-key:clip-proto image), backend
choice and fallback with openvino faked, and the feature flags without torch.

The tokenizer goldens need open_clip's BPE vocab: CLIP_TEST_VOCAB=<bpe_simple_vocab_16e6.txt.gz>,
or open_clip installed. The preprocessing goldens need Pillow."""
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_ROOT, os.path.join(_ROOT, "stage3_wss")):
    if p not in sys.path:
        sys.path.insert(0, p)

import clip_embed as ce  # noqa: E402
from core import config  # noqa: E402
import clip_tokenizer  # noqa: E402
import ucp4_client  # noqa: E402

with open(os.path.join(_HERE, "fixtures", "clip_golden.json"), encoding="utf-8") as _f:
    GOLDEN = json.load(_f)
HAS_PIL = importlib.util.find_spec("PIL") is not None


def _vocab():
    path = os.environ.get("CLIP_TEST_VOCAB")
    if path:
        return path
    spec = importlib.util.find_spec("open_clip")
    if spec and spec.submodule_search_locations:
        path = os.path.join(list(spec.submodule_search_locations)[0],
                            "bpe_simple_vocab_16e6.txt.gz")
        return path if os.path.isfile(path) else None
    return None


VOCAB = _vocab()


def _pattern(h, w):
    y, x = np.mgrid[0:h, 0:w]
    return np.stack([(x * 7 + y * 3) % 256, (x * x + y * 5) % 256, ((x ^ y) * 11) % 256],
                    -1).astype(np.uint8)


@unittest.skipUnless(VOCAB, "no BPE vocab (CLIP_TEST_VOCAB or open_clip)")
class TokenizerGoldenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = clip_tokenizer.SimpleTokenizer(VOCAB)

    def test_matches_open_clip(self):
        for case in GOLDEN["tokens"]:
            want = np.zeros(77, np.int64)
            want[:len(case["ids"])] = case["ids"]
            got = self.tok([case["text"]])
            self.assertEqual(got.shape, (1, 77))
            self.assertEqual(got.dtype, np.int64)
            self.assertEqual(got[0].tolist(), want.tolist(), case["text"])

    def test_overlong_text_ends_with_the_end_token(self):
        got = self.tok(" ".join(["a red car"] * 40))[0]
        self.assertEqual(got[0], self.tok.sot_token_id)
        self.assertEqual(got[-1], self.tok.eot_token_id)


@unittest.skipUnless(HAS_PIL, "needs Pillow")
class PreprocessGoldenTest(unittest.TestCase):
    def test_matches_open_clip_transform_bit_for_bit(self):
        from PIL import Image
        for case in GOLDEN["pixels"]:
            pil = Image.fromarray(_pattern(case["h"], case["w"]))
            x = ce.prepare_image(pil, 224, GOLDEN["mean"], GOLDEN["std"])
            self.assertEqual((x.shape, x.dtype), ((1, 3, 224, 224), np.float32))
            label = f"{case['h']}x{case['w']}"
            self.assertAlmostEqual(float(x.astype(np.float64).sum()), case["sum"], places=3,
                                   msg=label)
            self.assertEqual(hashlib.sha256(x.tobytes()).hexdigest(), case["sha256"], label)


# The fields clip_embed reads, as scripts/model_export/export_clip.py writes them.
MANIFEST = {"embedding": {"dim": 768, "normalized": False},
            "image": {"xml": "clip-vit-l-14-image.xml", "input": "pixel_values",
                      "output": "embeds", "size": 224, "resize": "shortest",
                      "interpolation": "bicubic", "crop": "center", "mode": "RGB",
                      "mean": GOLDEN["mean"], "std": GOLDEN["std"]},
            "text": {"xml": "clip-vit-l-14-text.xml", "input": "input_ids", "output": "embeds",
                     "context_length": 77, "vocab": "bpe_simple_vocab_16e6.txt.gz",
                     "clean": "lower"}}
VOCAB_NAME = MANIFEST["text"]["vocab"]
IMAGE_OUT = np.arange(1, 769, dtype=np.float32)[None]
TEXT_OUT = np.ones((1, 768), np.float32)


class _Type:
    def __init__(self, dtype):
        self.dtype = dtype

    def to_dtype(self):
        return self.dtype

    def to_string(self):
        return self.dtype


class _Port:
    def __init__(self, name, dtype=np.float32):
        self.name, self.dtype = name, dtype

    def get_element_type(self):
        return _Type(self.dtype)


class _Compiled:
    def __init__(self, xml, device, config):
        self.text = xml.endswith(MANIFEST["text"]["xml"])
        self.device, self.config = device, config
        self.feeds = []

    def input(self, name):
        return _Port(name, np.int64 if self.text else np.float32)

    def output(self, name):
        return "out:" + name

    def create_infer_request(self):
        return self

    def infer(self, feed):
        self.feeds.append(feed)
        return {"out:embeds": TEXT_OUT if self.text else IMAGE_OUT}

    def get_property(self, name):
        hint = self.config["INFERENCE_PRECISION_HINT"]
        # Like OpenVINO 2026.4: a str for a model loaded from the cache, a Type otherwise.
        return {"EXECUTION_DEVICES": [self.device],
                "INFERENCE_PRECISION_HINT": hint if "CACHE_DIR" in self.config
                else _Type(hint)}[name]


class _Core:
    devices = ["CPU", "GPU"]
    instances = []

    def __init__(self):
        self.available_devices = list(self.devices)
        self.compiled = []
        _Core.instances.append(self)

    def get_property(self, device, name):
        return {"FULL_DEVICE_NAME": f"Fake {device}",
                "SUPPORTED_PROPERTIES": ["GPU_QUEUE_PRIORITY", "GPU_QUEUE_THROTTLE"]}[name]

    def compile_model(self, xml, device, config):
        c = _Compiled(xml, device, config)
        self.compiled.append(c)
        return c


class _Tokenizer:
    def __init__(self, path, context_length):
        self.path, self.context_length, self.seen = path, context_length, []

    def __call__(self, texts):
        self.seen.extend(texts)
        return np.zeros((len(texts), self.context_length), np.int64)


class OpenVinoBackendTest(unittest.TestCase):
    """openvino faked; torch and open_clip made unimportable, so any torch use fails."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.write_manifest(MANIFEST)
        _Core.devices, _Core.instances = ["CPU", "GPU"], []
        self.ov = mock.MagicMock(Core=_Core)
        self.reset()
        self.addCleanup(self.reset)
        self.addCleanup(self.dir.cleanup)
        for patch in (mock.patch.object(clip_tokenizer, "SimpleTokenizer", _Tokenizer),
                      mock.patch.object(ce, "CACHE_DIR", None)):
            patch.start()
            self.addCleanup(patch.stop)

    def write_manifest(self, manifest):
        with open(os.path.join(self.dir.name, ce.MANIFEST), "w") as f:
            json.dump(manifest, f)

    @staticmethod
    def reset():
        ce._model, ce._model_key = None, None
        ce._label_cache.clear()

    def env(self, **kw):
        env = {k: v for k, v in os.environ.items() if not k.startswith("DIYKEY_")}
        env.update({"DIYKEY_CLIP_MODEL": self.dir.name, **kw})
        return mock.patch.dict(os.environ, env, clear=True)

    def modules(self, openvino=True):
        return mock.patch.dict(sys.modules, {"openvino": self.ov if openvino else None,
                                             "torch": None, "open_clip": None})

    def load(self, **kw):
        with self.env(**kw), self.modules(), self.assertLogs("diykey.clip", "INFO") as logs:
            loaded = ce._load()
        return loaded, logs.output

    def test_model_dir_enables_clip_without_diykey_clip(self):
        with self.env():
            self.assertTrue(ce.enabled())
        with self.env(DIYKEY_CLIP="0"):
            self.assertFalse(ce.enabled())

    def test_cpu_by_default_in_f32_with_one_log_line(self):
        loaded, logs = self.load(DIYKEY_CLIP_FP16="1")
        self.assertIsInstance(loaded, ce.OpenVinoClip)
        core = _Core.instances[-1]
        self.assertEqual([c.device for c in core.compiled], ["CPU", "CPU"])
        self.assertEqual(core.compiled[0].config,
                         {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32",
                          "INFERENCE_NUM_THREADS": config.torch_threads({})})
        self.assertEqual(len(logs), 1)
        self.assertIn("CPU (Fake CPU, f32)", logs[0])

    def test_cpu_threads_follow_the_shared_cap(self):
        self.load(DIYKEY_TORCH_THREADS="3")
        self.assertEqual([c.config["INFERENCE_NUM_THREADS"]
                          for c in _Core.instances[-1].compiled], [3, 3])

    def test_gpu_runs_at_low_priority(self):
        self.load(DIYKEY_CLIP_DEVICE="gpu")
        compiled = _Core.instances[-1].compiled
        self.assertEqual([c.device for c in compiled], ["GPU", "GPU"])
        for c in compiled:
            self.assertEqual(c.config, {"PERFORMANCE_HINT": "LATENCY",
                                        "INFERENCE_PRECISION_HINT": "f32",
                                        "GPU_QUEUE_PRIORITY": "LOW",
                                        "GPU_QUEUE_THROTTLE": "LOW"})

    def test_gpu_f16_is_opt_in(self):
        _, logs = self.load(DIYKEY_CLIP_DEVICE="GPU", DIYKEY_CLIP_FP16="1")
        self.assertEqual(_Core.instances[-1].compiled[0].config["INFERENCE_PRECISION_HINT"], "f16")
        self.assertIn("GPU (Fake GPU, f16, GPU_QUEUE_PRIORITY=LOW, GPU_QUEUE_THROTTLE=LOW)",
                      logs[0])

    def test_compile_cache_for_the_gpu_only(self):
        with mock.patch.object(ce, "CACHE_DIR", "/state/openvino-cache"):
            _, logs = self.load(DIYKEY_CLIP_DEVICE="GPU")
            self.reset()
            self.load()
        gpu, cpu = _Core.instances
        self.assertEqual({c.config.get("CACHE_DIR") for c in gpu.compiled},
                         {"/state/openvino-cache"})
        self.assertEqual({c.config.get("CACHE_DIR") for c in cpu.compiled}, {None})
        self.assertIn("GPU (Fake GPU, f32, GPU_QUEUE_PRIORITY=LOW", logs[0])

    def test_missing_gpu_falls_back_to_cpu_with_one_warning(self):
        _Core.devices = ["CPU"]
        loaded, logs = self.load(DIYKEY_CLIP_DEVICE="GPU")
        self.assertIsInstance(loaded, ce.OpenVinoClip)
        compiled = _Core.instances[-1].compiled
        self.assertEqual([c.device for c in compiled], ["CPU", "CPU"])
        self.assertEqual({c.config.get("INFERENCE_NUM_THREADS") for c in compiled},
                         {config.torch_threads({})})
        warnings = [line for line in logs if line.startswith("WARNING")]
        self.assertEqual(len(warnings), 1)
        self.assertIn("OpenVINO GPU failed", warnings[0])

    def test_without_openvino_one_warning_then_open_clip(self):
        with self.env(), self.modules(openvino=False), \
                self.assertLogs("diykey.clip", "WARNING") as logs:
            self.assertIsNone(ce._load())
        self.assertEqual(len(logs.output), 2)
        self.assertIn("OpenVINO unavailable", logs.output[0])
        self.assertIn("CLIP unavailable", logs.output[1])

    def test_dir_without_manifest_goes_to_open_clip(self):
        os.remove(os.path.join(self.dir.name, ce.MANIFEST))
        with self.env(), self.modules(), self.assertLogs("diykey.clip", "WARNING") as logs:
            self.assertIsNone(ce._load())
        self.assertIn("OpenVINO unavailable", logs.output[0])
        self.assertEqual(_Core.instances, [])

    def test_export_with_other_preprocessing_is_refused(self):
        self.write_manifest({**MANIFEST, "image": {**MANIFEST["image"], "resize": "squash"}})
        with self.env(), self.modules(), self.assertLogs("diykey.clip", "WARNING") as logs:
            self.assertIsNone(ce._load())
        self.assertIn("unsupported export", logs.output[0])
        self.assertEqual(_Core.instances, [])

    def test_no_model_dir_keeps_the_torch_path(self):
        with self.env(DIYKEY_CLIP="1", DIYKEY_CLIP_MODEL=""), self.modules(), \
                self.assertLogs("diykey.clip", "WARNING") as logs:
            self.assertIsNone(ce._load())
        self.assertEqual(len(logs.output), 1)
        self.assertIn("CLIP unavailable", logs.output[0])
        self.assertEqual(_Core.instances, [])

    def test_text_embed_prefix_and_unit_length(self):
        with self.env(), self.modules():
            vec = ce.text_embed("car")
            tok = ce._model.tokenizer
        self.assertEqual(tok.seen, ["a photo of car"])
        self.assertEqual(tok.path, os.path.join(self.dir.name, VOCAB_NAME))
        np.testing.assert_allclose(vec, TEXT_OUT[0] / np.linalg.norm(TEXT_OUT[0]), rtol=1e-6)
        feed = _Core.instances[-1].compiled[1].feeds[0]
        self.assertEqual([(p.name, x.dtype, x.shape) for p, x in feed.items()],
                         [("input_ids", np.int64, (1, 77))])

    def test_tag_blend_uses_the_openvino_text_vector(self):
        image = np.zeros(768, np.float32)
        image[0] = 1.0
        with self.env(), self.modules():
            blended = ce.blend(image.tolist(), ["car", "night"], weight=0.1)
            tok = ce._model.tokenizer
        self.assertEqual(tok.seen, ["a photo of car, night"])
        want = image + 0.1 * TEXT_OUT[0] / np.linalg.norm(TEXT_OUT[0])
        np.testing.assert_allclose(blended, want / np.linalg.norm(want), rtol=1e-6)

    @unittest.skipUnless(HAS_PIL, "needs Pillow")
    def test_image_embed_feeds_the_prepared_image(self):
        bgr = _pattern(120, 80)
        with self.env(), self.modules():
            vec = ce.image_embed(bgr)
        np.testing.assert_allclose(vec, IMAGE_OUT[0] / np.linalg.norm(IMAGE_OUT[0]), rtol=1e-6)
        (port, x), = _Core.instances[-1].compiled[0].feeds[0].items()
        self.assertEqual((port.name, x.dtype, x.shape), ("pixel_values", np.float32,
                                                         (1, 3, 224, 224)))


class ImageSearchFlagTest(unittest.TestCase):
    """supportImageSearch and the Advanced-alarm check with only the OpenVINO export: torch and
    open_clip unimportable, DIYKEY_CLIP unset."""
    REST = {"DIYKEY_RAM_MODEL": "/m.onnx", "DIYKEY_RAM_TAGS": "/t.csv"}

    def check(self, env, on):
        with mock.patch.dict(sys.modules, {"torch": None, "open_clip": None}):
            self.assertEqual(ucp4_client._feature_flags(env)["supportImageSearch"]["enabled"], on)
            self.assertEqual(ce.enabled(env), on)
            self.assertEqual("DIYKEY_CLIP=1" in ucp4_client.advanced_alarm_gaps(env), not on)

    def test_openvino_model_alone_counts(self):
        self.check({"DIYKEY_CLIP_MODEL": "/models/clip", **self.REST}, True)

    def test_explicit_off_wins_over_the_model(self):
        self.check({"DIYKEY_CLIP": "0", "DIYKEY_CLIP_MODEL": "/models/clip", **self.REST}, False)

    def test_diykey_clip_1_unchanged(self):
        self.check({"DIYKEY_CLIP": "1", **self.REST}, True)


if __name__ == "__main__":
    unittest.main()
