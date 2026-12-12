# SPDX-License-Identifier: AGPL-3.0-or-later
"""reid_model: raw, zero-padded OSNet vectors; ONNX backends; reidEmbed on people only;
segment-video."""
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import cv2
import numpy as np


from diykey.ai import ram_tagger
from diykey.ai import reid_model
from diykey.ai import clip_fetch
from diykey.ai.handlers import segment
from diykey.ai.handlers import warmup
from diykey.protocol.ucp4 import state as ucp4_state
import requests

ENV = {"DIYKEY_REID_MODEL": "/m.pth"}
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_ONNX = importlib.util.find_spec("onnx") is not None
HAS_ORT = importlib.util.find_spec("onnxruntime") is not None


class EmbedTest(unittest.TestCase):
    def test_disabled_without_model(self):
        with mock.patch.dict(os.environ, {"DIYKEY_REID_MODEL": ""}):
            self.assertIsNone(reid_model.embed(np.zeros((8, 8, 3), np.uint8)))

    def test_model_failure_returns_none_instead_of_raising(self):
        def run(x):
            raise RuntimeError("mps oom")

        img = np.zeros((32, 16, 3), np.uint8)
        with mock.patch.dict(os.environ, ENV), \
                mock.patch.object(reid_model, "_load", return_value=run), \
                self.assertLogs("diykey.reid", "WARNING"):
            self.assertIsNone(reid_model.embed(img))

    def test_raw_vector_is_model_native_and_embed_pads_to_1024(self):
        img = np.zeros((32, 16, 3), np.uint8)
        with mock.patch.dict(os.environ, ENV), \
                mock.patch.object(reid_model, "_load",
                                  return_value=lambda x: np.full((1, 512), 0.5, np.float32)):
            raw = reid_model.embed_raw(img)
            padded = reid_model.embed(img)
        self.assertEqual(len(raw), 512)
        self.assertEqual(len(padded), 1024)
        self.assertEqual(padded[512:], [0.0] * 512)

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_padded_to_protect_width_and_not_normalised(self):
        import torch
        model = reid_model._build().eval()
        for m in model.modules():  # a norm large enough to tell raw from unit length
            if isinstance(m, torch.nn.BatchNorm1d):
                torch.nn.init.constant_(m.bias, 5.0)

        def run(x):
            with torch.no_grad():
                return model(torch.from_numpy(x)).numpy()

        img = np.random.default_rng(1).integers(0, 255, (300, 120, 3), np.uint8)
        with mock.patch.dict(os.environ, ENV), \
                mock.patch.object(reid_model, "_load", return_value=run):
            vec = reid_model.embed(img)
        self.assertEqual(len(vec), 1024)
        self.assertEqual(set(vec[512:]), {0.0})
        self.assertGreater(float(np.linalg.norm(vec)), 2.0)  # Protect's limit is L2 20-30


def _expected_input(img):
    rgb = cv2.cvtColor(cv2.resize(img, (128, 256), interpolation=cv2.INTER_LINEAR),
                       cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return x.astype(np.float32).transpose(2, 0, 1)[None]


def _fake_ort(out):
    """An onnxruntime module whose session records what it was given and returns out."""
    seen = {"feeds": []}

    class SessionOptions:
        intra_op_num_threads = 0

    class InferenceSession:
        def __init__(self, path, opts, providers):
            seen.update(path=path, threads=opts.intra_op_num_threads, providers=providers)

        def get_inputs(self):
            return [types.SimpleNamespace(name="images")]

        def run(self, names, feed):
            seen["feeds"].append(feed)
            return [out]

    return types.SimpleNamespace(SessionOptions=SessionOptions,
                                 InferenceSession=InferenceSession), seen


def _fake_openvino(fail=None):
    """An openvino module recording read_model/reshape/compile_model; fail raises in compile."""
    seen = {"feeds": []}

    class Model:
        def reshape(self, shape):
            seen["shape"] = shape

    class Request:
        def infer(self, feed):
            seen["feeds"].append(feed)
            return {0: np.full((1, 512), 2.0, np.float32)}

    class Core:
        def read_model(self, path):
            seen["path"] = path
            return Model()

        def compile_model(self, model, device, config):
            seen.update(device=device, config=config)
            if fail:
                raise fail
            return types.SimpleNamespace(create_infer_request=Request)

    return types.SimpleNamespace(Core=Core), seen


ONNX_ENV = {"DIYKEY_REID_MODEL": "/m/osnet.onnx", "DIYKEY_REID_DEVICE": ""}


class OnnxBackendTest(unittest.TestCase):
    def setUp(self):
        reid_model._loaded, reid_model._loaded_key = None, None
        self.addCleanup(setattr, reid_model, "_loaded", None)
        self.img = np.random.default_rng(3).integers(0, 255, (300, 120, 3), np.uint8)

    def _embed(self, env, modules):
        with mock.patch.dict(os.environ, {**ONNX_ENV, **env}), \
                mock.patch.dict(sys.modules, {"torch": None, **modules}):
            return reid_model.embed_raw(self.img), reid_model.embed(self.img)

    def test_onnx_runs_on_onnxruntime_cpu_without_torch(self):
        ort, seen = _fake_ort(np.arange(512, dtype=np.float32)[None])
        raw, padded = self._embed({}, {"onnxruntime": ort, "openvino": None})
        self.assertEqual(seen["path"], "/m/osnet.onnx")
        self.assertEqual(seen["providers"], ["CPUExecutionProvider"])
        self.assertTrue(1 <= seen["threads"] <= 8)
        self.assertEqual(raw, [float(i) for i in range(512)])
        self.assertEqual(len(padded), 1024)
        self.assertEqual(padded[:512], raw)
        self.assertEqual(set(padded[512:]), {0.0})

    def test_preprocessing_unchanged(self):
        ort, seen = _fake_ort(np.ones((1, 512), np.float32))
        self._embed({}, {"onnxruntime": ort, "openvino": None})
        x = seen["feeds"][0]["images"]
        self.assertEqual(x.shape, (1, 3, 256, 128))
        self.assertEqual(x.dtype, np.float32)
        self.assertTrue(x.flags["C_CONTIGUOUS"])
        np.testing.assert_allclose(x, _expected_input(self.img), rtol=0, atol=1e-6)

    def test_preprocessing_is_rgb_imagenet_normalised(self):
        ort, seen = _fake_ort(np.ones((1, 512), np.float32))
        self.img = np.zeros((40, 20, 3), np.uint8)
        self.img[..., 2] = 255  # pure red in BGR
        self._embed({}, {"onnxruntime": ort, "openvino": None})
        x = seen["feeds"][0]["images"][0]
        np.testing.assert_allclose(x[:, 0, 0], [(1 - 0.485) / 0.229, -0.456 / 0.224,
                                                -0.406 / 0.225], rtol=1e-6)

    def test_openvino_gpu_in_f32_without_cache(self):
        ov, seen = _fake_openvino()
        ort, ort_seen = _fake_ort(np.zeros((1, 512), np.float32))
        raw, padded = self._embed({"DIYKEY_REID_DEVICE": "gpu"},
                                  {"openvino": ov, "onnxruntime": ort})
        self.assertEqual(seen["device"], "GPU")
        self.assertEqual(seen["config"], {"INFERENCE_PRECISION_HINT": "f32",
                                          "GPU_QUEUE_PRIORITY": "LOW", "GPU_QUEUE_THROTTLE": "LOW"})
        self.assertEqual(seen["shape"], [1, 3, 256, 128])
        np.testing.assert_allclose(seen["feeds"][0][0], _expected_input(self.img),
                                   rtol=0, atol=1e-6)
        self.assertNotIn("path", ort_seen)
        self.assertEqual(raw, [2.0] * 512)
        self.assertEqual(len(padded), 1024)

    def test_openvino_npu_gets_no_f32_hint(self):
        ov, seen = _fake_openvino()
        self._embed({"DIYKEY_REID_DEVICE": "NPU"}, {"openvino": ov, "onnxruntime": None})
        self.assertEqual((seen["device"], seen["config"]), ("NPU", {}))
        self.assertEqual(reid_model.where, "OpenVINO NPU f16")

    def test_openvino_cpu_capped_threads(self):
        ov, seen = _fake_openvino()
        self._embed({"DIYKEY_REID_DEVICE": "CPU-OV"}, {"openvino": ov, "onnxruntime": None})
        self.assertEqual(seen["device"], "CPU")
        self.assertEqual(seen["config"]["INFERENCE_PRECISION_HINT"], "f32")
        self.assertTrue(1 <= seen["config"]["INFERENCE_NUM_THREADS"] <= 8)

    def test_falls_back_to_onnxruntime_once_without_openvino(self):
        ort, seen = _fake_ort(np.ones((1, 512), np.float32))
        with self.assertLogs("diykey.reid", "WARNING") as logs:
            raw, _ = self._embed({"DIYKEY_REID_DEVICE": "GPU"},
                                 {"openvino": None, "onnxruntime": ort})
        self.assertEqual(len(raw), 512)
        self.assertEqual(seen["providers"], ["CPUExecutionProvider"])
        self.assertEqual(len(logs.records), 1)
        self.assertIn("OpenVINO GPU unavailable", logs.output[0])

    def test_falls_back_to_onnxruntime_when_the_device_is_missing(self):
        ov, _ = _fake_openvino(fail=RuntimeError("no GPU device"))
        ort, seen = _fake_ort(np.ones((1, 512), np.float32))
        with self.assertLogs("diykey.reid", "WARNING") as logs:
            raw, padded = self._embed({"DIYKEY_REID_DEVICE": "GPU"},
                                      {"openvino": ov, "onnxruntime": ort})
        self.assertEqual((len(raw), len(padded)), (512, 1024))
        self.assertEqual(len(seen["feeds"]), 2)
        self.assertEqual(len(logs.records), 1)

    @unittest.skipUnless(HAS_ONNX and HAS_ORT, "onnx or onnxruntime not installed")
    def test_real_onnxruntime_on_a_tiny_model(self):
        import onnxruntime  # noqa: F401 - imported before patch.dict(sys.modules) snapshots it
        from onnx import TensorProto, helper, numpy_helper
        w = np.random.default_rng(0).standard_normal((3, 512)).astype(np.float32)
        graph = helper.make_graph(
            [helper.make_node("GlobalAveragePool", ["images"], ["pooled"]),
             helper.make_node("Flatten", ["pooled"], ["flat"]),
             helper.make_node("MatMul", ["flat", "w"], ["reid"])],
            "tiny", [helper.make_tensor_value_info("images", TensorProto.FLOAT,
                                                   ["N", 3, 256, 128])],
            [helper.make_tensor_value_info("reid", TensorProto.FLOAT, ["N", 512])],
            [numpy_helper.from_array(w, "w")])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 8
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tiny.onnx")
            with open(path, "wb") as f:
                f.write(model.SerializeToString())
            with mock.patch.dict(os.environ, {**ONNX_ENV, "DIYKEY_REID_MODEL": path}), \
                    mock.patch.dict(sys.modules, {"torch": None, "openvino": None}):
                raw = reid_model.embed_raw(self.img)
                padded = reid_model.embed(self.img)
        want = _expected_input(self.img).mean(axis=(2, 3)) @ w
        np.testing.assert_allclose(raw, want[0], rtol=1e-4, atol=1e-4)
        self.assertEqual(len(padded), 1024)
        self.assertEqual(set(padded[512:]), {0.0})


class FakeTagger:
    def __init__(self, dets=()):
        self.dets = list(dets)

    def tag_frame(self, img, plus=True):
        return []

    def detect(self, img):
        return self.dets


class ThumbnailTest(unittest.TestCase):
    def _tags(self, obj_type):
        img = np.zeros((40, 20, 3), np.uint8)
        objects = [{"trackerID": 7, "keyMomentMs": 1000, "img": img,
                    "hint": {"objectType": obj_type, "confidence": 90}}]
        with mock.patch.object(reid_model, "embed", return_value=[1.5] * 1024) as embed, \
                mock.patch.object(ram_tagger, "tag_crop", return_value=[]), \
                mock.patch.object(ram_tagger.clip_embed, "image_embed", return_value=None), \
                mock.patch.object(ram_tagger.clip_embed, "blend", return_value=None):
            return ram_tagger.thumbnail_tags(FakeTagger(), objects)[0], embed

    def test_person_gets_reid(self):
        entry, embed = self._tags("person")
        self.assertEqual(len(entry["reidEmbed"]), 1024)
        embed.assert_called_once()

    def test_vehicle_does_not(self):
        entry, embed = self._tags("vehicle")
        self.assertNotIn("reidEmbed", entry)
        embed.assert_not_called()


class SegmentTest(unittest.TestCase):
    def test_people_only_in_0_1000_coords(self):
        img = np.zeros((500, 1000, 3), np.uint8)
        tagger = FakeTagger([("person", 0.9, (100, 50, 200, 250)), ("car", 0.9, (0, 0, 9, 9)),
                             ("person", 0.4, (5, 5, 50, 50))])
        with mock.patch.object(reid_model, "embed", return_value=[1.0] * 1024):
            res = segment._segment_results(tagger, img)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["bbox"], [100, 100, 300, 600])
        self.assertEqual(res[0]["objectType"], "person")
        self.assertEqual(res[0]["contours"], [res[0]["contour"]])

    def test_narrows_export_and_posts_results(self):
        post = mock.Mock(return_value=mock.Mock(status_code=200))
        body = {"resUrl": "/up", "payload": {"cameraId": "c", "timestamp": 10000,
                "videoUrl": "/internal/aiprocessors/video/export?start=5000&end=15000&format=ubv"}}
        fetch = mock.Mock(return_value=None)
        with mock.patch.dict(os.environ, ENV), \
                mock.patch.object(ucp4_state, "STATE_DIR", "/tmp/x"), \
                mock.patch.object(warmup, "_get_tagger", return_value=FakeTagger()), \
                mock.patch.object(clip_fetch, "fetch_clip", fetch), \
                mock.patch.object(requests, "post", post):
            segment._segment_video("192.0.2.5", "fcecdaaabbcc", body)
        url = fetch.call_args[0][0]
        self.assertIn("start=9000&end=11000", url)
        self.assertEqual(post.call_args.kwargs["json"], {"error": "Failed to download video"})


if __name__ == "__main__":
    unittest.main()
