# SPDX-License-Identifier: AGPL-3.0-or-later
"""ov_session: DIYKEY_ACCEL=openvino gives an OpenVINO adapter for ram_tagger's two models,
anything else (or no openvino / no device) the onnxruntime session. openvino is faked."""
import os
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

import numpy as np


from diykey.ai import ov_session
from diykey.ai import ram_tagger


class Dim:
    def __init__(self, n):
        self.n = n
        self.is_static = n is not None
        self.is_dynamic = n is None

    def get_length(self):
        return self.n


class Shape(list):
    def __init__(self, dims):
        super().__init__(Dim(d) for d in dims)
        self.is_static = all(d is not None for d in dims)
        self.rank = types.SimpleNamespace(is_static=True)


class Port:
    def __init__(self, name, dims):
        self.name, self.dims = name, dims

    def get_any_name(self):
        return self.name

    def get_partial_shape(self):
        return Shape(self.dims)


class Any:
    def __init__(self, v):
        self.v = v

    def astype(self, t):
        return t(self.v)


class Model:
    def __init__(self, inputs, meta):
        self.inputs, self.meta, self.reshaped = inputs, meta, []

    def reshape(self, shapes):
        self.reshaped.append(shapes)
        for p in self.inputs:
            if p.name in shapes:
                p.dims = [None if d == -1 else d for d in shapes[p.name]]

    def has_rt_info(self, path):
        return bool(self.meta)

    def get_rt_info(self):
        return {"framework": {k: Any(v) for k, v in self.meta.items()}}


class Request:
    def __init__(self, compiled):
        self.compiled = compiled

    def infer(self, feed):
        self.compiled.feeds.append(feed)
        return {p: out for p, out in zip(self.compiled.outputs, self.compiled.results)}


class Compiled:
    def __init__(self, model, device, results):
        self.inputs = model.inputs
        self.outputs = [Port(f"out{i}", list(r.shape)) for i, r in enumerate(results)]
        self.device, self.results, self.feeds, self.requests = device, results, [], 0

    def create_infer_request(self):
        self.requests += 1
        return Request(self)

    def output(self, name):
        return next(p for p in self.outputs if p.name == name)

    def get_property(self, key):
        return {"EXECUTION_DEVICES": [self.device + ".0" if self.device == "GPU" else self.device],
                "INFERENCE_PRECISION_HINT": types.SimpleNamespace(
                    to_string=lambda: "f16" if self.device == "GPU" else "f32")}[key]


def fake_openvino(devices=("CPU", "GPU"), dims=(1, 3, 320, 320), meta=None, results=None,
                  name="images", supported=("GPU_QUEUE_PRIORITY", "GPU_QUEUE_THROTTLE")):
    """A stand-in openvino module; .core records what the code asked of it."""
    ov = types.ModuleType("openvino")
    core = mock.Mock()
    core.available_devices = list(devices)
    core.model = Model([Port(name, list(dims))], meta if meta is not None else {})
    core.read_model.return_value = core.model
    res = results if results is not None else [np.arange(6, dtype=np.float32).reshape(1, 2, 3)]
    core.compile_model.side_effect = lambda m, dev, cfg: Compiled(m, dev, res)
    core.get_property.side_effect = lambda dev, key: {
        "SUPPORTED_PROPERTIES": list(supported), "FULL_DEVICE_NAME": "Fake " + dev}[key]
    ov.Core = mock.Mock(return_value=core)
    ov.core = core
    return ov


class SessionSwitchTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        for k in ("DIYKEY_ACCEL", "DIYKEY_OPENVINO_DEVICE"):
            os.environ.pop(k, None)

    def _session(self, ov, provs=("CPUExecutionProvider",)):
        with mock.patch.dict(sys.modules, {"openvino": ov}), \
                mock.patch("onnxruntime.InferenceSession") as ort_session:
            s = ov_session.session("/m/model.onnx", list(provs))
        return s, ort_session

    def test_unset_or_cpu_is_onnxruntime_as_today(self):
        for value in (None, "", "cpu", "auto"):
            if value is None:
                os.environ.pop("DIYKEY_ACCEL", None)
            else:
                os.environ["DIYKEY_ACCEL"] = value
            ov = fake_openvino()
            s, ort_session = self._session(ov, ["CoreMLExecutionProvider", "CPUExecutionProvider"])
            ort_session.assert_called_once_with(
                "/m/model.onnx", providers=["CoreMLExecutionProvider", "CPUExecutionProvider"])
            self.assertIs(s, ort_session.return_value)
            ov.Core.assert_not_called()

    def test_missing_openvino_falls_back_with_one_warning(self):
        os.environ["DIYKEY_ACCEL"] = "openvino"
        with self.assertLogs("diykey.ov", "WARNING") as logs:
            s, ort_session = self._session(None)  # None in sys.modules -> ImportError
        self.assertIs(s, ort_session.return_value)
        ort_session.assert_called_once_with("/m/model.onnx", providers=["CPUExecutionProvider"])
        self.assertEqual(len(logs.records), 1)
        self.assertIn("using onnxruntime", logs.output[0])

    def test_no_gpu_falls_back_with_one_warning(self):
        os.environ["DIYKEY_ACCEL"] = "openvino"
        ov = fake_openvino(devices=["CPU"])
        with self.assertLogs("diykey.ov", "WARNING") as logs:
            s, ort_session = self._session(ov)
        self.assertIs(s, ort_session.return_value)
        ov.core.compile_model.assert_not_called()
        self.assertEqual(len(logs.records), 1)
        self.assertIn("no GPU device", logs.output[0])

    def test_compile_failure_falls_back(self):
        os.environ["DIYKEY_ACCEL"] = "openvino"
        ov = fake_openvino()
        ov.core.compile_model.side_effect = RuntimeError("unsupported op")
        with self.assertLogs("diykey.ov", "WARNING"):
            s, ort_session = self._session(ov)
        self.assertIs(s, ort_session.return_value)

    def test_gpu_by_default_at_low_queue_priority(self):
        os.environ["DIYKEY_ACCEL"] = "OpenVINO"
        ov = fake_openvino()
        with self.assertLogs("diykey.ov", "INFO") as logs:
            s, ort_session = self._session(ov)
        ort_session.assert_not_called()
        self.assertIsInstance(s, ov_session.OpenVinoSession)
        ov.core.compile_model.assert_called_once_with(
            ov.core.model, "GPU", {"GPU_QUEUE_PRIORITY": "LOW", "GPU_QUEUE_THROTTLE": "LOW"})
        self.assertEqual(s.get_providers(), ["OpenVINO:GPU"])
        self.assertEqual(len(logs.records), 1)
        self.assertIn("GPU.0 (Fake GPU.0, f16", logs.output[0])

    def test_throttle_left_out_when_the_plugin_lacks_it(self):
        os.environ["DIYKEY_ACCEL"] = "openvino"
        ov = fake_openvino(supported=["GPU_QUEUE_PRIORITY"])
        self._session(ov)
        ov.core.compile_model.assert_called_once_with(
            ov.core.model, "GPU", {"GPU_QUEUE_PRIORITY": "LOW"})

    def test_device_cpu_is_openvino_on_cpu(self):
        os.environ["DIYKEY_ACCEL"] = "openvino"
        os.environ["DIYKEY_OPENVINO_DEVICE"] = "cpu"
        ov = fake_openvino(devices=["CPU"])
        s, ort_session = self._session(ov)
        ort_session.assert_not_called()
        ov.core.compile_model.assert_called_once_with(ov.core.model, "CPU", {})
        self.assertEqual(s.get_providers(), ["OpenVINO:CPU"])

    def test_npu_names_its_device_in_a_plain_string(self):
        os.environ.update(DIYKEY_ACCEL="openvino", DIYKEY_OPENVINO_DEVICE="NPU")
        for cache, config in ((None, {}), ("/state/cache", {"CACHE_DIR": "/state/cache"})):
            ov = fake_openvino(devices=["CPU", "NPU"])
            compiled = Compiled(ov.core.model, "NPU", [np.zeros((1, 2, 3), np.float32)])
            compiled.get_property = {"EXECUTION_DEVICES": "NPU",
                                     "INFERENCE_PRECISION_HINT": "f16"}.get
            ov.core.compile_model.side_effect = lambda m, dev, cfg, c=compiled: c
            with mock.patch.object(ov_session, "CACHE_DIR", cache):
                s, ort_session = self._session(ov)
            ort_session.assert_not_called()
            ov.core.compile_model.assert_called_once_with(ov.core.model, "NPU", config)
            self.assertEqual(s.description, "NPU (Fake NPU, f16)")


class AdapterTest(unittest.TestCase):
    def test_onnxruntime_calls_ram_tagger_makes(self):
        ov = fake_openvino(meta={"names": "{0: 'person'}", "stride": "32"})
        with mock.patch.dict(sys.modules, {"openvino": ov}):
            s = ov_session.OpenVinoSession("/m/model.onnx", "GPU")
        inp, = s.get_inputs()
        self.assertEqual((inp.name, inp.shape), ("images", [1, 3, 320, 320]))
        self.assertEqual(s.get_modelmeta().custom_metadata_map,
                         {"names": "{0: 'person'}", "stride": "32"})
        x = np.zeros((1, 3, 320, 320), np.float32)
        out = s.run(None, {"images": x})
        self.assertEqual(len(out), 1)
        np.testing.assert_array_equal(out[0], np.arange(6, dtype=np.float32).reshape(1, 2, 3))
        self.assertEqual(len(s.run(["out0"], {"images": x})), 1)
        self.assertEqual(ov.core.model.reshaped, [])

    def test_no_metadata_is_an_empty_map(self):
        ov = fake_openvino(meta={})
        with mock.patch.dict(sys.modules, {"openvino": ov}):
            s = ov_session.OpenVinoSession("/m/model.onnx", "CPU")
        self.assertEqual(s.get_modelmeta().custom_metadata_map, {})

    def test_dynamic_batch_becomes_one_and_keeps_static_size(self):
        ov = fake_openvino(dims=(None, 3, 384, 384))
        with mock.patch.dict(sys.modules, {"openvino": ov}):
            s = ov_session.OpenVinoSession("/m/model.onnx", "GPU")
        self.assertEqual(ov.core.model.reshaped, [{"images": [1, 3, 384, 384]}])
        self.assertEqual(s.get_inputs()[0].shape, [1, 3, 384, 384])

    def test_dynamic_size_stays_dynamic(self):
        ov = fake_openvino(dims=(None, 3, None, None))
        with mock.patch.dict(sys.modules, {"openvino": ov}):
            s = ov_session.OpenVinoSession("/m/model.onnx", "GPU")
        self.assertEqual(ov.core.model.reshaped, [{"images": [1, 3, -1, -1]}])
        self.assertEqual(s.get_inputs()[0].shape, [1, 3, None, None])

    def test_one_infer_request_per_thread(self):
        ov = fake_openvino()
        with mock.patch.dict(sys.modules, {"openvino": ov}):
            s = ov_session.OpenVinoSession("/m/model.onnx", "GPU")
        x = {"images": np.zeros((1, 3, 320, 320), np.float32)}
        s.run(None, x)
        s.run(None, x)
        t = threading.Thread(target=s.run, args=(None, x))
        t.start()
        t.join()
        self.assertEqual(s._model.requests, 2)
        self.assertEqual(len(s._model.feeds), 3)


class RamTaggerOpenVinoTest(unittest.TestCase):
    """Both ram_tagger sessions go through ov_session."""

    def setUp(self):
        patcher = mock.patch.dict(os.environ, {"DIYKEY_ACCEL": "openvino"})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("DIYKEY_OPENVINO_DEVICE", None)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_detector_runs_on_openvino(self):
        out = np.zeros((1, 84, 4), np.float32)
        out[0, :4, 0] = [160, 160, 40, 80]  # cx, cy, w, h on the 320 canvas
        out[0, 4, 0] = 0.9                  # class 0
        ov = fake_openvino(meta={"names": "{0: 'person', 1: 'bicycle'}"}, results=[out])
        with mock.patch.dict(sys.modules, {"openvino": ov}), \
                mock.patch("onnxruntime.InferenceSession",
                           side_effect=AssertionError("onnxruntime used")) as ort_session:
            tagger = ram_tagger.RamTagger(os.path.join(self.tmp.name, "yolo.onnx"), plus_path="")
            dets = tagger.detect(np.zeros((320, 320, 3), np.uint8))
        ort_session.assert_not_called()
        self.assertEqual(tagger.size, 320)
        self.assertEqual(tagger.labels, {0: "person", 1: "bicycle"})
        self.assertEqual([d[0] for d in dets], ["person"])
        self.assertEqual(tagger.session.get_providers(), ["OpenVINO:GPU"])

    def test_ram_plus_runs_on_openvino(self):
        d = self.tmp.name
        with open(os.path.join(d, "ram_plus_tags.txt"), "w") as f:
            f.write("man\nsofa\n")
        with open(os.path.join(d, "ram_plus_thresholds.txt"), "w") as f:
            f.write("0.5\n0.5\n")
        ov = fake_openvino(dims=(1, 3, 384, 384), name="image",
                           results=[np.array([[0.8, 0.9]], np.float32)])
        plus = ram_tagger.RamPlus(os.path.join(d, "ram_plus.onnx"), vocab={"man"})
        with mock.patch.dict(sys.modules, {"openvino": ov}), \
                mock.patch("onnxruntime.InferenceSession",
                           side_effect=AssertionError("onnxruntime used")) as ort_session:
            tags = plus.tags(np.zeros((50, 30, 3), np.uint8))
        ort_session.assert_not_called()
        self.assertEqual(list(tags), ["man"])
        self.assertAlmostEqual(tags["man"], 0.8, places=6)
        self.assertEqual(plus._session.get_providers(), ["OpenVINO:GPU"])
        self.assertEqual(plus._session._model.feeds[0]["image"].shape, (1, 3, 384, 384))

    def test_detector_without_accel_is_onnxruntime_cpu(self):
        os.environ.pop("DIYKEY_ACCEL")
        ort = mock.Mock()
        ort.get_inputs.return_value = [types.SimpleNamespace(name="images", shape=[1, 3, 320, 320])]
        ort.get_modelmeta.return_value.custom_metadata_map = {}
        with mock.patch("onnxruntime.InferenceSession", return_value=ort) as ort_session:
            tagger = ram_tagger.RamTagger("/m/yolo.onnx", plus_path="")
        ort_session.assert_called_once_with("/m/yolo.onnx", providers=["CPUExecutionProvider"])
        self.assertIs(tagger.session, ort)


if __name__ == "__main__":
    unittest.main()
