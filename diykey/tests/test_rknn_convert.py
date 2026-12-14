# SPDX-License-Identifier: AGPL-3.0-or-later
"""RKNN conversion recipe: where the detector is cut and what the reference check records."""
import hashlib
import importlib.util
import os
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PATH = os.path.join(_HERE, "..", "..", "tools", "model_export", "rknn_convert.py")
_SPEC = importlib.util.spec_from_file_location("rknn_convert_test", _PATH)
rknn_convert = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rknn_convert)


def graph(op, inputs):
    node = types.SimpleNamespace(op_type=op, input=inputs, output=["out"])
    return types.SimpleNamespace(graph=types.SimpleNamespace(
        node=[node], output=[types.SimpleNamespace(name="out")]))


class ConvertTest(unittest.TestCase):
    def test_the_cut_is_the_two_inputs_of_the_final_concat(self):
        self.assertEqual(rknn_convert.split_outputs(graph("Concat", ["boxes", "scores"])),
                         ["boxes", "scores"])
        with self.assertRaises(RuntimeError):
            rknn_convert.split_outputs(graph("Sigmoid", ["x"]))

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "opencv not installed")
    def test_expected_detections_keep_one_box_per_object(self):
        out = np.zeros((1, 6, 3), np.float32)
        out[0, :4] = [[50, 51, 200], [50, 50, 200], [20, 20, 30], [20, 20, 30]]
        out[0, 5] = [0.9, 0.8, 0.2]
        self.assertEqual(rknn_convert.expected_detections(out), [[1.0, 50, 50, 20, 20]])

    def test_other_kinds_are_not_converted(self):
        with tempfile.TemporaryDirectory() as folder:
            for kind in ("reid", "clip"):
                self.assertEqual(rknn_convert.convert_folder(folder, kind, "rk3588"), [])

    def test_face_pair_uses_the_retinaface_recipe(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, rknn_convert.FACE_ONNX)
            open(path, "wb").close()
            with mock.patch.object(rknn_convert, "convert_face",
                                   return_value=[path + ".rknn"]) as convert:
                self.assertEqual(rknn_convert.convert_folder(folder, "face-pair", "rk3588"),
                                 [path + ".rknn"])
            convert.assert_called_once_with(path, "rk3588", None)

    def test_calibration_images_are_pinned(self):
        self.assertEqual(len(rknn_convert.CALIB), 20)
        for _, digest in rknn_convert.CALIB:
            self.assertEqual(len(bytes.fromhex(digest)), hashlib.sha256().digest_size)


if __name__ == "__main__":
    unittest.main()
