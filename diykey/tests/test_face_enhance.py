# SPDX-License-Identifier: AGPL-3.0-or-later
"""face_enhance: GFPGAN's input contract, FFHQ alignment and paste-back geometry, output
size, and the firmware's return-the-original fallback."""
import importlib.util
import os
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np


from diykey.ai import face_enhance as fe

HAS_ORT = importlib.util.find_spec("onnxruntime") is not None


def _encode(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    return buf.tobytes()


def _decode(jpeg):
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


def _jpeg(w, h):
    img = np.zeros((h, w, 3), np.uint8)
    img[:, : w // 2] = (30, 120, 220)
    return _encode(img)


def _smooth(w, h):
    """A colour image with no edges sharper than a few pixels, so resampling barely moves it."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([80 + 60 * np.sin(x / 9.0), 120 + 50 * np.cos(y / 11.0),
                    100 + 40 * np.sin((x + y) / 13.0)], axis=2)
    return img.round().astype(np.uint8)


def _similarity(angle_deg, scale, tx, ty):
    a = np.radians(angle_deg)
    return np.array([[scale * np.cos(a), -scale * np.sin(a), tx],
                     [scale * np.sin(a), scale * np.cos(a), ty]], np.float64)


def _apply(m, pts):
    return cv2.transform(np.asarray(pts, np.float32).reshape(1, -1, 2), m).reshape(-1, 2)


def _face_landmarks(w, h):
    """FFHQ-like landmarks centred in a w x h image, mirror-symmetric so a detector that
    sees the mirrored image reports the same points."""
    t = fe.FFHQ_512.astype(np.float64).copy()
    t[[0, 3], 0] = 256 - (t[[1, 4], 0] - 256)
    t[2, 0] = 256
    s = min(w, h) / 300.0
    return ((t - 256) * s + [(w - 1) / 2.0, (h - 1) / 2.0]).astype(np.float32)


class _Input:
    name = "input"


class FakeSession:
    """Checks the GFPGAN input contract, then inverts (or echoes) it."""

    def __init__(self, invert=True, fail=False, colour=False):
        self.invert, self.fail, self.colour, self.calls = invert, fail, colour, []

    def get_inputs(self):
        return [_Input()]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, outputs, feeds):
        if self.fail:
            raise RuntimeError("boom")
        x = feeds["input"]
        self.calls.append(x)
        out = -x if self.invert else x.copy()
        if self.colour:
            out[:, 0] = 0.8  # a red cast GFPGAN might paint onto a grey face
        return [out]


class FakeDetector:
    """cv2.FaceDetectorYN stand-in reporting fixed landmarks (input pixels), placed in the
    padded and enlarged frame enhance hands it. None = no face."""

    def __init__(self, landmarks, h, w):
        self.landmarks, self.h, self.w, self.size = landmarks, h, w, None

    def setInputSize(self, size):
        self.size = size

    def detect(self, img):
        if self.landmarks is None:
            return 1, None
        assert img.shape[1::-1] == tuple(self.size)
        pad = int(round(max(self.h, self.w) * fe.DETECT_PAD))
        f = self.size[0] / float(self.w + 2 * pad)
        pts = (np.asarray(self.landmarks, np.float32) + pad + 0.5) * f - 0.5
        row = np.concatenate([[0, 0, self.size[0], self.size[1]], pts.ravel(), [0.9]])
        return 1, row.astype(np.float32)[None]


class BlobDetector:
    """Finds five white dots and orders them like YuNet: the upper two by x (eyes), the
    middle one (nose), the lower two by x (mouth corners), all in image coordinates."""

    def setInputSize(self, size):
        self.size = size

    def detect(self, img):
        grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        n, labels = cv2.connectedComponents((grey > 60).astype(np.uint8))
        pts = []
        for i in range(1, n):
            ys, xs = np.nonzero(labels == i)
            wgt = grey[ys, xs]
            pts.append((float((xs * wgt).sum() / wgt.sum()), float((ys * wgt).sum() / wgt.sum())))
        if len(pts) != 5:
            return 1, None
        pts.sort(key=lambda p: p[1])
        eyes, nose, mouth = sorted(pts[:2]), pts[2:3], sorted(pts[3:])
        row = [0, 0, img.shape[1], img.shape[0]] + [v for p in eyes + nose + mouth for v in p]
        return 1, np.array(row + [0.9], np.float32)[None]


def _dots(w, h, pts):
    img = np.zeros((h, w, 3), np.uint8)
    for x, y in pts:
        cv2.circle(img, (int(round(x * 16)), int(round(y * 16))), 32, (255, 255, 255), -1,
                   cv2.LINE_AA, shift=4)
    return img


def _reset():
    fe._session, fe._load_failed, fe._key = None, False, None
    fe._detector, fe._detector_key = None, None
    fe._logged.clear()


class FaceEnhanceTest(unittest.TestCase):
    def setUp(self):
        _reset()

    def tearDown(self):
        _reset()

    def _det(self, w, h):
        return FakeDetector(_face_landmarks(w, h), h, w)

    def test_output_is_jpeg_scaled_and_input_contract(self):
        sess = FakeSession()
        src = _jpeg(120, 160)
        with mock.patch.dict(os.environ, {fe.ENV_SCALE: ""}):
            out = fe.enhance(src, session=sess, detector=self._det(120, 160))
        self.assertTrue(out.startswith(b"\xff\xd8"))
        self.assertEqual(_decode(out).shape, (320, 240, 3))
        x = sess.calls[0]
        self.assertEqual((x.shape, x.dtype), ((1, 3, 512, 512), np.float32))
        self.assertGreaterEqual(x.min(), -1.0)
        self.assertLessEqual(x.max(), 1.0)

    def test_identity_session_gives_the_upscaled_input(self):
        """Warp to the template, an echoing model and the paste back land every pixel where
        a plain 2x resize puts it."""
        img = _smooth(110, 130)
        with mock.patch.dict(os.environ, {fe.ENV_SCALE: "2"}):
            out = _decode(fe.enhance(_encode(img), session=FakeSession(invert=False),
                                     detector=self._det(110, 130)))
        ref = cv2.resize(img, (220, 260), interpolation=cv2.INTER_CUBIC).astype(int)
        self.assertEqual(out.shape, ref.shape)
        self.assertLess(np.abs(out.astype(int) - ref).mean(), 3)

    def test_grey_input_stays_grey(self):
        grey = cv2.cvtColor(cv2.cvtColor(_smooth(100, 120), cv2.COLOR_BGR2GRAY),
                            cv2.COLOR_GRAY2BGR)
        self.assertTrue(fe.is_grey(grey))
        self.assertFalse(fe.is_grey(_smooth(100, 120)))
        out = _decode(fe.enhance(_encode(grey), session=FakeSession(invert=False, colour=True),
                                 detector=self._det(100, 120)))
        self.assertTrue(fe.is_grey(out))
        colour = _decode(fe.enhance(_encode(_smooth(100, 120)),
                                    session=FakeSession(invert=False, colour=True),
                                    detector=self._det(100, 120)))
        self.assertFalse(fe.is_grey(colour))

    def test_no_face_returns_original(self):
        src = _jpeg(90, 100)
        sess = FakeSession()
        self.assertIs(fe.enhance(src, session=sess, detector=FakeDetector(None, 100, 90)), src)
        self.assertEqual(sess.calls, [])

    def test_missing_detector_returns_original(self):
        src = _jpeg(90, 100)
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(os.environ, {"DIYKEY_FACE_MODELS": d}):
            self.assertIs(fe.enhance(src, session=FakeSession()), src)
            self.assertIs(fe.enhance(src, session=FakeSession()), src)
        self.assertIn("no_detector", fe._logged)

    def test_warm_up_fails_without_a_model(self):
        with mock.patch.dict(os.environ, {fe.ENV_MODEL: "/nonexistent/gfpgan.onnx"}):
            with self.assertRaisesRegex(RuntimeError, "no usable model"):
                fe.warm_up()

    def test_missing_model_returns_original(self):
        src = _jpeg(64, 64)
        with mock.patch.dict(os.environ, {fe.ENV_MODEL: "/nonexistent/gfpgan.onnx"}):
            self.assertIs(fe.enhance(src), src)
            self.assertIs(fe.enhance(src), src)
        self.assertIn("no_model", fe._logged)

    def test_decode_error_returns_original(self):
        bad = b"not a jpeg"
        self.assertIs(fe.enhance(bad, session=FakeSession()), bad)
        self.assertIs(fe.enhance(b"", session=FakeSession()), b"")

    def test_session_exception_returns_original(self):
        src = _jpeg(80, 90)
        self.assertIs(fe.enhance(src, session=FakeSession(fail=True),
                                 detector=self._det(80, 90)), src)
        self.assertIn("run", fe._logged)

    @unittest.skipUnless(HAS_ORT, "onnxruntime not installed")
    def test_failed_load_retries_when_model_file_changes(self):
        src = _jpeg(80, 90)
        det = self._det(80, 90)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "gfpgan.onnx")
            with open(path, "wb") as f:
                f.write(b"corrupt")
            sessions = [RuntimeError("bad model"), FakeSession()]

            def _make(*_a, **_k):
                s = sessions.pop(0)
                if isinstance(s, Exception):
                    raise s
                return s

            with mock.patch.dict(os.environ, {fe.ENV_MODEL: path}), \
                    mock.patch("onnxruntime.get_available_providers",
                               return_value=["CPUExecutionProvider"]), \
                    mock.patch("onnxruntime.InferenceSession", side_effect=_make) as ctor:
                # First load fails: pass-through, and no retry while the file is unchanged.
                self.assertIs(fe.enhance(src, detector=det), src)
                self.assertIs(fe.enhance(src, detector=det), src)
                self.assertEqual(ctor.call_count, 1)
                # Replacing the file (new mtime) triggers a fresh load that succeeds.
                with open(path, "wb") as f:
                    f.write(b"good model")
                st = os.stat(path)
                os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
                out = fe.enhance(src, detector=det)
                self.assertNotEqual(out, src)
                self.assertEqual(ctor.call_count, 2)
                self.assertIsNotNone(fe._session)


class AlignmentTest(unittest.TestCase):
    def test_template_is_in_yunet_order(self):
        t = fe.FFHQ_512
        self.assertLess(t[0, 0], t[1, 0])  # image-left eye first
        self.assertLess(t[3, 0], t[4, 0])  # image-left mouth corner first
        self.assertLess(t[0, 1], t[2, 1])
        self.assertLess(t[2, 1], t[3, 1])

    def test_known_similarity_is_recovered(self):
        truth = _similarity(17.0, 3.7, -40.0, 85.0)  # input -> template
        landmarks = _apply(cv2.invertAffineTransform(truth), fe.FFHQ_512)
        m = fe.align_matrix(landmarks)
        np.testing.assert_allclose(m, truth, rtol=1e-4, atol=1e-2)

    def test_mirrored_order_does_not_fit(self):
        """Swapping left and right (a mirrored face) cannot be undone by a similarity."""
        landmarks = _apply(_similarity(0, 0.25, 30, 20), fe.FFHQ_512)
        swapped = landmarks[[1, 0, 2, 4, 3]]
        good = _apply(fe.align_matrix(landmarks), landmarks)
        bad = _apply(fe.align_matrix(swapped), swapped)
        self.assertLess(np.abs(good - fe.FFHQ_512).max(), 0.01)
        self.assertGreater(np.abs(bad - fe.FFHQ_512).max(), 20)

    def test_bad_landmarks_give_none(self):
        self.assertIsNone(fe.align_matrix(np.zeros((4, 2))))
        pts = fe.FFHQ_512.copy()
        pts[0, 0] = np.nan
        self.assertIsNone(fe.align_matrix(pts))

    def test_paste_matrix_lands_on_resized_pixel_centres(self):
        m = _similarity(-8.0, 4.2, 12.0, -30.0)
        pts = np.array([[0, 0], [10.5, 3.25], [99, 120]], np.float32)
        for sx, sy in ((2.0, 2.0), (1.0, 1.0), (2.5, 3.0)):
            back = _apply(fe.paste_matrix(m, sx, sy), _apply(m, pts))
            want = (pts + 0.5) * [sx, sy] - 0.5
            np.testing.assert_allclose(back, want, atol=1e-3)

    def test_soft_mask_feathers_inside_the_face_square(self):
        # The 512 square maps onto a 100 px square in the middle of a 300 x 300 output.
        inv = np.array([[100 / 512.0, 0, 100], [0, 100 / 512.0, 100]], np.float64)
        mask = fe.soft_mask(inv, 300, 300, 2.0)
        self.assertEqual((mask.shape, mask.dtype), ((300, 300), np.float32))
        self.assertAlmostEqual(float(mask[150, 150]), 1.0, places=4)
        self.assertEqual(float(mask[:95].max()), 0.0)
        self.assertEqual(float(mask[:, 205:].max()), 0.0)
        edge = mask[150, 95:150]
        self.assertTrue(np.any((edge > 0.05) & (edge < 0.95)))
        self.assertTrue(np.all(np.diff(edge) >= -1e-6))

    def test_soft_mask_covering_the_image_keeps_its_borders(self):
        """A tight crop: the face square overhangs the whole image, so every pixel is face."""
        inv = np.array([[1.0, 0, -100], [0, 1.0, -100]], np.float64)
        mask = fe.soft_mask(inv, 240, 260, 2.0)
        self.assertGreater(float(mask.min()), 0.999)


class LandmarkDetectionTest(unittest.TestCase):
    def setUp(self):
        _reset()

    def _check(self, w, h, pts, tol):
        got = fe.detect_landmarks(BlobDetector(), _dots(w, h, pts))
        self.assertIsNotNone(got)
        np.testing.assert_allclose(got, pts, atol=tol)

    def test_maps_back_through_pad_and_enlargement(self):
        self._check(120, 140, _face_landmarks(120, 140) + [3.0, 5.0], 0.6)

    def test_tilted_face_is_redetected_upright_and_mapped_back(self):
        centre = np.array([59.5, 69.5])
        pts = _face_landmarks(120, 140)
        rot = cv2.getRotationMatrix2D(tuple(centre), -20.0, 1.0)
        self._check(120, 140, _apply(rot, pts), 0.8)

    def test_large_image_is_not_shrunk(self):
        det = BlobDetector()
        fe.detect_landmarks(det, _dots(900, 900, _face_landmarks(900, 900)))
        self.assertEqual(det.size, (1350, 1350))

    def test_nothing_found(self):
        self.assertIsNone(fe.detect_landmarks(BlobDetector(), np.zeros((80, 80, 3), np.uint8)))


class OutputScaleTest(unittest.TestCase):
    def setUp(self):
        _reset()

    def test_default_and_setting(self):
        self.assertEqual(fe.output_scale(120, 100, {}), 2.0)
        self.assertEqual(fe.output_scale(120, 100, {fe.ENV_SCALE: "3"}), 3.0)
        self.assertEqual(fe.output_scale(120, 100, {fe.ENV_SCALE: "1"}), 1.0)

    def test_clamped(self):
        self.assertEqual(fe.output_scale(120, 100, {fe.ENV_SCALE: "9"}), fe.MAX_SCALE)
        self.assertEqual(fe.output_scale(120, 100, {fe.ENV_SCALE: "0.3"}), 1.0)

    def test_large_inputs_stop_at_the_side_cap_but_never_shrink(self):
        self.assertAlmostEqual(fe.output_scale(800, 600, {}), fe.MAX_OUT_SIDE / 800.0)
        self.assertEqual(fe.output_scale(2000, 1500, {}), 1.0)

    def test_bad_value_warns_once_and_uses_default(self):
        self.assertEqual(fe.output_scale(120, 100, {fe.ENV_SCALE: "big"}), fe.DEFAULT_SCALE)
        self.assertEqual(fe.output_scale(120, 100, {fe.ENV_SCALE: "nan"}), fe.DEFAULT_SCALE)
        self.assertIn("scale", fe._logged)


class ProviderChoiceTest(unittest.TestCase):
    """DIYKEY_FACE_ENHANCE_PROVIDER picks the onnxruntime providers."""
    BOTH = ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    def setUp(self):
        _reset()

    def tearDown(self):
        _reset()

    def _provs(self, value, avail=None):
        env = {} if value is None else {fe.ENV_PROVIDER: value}
        with mock.patch.dict(os.environ, env):
            if value is None:
                os.environ.pop(fe.ENV_PROVIDER, None)
            return fe._providers("/m/gfpgan_1.3.onnx", avail or self.BOTH)

    def test_default_is_unchanged_coreml_then_cpu(self):
        self.assertEqual(self._provs(None), self.BOTH)
        self.assertEqual(self._provs("coreml"), self.BOTH)
        self.assertEqual(self._provs(""), self.BOTH)

    def test_mlprogram_options_and_cache_next_to_model(self):
        provs = self._provs("MLProgram")
        name, opts = provs[0]
        self.assertEqual(name, "CoreMLExecutionProvider")
        self.assertEqual(opts["ModelFormat"], "MLProgram")
        self.assertEqual(opts["ModelCacheDirectory"], "/m/.coreml_cache")
        self.assertEqual(provs[1:], ["CPUExecutionProvider"])

    def test_cpu_leaves_coreml_out(self):
        self.assertEqual(self._provs("cpu"), ["CPUExecutionProvider"])

    def test_no_coreml_available_means_cpu_even_for_mlprogram(self):
        self.assertEqual(self._provs("mlprogram", ["CPUExecutionProvider"]),
                         ["CPUExecutionProvider"])

    def test_unknown_value_warns_once_and_uses_coreml(self):
        self.assertEqual(self._provs("ane"), self.BOTH)
        self.assertIn("provider", fe._logged)

    @unittest.skipUnless(HAS_ORT, "onnxruntime not installed")
    def test_load_passes_the_choice_to_onnxruntime(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "gfpgan.onnx")
            open(path, "wb").close()
            with mock.patch.dict(os.environ, {fe.ENV_MODEL: path, fe.ENV_PROVIDER: "mlprogram"}), \
                    mock.patch("onnxruntime.get_available_providers", return_value=self.BOTH), \
                    mock.patch("onnxruntime.InferenceSession",
                               return_value=FakeSession()) as ctor:
                fe.enhance(_jpeg(64, 64))
            provs = ctor.call_args.kwargs["providers"]
            self.assertEqual(provs[0][1]["ModelFormat"], "MLProgram")
            self.assertEqual(provs[0][1]["ModelCacheDirectory"], os.path.join(d, ".coreml_cache"))

    @unittest.skipUnless(HAS_ORT, "onnxruntime not installed")
    def test_load_caps_threads_and_keeps_providers(self):
        from diykey.core import config
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "gfpgan.onnx")
            open(path, "wb").close()
            for env, threads in (({}, config.torch_threads({})),
                                 ({"DIYKEY_TORCH_THREADS": "3"}, 3)):
                _reset()
                with mock.patch.dict(os.environ, {fe.ENV_MODEL: path, fe.ENV_PROVIDER: "cpu"}), \
                        mock.patch("onnxruntime.get_available_providers", return_value=self.BOTH), \
                        mock.patch("onnxruntime.InferenceSession",
                                   return_value=FakeSession()) as ctor:
                    os.environ.pop("DIYKEY_TORCH_THREADS", None)
                    os.environ.update(env)
                    fe.enhance(_jpeg(64, 64))
                kwargs = ctor.call_args.kwargs
                self.assertEqual(kwargs["sess_options"].intra_op_num_threads, threads)
                self.assertEqual(kwargs["providers"], ["CPUExecutionProvider"])


if __name__ == "__main__":
    unittest.main()
