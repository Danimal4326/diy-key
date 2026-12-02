# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for stage3_wss/vlm_describe.py with a fake backend (no model loads)."""
import base64
import http.server
import json
import os
import sys
import threading
import time
import unittest
from unittest import mock

import cv2

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_ROOT, os.path.join(_ROOT, "stage3_wss")):
    if p not in sys.path:
        sys.path.insert(0, p)

import vlm_describe as vd  # noqa: E402


def _frame(w, h):
    f = np.zeros((h, w, 3), np.uint8)
    f[:, :, 0] = 255  # pure blue in BGR
    return f


class PreprocessTest(unittest.TestCase):
    def test_crops_top_ten_percent_and_converts_to_rgb(self):
        f = _frame(640, 480)
        f[:48] = 7  # the "timestamp" band must vanish
        out = vd.preprocess(f)
        self.assertEqual(out.shape, (432, 640, 3))
        self.assertTrue((out[:, :, 2] == 255).all())  # blue now last (RGB)
        self.assertFalse((out == 7).any())

    def test_caps_long_side_at_1280(self):
        # 3840x2160 -> crop 216 -> 3840x1944 -> x(1280/3840) -> 1280x648
        out = vd.preprocess(_frame(3840, 2160))
        self.assertEqual(out.shape[:2], (648, 1280))

    def test_small_frame_not_upscaled(self):
        self.assertEqual(vd.preprocess(_frame(320, 200)).shape[:2], (180, 320))


class PostprocessTest(unittest.TestCase):
    def test_strips_redundant_phrase_and_capitalises(self):
        self.assertEqual(vd.postprocess("The image shows a man walking a dog"),
                         "A man walking a dog.")
        self.assertEqual(vd.postprocess("The image depicts a red car."),
                         "A red car.")

    def test_dedupes_comma_phrases(self):
        self.assertEqual(vd.postprocess("a man, a car, a truck, a car, a car"),
                         "A man, a car, a truck.")
        # Firmware capitalises before deduping: the first phrase is now "A car".
        self.assertEqual(vd.postprocess("a car, a car, a car"), "A car, a car.")

    def test_empty(self):
        self.assertEqual(vd.postprocess("The image captures "), "")
        self.assertEqual(vd.postprocess(None), "")


class DescribeTest(unittest.TestCase):
    def test_off_returns_none(self):
        with mock.patch.dict(os.environ, {"DIYKEY_VLM": "off"}):
            self.assertIsNone(vd.describe(_frame(64, 64)))
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(vd.describe(_frame(64, 64)))

    def test_missing_deps_returns_none(self):
        with mock.patch.dict(os.environ, {"DIYKEY_VLM": "mlx",
                                          "DIYKEY_VLM_MODEL": "x/none"}), \
                mock.patch.object(vd, "_mlx_backend", side_effect=ImportError("no")):
            vd._failed.discard(("mlx", "x/none", None))
            self.assertIsNone(vd.describe(_frame(64, 64)))

    def test_fake_backend_gets_rgb_and_prompt(self):
        seen = {}

        def fake(rgb, prompt):
            seen["shape"], seen["prompt"] = rgb.shape, prompt
            return "The image features a person at the door"
        self.assertEqual(vd.describe(_frame(100, 100), backend=fake),
                         "A person at the door.")
        self.assertEqual(seen["shape"], (90, 100, 3))
        self.assertIn("30 words", seen["prompt"])

    def test_exception_returns_none(self):
        def boom(rgb, prompt):
            raise RuntimeError("MPS out of memory")
        self.assertIsNone(vd.describe(_frame(64, 64), backend=boom))

    def test_lock_serialises(self):
        active, peak, lock = [0], [0], threading.Lock()

        def slow(rgb, prompt):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.05)
            with lock:
                active[0] -= 1
            return "a cat"
        results = []
        ts = [threading.Thread(target=lambda: results.append(
            vd.describe(_frame(32, 32), backend=slow))) for _ in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(peak[0], 1)
        self.assertEqual(results, ["A cat."] * 4)


class ContextTest(unittest.TestCase):
    def test_context_is_appended_for_that_call_only(self):
        prompts = []

        def backend(rgb, prompt):
            prompts.append(prompt)
            return "A car."
        f = _frame(64, 64)
        vd.describe(f, backend=backend, context="This event was triggered by a moving vehicle.")
        vd.describe(f, backend=backend)
        self.assertEqual(prompts[0], vd.PROMPT + "\nThis event was triggered by a moving vehicle.")
        self.assertEqual(prompts[1], vd.PROMPT)

    def test_a_crop_keeps_its_top(self):
        shapes = []
        f = _frame(64, 100)
        vd.describe(f, backend=lambda rgb, p: shapes.append(rgb.shape) or "A car.", crop_top=False)
        self.assertEqual(shapes[0][:2], (100, 64))
        vd.describe(f, backend=lambda rgb, p: shapes.append(rgb.shape) or "A car.")
        self.assertEqual(shapes[1][:2], (90, 64))


class _FakeChat(http.server.BaseHTTPRequestHandler):
    requests = []
    status, reply, delay = 200, b"", 0.0

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        type(self).requests.append((self.path, self.headers.get("Content-Type"), json.loads(body)))
        time.sleep(self.delay)
        try:
            self.send_response(self.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(self.reply)))
            self.end_headers()
            self.wfile.write(self.reply)
        except OSError:  # the client timed out and hung up
            pass

    def log_message(self, *args):
        pass


def _chat_reply(text):
    return json.dumps({"choices": [{"index": 0, "message": {
        "role": "assistant", "content": text}}]}).encode()


class OpenAIBackendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeChat)
        cls.server.daemon_threads = True
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}/v3/chat/completions"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _FakeChat.requests = []
        _FakeChat.status, _FakeChat.delay = 200, 0.0
        _FakeChat.reply = _chat_reply("a man at the door")
        vd._loaded.clear()
        vd._failed.clear()
        self.addCleanup(vd._loaded.clear)
        self.addCleanup(vd._failed.clear)

    def _env(self, **over):
        env = {"DIYKEY_VLM": "openai", "DIYKEY_VLM_URL": self.url,
               "DIYKEY_VLM_MODEL": "Qwen3-VL-2B-Instruct-int4", **over}
        return mock.patch.dict(os.environ, {k: v for k, v in env.items() if v is not None})

    def _describe_fails(self, **env):
        with self._env(**env), self.assertLogs("diykey.vlm", "WARNING") as logs:
            self.assertIsNone(vd.describe(_frame(640, 480)))
        self.assertEqual(len(logs.records), 1, logs.output)
        return logs.output[0]

    def test_success_sends_prompt_and_bounded_jpeg(self):
        with self._env():
            text = vd.describe(_frame(1280, 720), context="Triggered by a person.")
        self.assertEqual(text, "A man at the door.")
        (path, ctype, body), = _FakeChat.requests
        self.assertEqual(path, "/v3/chat/completions")
        self.assertEqual(ctype, "application/json")
        self.assertEqual(body["model"], "Qwen3-VL-2B-Instruct-int4")
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["max_tokens"], 128)
        self.assertEqual(body["repetition_penalty"], 1.1)
        system, user = body["messages"]
        self.assertEqual(system, {"role": "system", "content": vd.SYSTEM})
        self.assertEqual(user["role"], "user")
        parts = {p["type"]: p for p in user["content"]}
        self.assertEqual(parts["text"]["text"], vd.PROMPT + "\nTriggered by a person.")
        url = parts["image_url"]["image_url"]["url"]
        prefix = "data:image/jpeg;base64,"
        self.assertTrue(url.startswith(prefix), url[:40])
        jpg = np.frombuffer(base64.b64decode(url[len(prefix):]), np.uint8)
        img = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
        # 1280x720 -> crop 72 -> 1280x648 -> long side 448 -> 448x226
        self.assertEqual(img.shape, (226, 448, 3))
        self.assertGreater(img[:, :, 0].mean(), 200)  # still blue: RGB went back to BGR

    def test_non_200_returns_none(self):
        _FakeChat.status, _FakeChat.reply = 500, b'{"error": "model not loaded"}'
        self.assertIn("500", self._describe_fails())

    def test_timeout_returns_none(self):
        _FakeChat.delay = 1.0
        with mock.patch.object(vd, "OPENAI_TIMEOUT_S", 0.2):
            t0 = time.monotonic()
            self._describe_fails()
        self.assertLess(time.monotonic() - t0, 0.9)

    def test_bad_json_returns_none(self):
        _FakeChat.reply = b"<html>not json</html>"
        self._describe_fails()

    def test_reply_without_choices_returns_none(self):
        _FakeChat.reply = b'{"object": "error"}'
        self._describe_fails()

    def test_enabled_for_openai(self):
        with self._env():
            self.assertTrue(vd.enabled())
        with self._env(DIYKEY_VLM="off"):
            self.assertFalse(vd.enabled())

    def test_missing_url_warns_once_and_sends_nothing(self):
        with mock.patch.dict(os.environ, {}, clear=True), self._env(DIYKEY_VLM_URL=None):
            with self.assertLogs("diykey.vlm", "WARNING") as logs:
                self.assertIsNone(vd.describe(_frame(64, 64)))
                self.assertIsNone(vd.describe(_frame(64, 64)))
            self.assertTrue(vd.enabled())
        self.assertEqual(len(logs.records), 1, logs.output)
        self.assertIn("DIYKEY_VLM_URL", logs.output[0])
        self.assertEqual(_FakeChat.requests, [])

    def test_missing_model_warns(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIn("DIYKEY_VLM_MODEL", self._describe_fails(DIYKEY_VLM_MODEL=None))
        self.assertEqual(_FakeChat.requests, [])


class TestAttributes(unittest.TestCase):
    """vd.attributes/parse_attribute_reply: Protect's describe-prompt JSON."""

    def test_parse_fenced_json_and_drop_placeholders(self):
        text = ('Here you go:\n```json\n{"description": "a man", "labels": '
                '["top:hoodie", "topColor:red", "species:species", "bare", "top:hoodie", 7]}\n```')
        self.assertEqual(vd.parse_attribute_reply(text), ["top:hoodie", "topColor:red"])

    def test_parse_garbage(self):
        for text in (None, "", "no json", "{not json}", '{"labels": "x"}', "[1]"):
            self.assertEqual(vd.parse_attribute_reply(text), [])

    def test_attributes_passes_system_and_token_limit(self):
        import numpy as np
        backend = mock.Mock(return_value='{"description": "d", "labels": ["carry:box"]}')
        out = vd.attributes(np.zeros((40, 20, 3), dtype=np.uint8), "SYS", "USER",
                                      backend=backend)
        self.assertEqual(out, ["carry:box"])
        self.assertEqual(backend.call_args.args[1], "USER")
        self.assertEqual(backend.call_args.kwargs, {"system": "SYS", "max_tokens": 384})

    def test_attributes_error_is_empty(self):
        import numpy as np
        out = vd.attributes(np.zeros((4, 4, 3), dtype=np.uint8), "S", "U",
                                      backend=mock.Mock(side_effect=RuntimeError("boom")))
        self.assertEqual(out, [])


class SweepRaceTest(unittest.TestCase):
    """An idle sweep between the backend lookup and the call must not unload that backend."""

    def setUp(self):
        vd._loaded.clear()
        vd._failed.clear()
        saved = vd._last_used
        self.addCleanup(vd._loaded.clear)
        self.addCleanup(vd._failed.clear)
        self.addCleanup(setattr, vd, "_last_used", saved)
        vd._loaded[("transformers", "m", None)] = mock.Mock()
        vd._last_used = 0.0

    def test_describe_resolves_under_the_lock(self):
        backend = vd._loaded[("transformers", "m", None)]
        backend.return_value = "described"
        real_get = vd._get_backend
        sweep = {}

        def get_then_sweep(name, model):
            fn = real_get(name, model)
            # idle_s=0 leaves the lock as the only thing that can refuse the sweep
            sweep["unloaded"] = vd.unload_if_idle(0)
            return fn

        env = {"DIYKEY_VLM": "transformers", "DIYKEY_VLM_MODEL": "m"}
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(vd, "_get_backend", side_effect=get_then_sweep), \
                mock.patch.object(vd, "postprocess", return_value="ok"):
            self.assertEqual(vd.describe(_frame(32, 32)), "ok")
        self.assertFalse(sweep["unloaded"])
        self.assertIn(("transformers", "m", None), vd._loaded)

    def test_attributes_resolves_under_the_lock(self):
        backend = vd._loaded[("transformers", "m", None)]
        backend.return_value = '{"description": "d", "labels": ["accessory:hat"]}'
        real_get = vd._get_backend
        sweep = {}

        def get_then_sweep(name, model):
            fn = real_get(name, model)
            sweep["unloaded"] = vd.unload_if_idle(0)
            return fn

        env = {"DIYKEY_VLM": "transformers", "DIYKEY_VLM_MODEL": "m"}
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(vd, "_get_backend", side_effect=get_then_sweep):
            self.assertEqual(vd.attributes(_frame(32, 32), "SYS", "USER"), ["accessory:hat"])
        self.assertFalse(sweep["unloaded"])
        self.assertIn(("transformers", "m", None), vd._loaded)


if __name__ == "__main__":
    unittest.main()
