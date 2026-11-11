# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for ai/vlm_describe.py with a fake backend (no model loads)."""
import base64
import http.server
import json
import os
import threading
import time
import unittest
from unittest import mock

import cv2

import numpy as np


from diykey.ai import vlm_describe as vd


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
        self.assertIn("20 words", seen["prompt"])
        self.assertIn("Do not guess mood", seen["prompt"])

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
    auth = []
    status, reply, delay, location = 200, b"", 0.0, ""

    def do_GET(self):
        type(self).requests.append((self.path, None, None))
        type(self).auth.append(self.headers.get("Authorization"))
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        type(self).requests.append((self.path, self.headers.get("Content-Type"), json.loads(body)))
        type(self).auth.append(self.headers.get("Authorization"))
        if self.location:
            self.send_response(302)
            self.send_header("Location", self.location)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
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
        _FakeChat.auth = []
        _FakeChat.status, _FakeChat.delay, _FakeChat.location = 200, 0.0, ""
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

    def test_a_redirect_is_not_followed(self):
        # urllib would follow it with the bearer token attached.
        _FakeChat.location = "/elsewhere"
        self.assertIn("302", self._describe_fails(DIYKEY_VLM_API_KEY="sk-test"))
        self.assertEqual([path for path, _, _ in _FakeChat.requests], ["/v3/chat/completions"])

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

    def test_api_key_is_sent_as_a_bearer_token(self):
        with self._env(DIYKEY_VLM_API_KEY="sk-test"):
            self.assertEqual(vd.describe(_frame(64, 64)), "A man at the door.")
        self.assertEqual(_FakeChat.auth, ["Bearer sk-test"])

    def test_non_200_returns_none(self):
        _FakeChat.status, _FakeChat.reply = 500, b'{"error": "model not loaded"}'
        self.assertIn("500", self._describe_fails())

    def test_timeout_returns_none(self):
        _FakeChat.delay = 1.0
        with mock.patch.object(vd, "OPENAI_TIMEOUT_S", 0.2):
            t0 = time.monotonic()
            self._describe_fails()
        self.assertLess(time.monotonic() - t0, 0.9)

    def test_summary_timeout_comes_from_the_setting(self):
        _FakeChat.delay = 1.0
        t0 = time.monotonic()
        self._describe_fails(DIYKEY_VLM_TIMEOUT="0.2")
        self.assertLess(time.monotonic() - t0, 0.9)
        _FakeChat.delay = 0.5
        with mock.patch.object(vd, "OPENAI_TIMEOUT_S", 0.2), self._env(DIYKEY_VLM_TIMEOUT="5"):
            self.assertEqual(vd.describe(_frame(64, 64)), "A man at the door.")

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

    def _attributes(self, **env):
        with self._env(**env):
            return vd.attributes(_frame(200, 300), "SYS vehicle", "Describe VEHICLE",
                                 kind="vehicle")

    def test_attributes_send_protect_prompt_token_limit_and_anti_repeat(self):
        _FakeChat.reply = _chat_reply('```json\n{"description": "A silver pickup.", "labels": '
                                      '["vehicleType:truck", "color:silver"]}\n```')
        self.assertEqual(self._attributes(), ["vehicleType:truck", "color:silver"])
        (_path, _ctype, body), = _FakeChat.requests
        system, user = body["messages"]
        self.assertEqual(system, {"role": "system", "content": "SYS vehicle"})
        parts = {p["type"]: p for p in user["content"]}
        self.assertEqual(parts["text"]["text"], "Describe VEHICLE")
        self.assertIn("image_url", parts)
        self.assertEqual(body["max_tokens"], vd.ATTR_MAX_NEW_TOKENS)
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["repetition_penalty"], vd.REPETITION_PENALTY)

    def test_attributes_wait_longer_than_the_summary(self):
        _FakeChat.delay = 0.5
        _FakeChat.reply = _chat_reply('{"description": "d", "labels": ["vehicleType:car"]}')
        with mock.patch.object(vd, "OPENAI_TIMEOUT_S", 0.2):
            self.assertEqual(self._attributes(DIYKEY_VLM_ATTR_TIMEOUT="5"), ["vehicleType:car"])

    def test_attributes_timeout_warns_with_the_object_type(self):
        _FakeChat.delay = 1.0
        with self.assertLogs("diykey.vlm", "WARNING") as logs:
            t0 = time.monotonic()
            self.assertEqual(self._attributes(DIYKEY_VLM_ATTR_TIMEOUT="0.2"), [])
        self.assertLess(time.monotonic() - t0, 0.9)
        self.assertEqual(len(logs.records), 1, logs.output)
        self.assertIn("(vehicle)", logs.output[0])

    def test_truncated_reply_warns_once_without_the_reply(self):
        reply = '```json\n{"description": "A silver pickup truck with a chrome grille, a chrome'
        _FakeChat.reply = _chat_reply(reply)
        with self.assertLogs("diykey.vlm", "WARNING") as logs:
            self.assertEqual(self._attributes(), [])
        self.assertEqual(len(logs.records), 1, logs.output)
        self.assertIn("(vehicle)", logs.output[0])
        self.assertIn("cut off", logs.output[0])
        self.assertNotIn("pickup", logs.output[0])

    def test_summary_request_unchanged(self):
        with self._env():
            vd.describe(_frame(64, 64))
        (_path, _ctype, body), = _FakeChat.requests
        self.assertEqual(body["messages"][0]["content"], vd.SYSTEM)
        self.assertEqual(body["max_tokens"], vd.MAX_NEW_TOKENS)


class TestAttributes(unittest.TestCase):
    """vd.attributes/_parse_attribute_reply: Protect's describe-prompt JSON."""

    def test_parse_fenced_json_and_drop_placeholders(self):
        text = ('Here you go:\n```json\n{"description": "a man", "labels": '
                '["top:hoodie", "topColor:red", "species:species", "bare", "top:hoodie", 7]}\n```')
        self.assertEqual(vd._parse_attribute_reply(text)[0], ["top:hoodie", "topColor:red"])

    def test_placeholder_values_dropped_in_every_namespace(self):
        valid = ["hairColor:blonde", "facialHair:beard", "accessory:glasses", "top:t-shirt",
                 "vehicleType:car", "color:gray", "species:dog"]
        junk = ["hairColor:unknown", "facialHair:None", "accessory:none", "top:N/A",
                "bodyStyle:unspecified", "color:Unknown", "species:n.a.", "gender:?",
                "ageRange:not visible", "breed:unclear", "hairLength: unknown "]
        reply = json.dumps({"description": "d", "labels": junk[:5] + valid + junk[5:]})
        self.assertEqual(vd._parse_attribute_reply(reply)[0], valid)

    def _parse(self, *labels):
        return vd._parse_attribute_reply(json.dumps({"description": "d", "labels": list(labels)}))[0]

    def test_closed_lists_keep_in_list_values(self):
        for key, values in vd.CLOSED_VOCAB.items():
            for value in values:
                self.assertEqual(self._parse(f"{key}:{value}"), [f"{key}:{value}"])

    def test_closed_lists_take_protect_spelling(self):
        self.assertEqual(
            self._parse("vehicleUse:School Bus", "facialHair:clean-shaven", "VehicleType:SUV",
                        "hairColor:Blonde", "species: Dog ", "size:LARGE", "collar:True"),
            ["vehicleUse:schoolbus", "facialHair:cleanshaven", "vehicleType:suv",
             "hairColor:blonde", "species:dog", "size:large", "collar:true"])

    def test_closed_lists_drop_off_list_values(self):
        self.assertEqual(self._parse(
            "vehicleUse:station wagon", "vehicleUse:pickup", "gender:man", "ageRange:30s",
            "facialHair:shaved", "hairColor:auburn", "hairLength:shoulder", "accessory:backpack",
            "vehicleType:sedan", "bodyStyle:station wagon", "species:lion", "size:huge",
            "collar:false", "vehicleUse:delivery"), ["vehicleUse:delivery"])

    def test_open_namespaces_keep_any_value(self):
        self.assertEqual(self._parse("color:dark_gray", "breed:labrador", "top:t-shirt",
                                     "vehicleModel:F-150"),
                         ["color:dark_gray", "breed:labrador", "top:t-shirt",
                          "vehicleModel:F-150"])

    def test_parse_garbage(self):
        for text in (None, "", "no json", "{not json}", '{"labels": "x"}', "[1]"):
            self.assertEqual(vd._parse_attribute_reply(text)[0], [])

    def test_attributes_passes_system_and_token_limit(self):
        import numpy as np
        backend = mock.Mock(return_value='{"description": "d", "labels": ["carry:box"]}')
        out = vd.attributes(np.zeros((40, 20, 3), dtype=np.uint8), "SYS", "USER",
                                      backend=backend)
        self.assertEqual(out, ["carry:box"])
        self.assertEqual(backend.call_args.args[1], "USER")
        self.assertEqual(backend.call_args.kwargs, {"system": "SYS", "max_tokens": 384})

    def test_attributes_openai_backend_gets_the_attribute_timeout(self):
        backend = mock.Mock(return_value='{"description": "d", "labels": ["carry:box"]}')
        env = {"DIYKEY_VLM": "openai", "DIYKEY_VLM_MODEL": "m",
               "DIYKEY_VLM_URL": "http://127.0.0.1:1/v3/chat/completions"}
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(vd, "_get_backend", return_value=backend) as get:
            os.environ.pop("DIYKEY_VLM_ATTR_TIMEOUT", None)
            self.assertEqual(vd.attributes(_frame(20, 40), "SYS", "USER"), ["carry:box"])
        get.assert_called_once_with("openai", "m")
        self.assertEqual(backend.call_args.args[1], "USER")
        self.assertEqual(backend.call_args.kwargs,
                         {"system": "SYS", "max_tokens": 384, "timeout": vd.ATTR_TIMEOUT_S})

    def test_attributes_openai_timeout_is_capped_by_the_time_left(self):
        env = {"DIYKEY_VLM": "openai", "DIYKEY_VLM_MODEL": "m",
               "DIYKEY_VLM_URL": "http://127.0.0.1:1/v3/chat/completions"}
        for setting, left, want in ((None, 5.0, 5.0), (None, 60.0, vd.ATTR_TIMEOUT_S),
                                    ("90", 60.0, 60.0), ("90", 150.0, 90.0)):
            backend = mock.Mock(return_value='{"description": "d", "labels": ["carry:box"]}')
            with mock.patch.dict(os.environ, env), \
                    mock.patch.object(vd, "_get_backend", return_value=backend):
                os.environ.pop("DIYKEY_VLM_ATTR_TIMEOUT", None)
                if setting:
                    os.environ["DIYKEY_VLM_ATTR_TIMEOUT"] = setting
                vd.attributes(_frame(20, 40), "SYS", "USER", timeout=left)
            self.assertEqual(backend.call_args.kwargs["timeout"], want, (setting, left))

    def test_describe_openai_timeout(self):
        env = {"DIYKEY_VLM": "openai", "DIYKEY_VLM_MODEL": "m",
               "DIYKEY_VLM_URL": "http://127.0.0.1:1/v3/chat/completions"}
        backend = mock.Mock(return_value="A car.")
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(vd, "_get_backend", return_value=backend):
            vd.describe(_frame(64, 64), timeout=4.5)
            self.assertEqual(backend.call_args.kwargs, {"timeout": 4.5})
            vd.describe(_frame(64, 64))
            self.assertEqual(backend.call_args.kwargs, {})  # the backend's 14 s

    def test_describe_local_backend_ignores_timeout(self):
        backend = mock.Mock(return_value="A car.")
        with mock.patch.dict(os.environ, {"DIYKEY_VLM": "mlx", "DIYKEY_VLM_MODEL": "m"}), \
                mock.patch.object(vd, "_get_backend", return_value=backend):
            self.assertEqual(vd.describe(_frame(64, 64), timeout=4.5), "A car.")
        self.assertEqual(backend.call_args.kwargs, {})

    def test_attributes_local_backends_unchanged(self):
        for name in ("mlx", "transformers"):
            backend = mock.Mock(return_value='{"description": "d", "labels": ["carry:box"]}')
            with mock.patch.dict(os.environ, {"DIYKEY_VLM": name, "DIYKEY_VLM_MODEL": "m"}), \
                    mock.patch.object(vd, "_get_backend", return_value=backend):
                self.assertEqual(vd.attributes(_frame(20, 40), "SYS", "USER"), ["carry:box"])
            self.assertEqual(backend.call_args.kwargs, {"system": "SYS", "max_tokens": 384})

    def test_attributes_off_or_unknown_backend_is_empty(self):
        for name in ("off", "llama"):
            with mock.patch.dict(os.environ, {"DIYKEY_VLM": name, "DIYKEY_VLM_MODEL": "m"}), \
                    mock.patch.object(vd, "_get_backend") as get:
                self.assertEqual(vd.attributes(_frame(20, 40), "SYS", "USER"), [])
            get.assert_not_called()

    def test_reply_problems(self):
        cases = {
            "": "empty reply",
            "I cannot tell.": "no JSON object",
            '{"description": "a car", "labels": ["vehicleType:car", "co': "cut off",
            '{"description": "a car" "labels": []}': "invalid JSON",
            '{"description": "a car"}': "no labels list",
        }
        for text, problem in cases.items():
            labels, found = vd._parse_attribute_reply(text)
            self.assertEqual(labels, [], text)
            self.assertIn(problem, found or "", text)
        self.assertEqual(vd._parse_attribute_reply('{"labels": []}'), ([], None))

    def test_unparseable_reply_warns_but_empty_labels_do_not(self):
        backend = mock.Mock(return_value='{"description": "a dog", "labels": ["species:')
        with self.assertLogs("diykey.vlm", "WARNING") as logs:
            self.assertEqual(vd.attributes(_frame(20, 40), "S", "U", backend=backend,
                                           kind="animal"), [])
        self.assertEqual(len(logs.records), 1, logs.output)
        self.assertIn("(animal)", logs.output[0])
        backend.return_value = '{"description": "no vehicle visible", "labels": []}'
        with self.assertLogs("diykey.vlm", "INFO") as logs:
            self.assertEqual(vd.attributes(_frame(20, 40), "S", "U", backend=backend), [])
        self.assertEqual([r.levelname for r in logs.records], ["INFO"])

    def test_attr_timeout_setting(self):
        vd._failed.clear()
        self.addCleanup(vd._failed.clear)
        self.assertEqual(vd.attr_timeout({}), vd.ATTR_TIMEOUT_S)
        self.assertEqual(vd.attr_timeout({"DIYKEY_VLM_ATTR_TIMEOUT": "12"}), 12.0)
        self.assertEqual(vd.attr_timeout({"DIYKEY_VLM_ATTR_TIMEOUT": "90"}), 90.0)
        for bad in ("soon", "0", "-3"):
            with self.assertLogs("diykey.vlm", "WARNING"):
                self.assertEqual(vd.attr_timeout({"DIYKEY_VLM_ATTR_TIMEOUT": bad}),
                                 vd.ATTR_TIMEOUT_S)
        with self.assertNoLogs("diykey.vlm", "WARNING"):  # once per value
            vd.attr_timeout({"DIYKEY_VLM_ATTR_TIMEOUT": "soon"})

    def test_summary_timeout_setting(self):
        vd._failed.clear()
        self.addCleanup(vd._failed.clear)
        self.assertEqual(vd.summary_timeout({}), vd.OPENAI_TIMEOUT_S)
        self.assertEqual(vd.summary_timeout({"DIYKEY_VLM_TIMEOUT": "45"}), 45.0)
        for bad in ("soon", "0", "-3", "inf", "nan"):
            with self.assertLogs("diykey.vlm", "WARNING"):
                self.assertEqual(vd.summary_timeout({"DIYKEY_VLM_TIMEOUT": bad}),
                                 vd.OPENAI_TIMEOUT_S)
        with self.assertNoLogs("diykey.vlm", "WARNING"):
            vd.summary_timeout({"DIYKEY_VLM_TIMEOUT": "soon"})

    def test_startup_warning_when_attributes_cannot_run(self):
        on = {"DIYKEY_DESCRIBE_ATTRS": "1", "DIYKEY_VLM_MODEL": "m"}
        bad = {
            "DIYKEY_VLM": (dict(on), "DIYKEY_VLM"),
            "off": (dict(on, DIYKEY_VLM="off"), "DIYKEY_VLM"),
            "no model": ({"DIYKEY_DESCRIBE_ATTRS": "1", "DIYKEY_VLM": "mlx"}, "DIYKEY_VLM_MODEL"),
            "no url": (dict(on, DIYKEY_VLM="openai"), "DIYKEY_VLM_URL"),
        }
        for case, (env, setting) in bad.items():
            with self.assertLogs("diykey.vlm", "WARNING") as logs:
                self.assertIn(setting, vd.warn_attributes_unavailable(env), case)
            self.assertEqual(len(logs.records), 1, case)
            self.assertIn("DIYKEY_DESCRIBE_ATTRS", logs.output[0])

    def test_no_startup_warning_when_off_or_runnable(self):
        fine = [
            {"DIYKEY_VLM": "off"},
            {"DIYKEY_DESCRIBE_ATTRS": "0"},
            {"DIYKEY_DESCRIBE_ATTRS": "1", "DIYKEY_VLM": "mlx", "DIYKEY_VLM_MODEL": "m"},
            {"DIYKEY_DESCRIBE_ATTRS": "1", "DIYKEY_VLM": "transformers", "DIYKEY_VLM_MODEL": "m"},
            {"DIYKEY_DESCRIBE_ATTRS": "1", "DIYKEY_VLM": "openai", "DIYKEY_VLM_MODEL": "m",
             "DIYKEY_VLM_URL": "http://127.0.0.1:8000/v3/chat/completions"},
        ]
        for env in fine:
            with mock.patch.object(vd.log, "warning") as warn:
                self.assertIsNone(vd.warn_attributes_unavailable(env), env)
            warn.assert_not_called()

    _VEHICLE_REPLY = ('{"description": "d", "labels": ["vehicleType:truck", "color:white", '
                      '"bodyStyle:pickup", "vehicleUse:commercial", "vehicleBrand:Ford", '
                      '"vehicleModel:F-150", "vehicleYear:2019", "VehicleBrand:Ram"]}')

    def _vehicle_attributes(self, **env):
        backend = mock.Mock(return_value=self._VEHICLE_REPLY)
        with mock.patch.dict(os.environ, env):
            if not env:
                os.environ.pop("DIYKEY_VLM_VEHICLE_DETAIL", None)
            return vd.attributes(_frame(20, 40), "S", "U", backend=backend, kind="vehicle")

    def test_vehicle_brand_model_year_dropped_by_default(self):
        self.assertEqual(self._vehicle_attributes(),
                         ["vehicleType:truck", "color:white", "bodyStyle:pickup",
                          "vehicleUse:commercial"])
        self.assertEqual(self._vehicle_attributes(DIYKEY_VLM_VEHICLE_DETAIL="0"),
                         self._vehicle_attributes())

    def test_vehicle_detail_setting_keeps_them(self):
        self.assertEqual(self._vehicle_attributes(DIYKEY_VLM_VEHICLE_DETAIL="1"),
                         vd._parse_attribute_reply(self._VEHICLE_REPLY)[0])

    def test_person_attributes_not_filtered(self):
        labels = ["gender:male", "ageRange:adult", "upperClothingColor:red", "carry:box",
                  "accessory:glasses"]
        reply = json.dumps({"description": "d", "labels": labels})
        with mock.patch.dict(os.environ):
            os.environ.pop("DIYKEY_VLM_VEHICLE_DETAIL", None)
            self.assertEqual(vd.attributes(_frame(20, 40), "S", "U", kind="person",
                                           backend=mock.Mock(return_value=reply)), labels)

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
