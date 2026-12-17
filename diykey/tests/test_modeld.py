# SPDX-License-Identifier: AGPL-3.0-or-later
"""The local detector socket: wire format and one loaded tagger."""
import os
import socket
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from diykey.ai import modeld
from diykey.ai import modeld_http
from diykey.ai import ram_tagger
from diykey.core import env_reference


class FakeTagger:
    def __init__(self):
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        return [("person", 0.9, (1.0, 2.0, 3.0, 4.0))]


def _answer_once(case, reply):
    """A URL on which one request is answered with `reply`."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    case.addCleanup(server.close)

    def run():
        conn, _ = server.accept()
        with conn:
            conn.recv(4096)
            conn.sendall(reply)

    threading.Thread(target=run, daemon=True).start()
    return "http://127.0.0.1:%d" % server.getsockname()[1]


class ModelDTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "detector.sock")
        self.tagger = FakeTagger()
        modeld.start(self.tagger, self.path)
        self.addCleanup(modeld.stop)

    def test_request_returns_boxes_from_the_loaded_tagger(self):
        found = modeld.request(self.path, np.zeros((10, 20, 3), np.uint8))
        self.assertEqual(found, [{"label": "person", "score": 0.9,
                                  "box": [1.0, 2.0, 4.0, 6.0]}])
        self.assertEqual(self.tagger.calls, 1)

    def test_disabled_without_a_socket_path(self):
        modeld.stop()
        self.assertIsNone(modeld.start(self.tagger, ""))

    def test_request_rejects_a_missing_service(self):
        with self.assertRaises(OSError):
            modeld.request(os.path.join(self.tmp.name, "missing.sock"),
                           np.zeros((2, 2, 3), np.uint8), timeout=0.2)

    def test_http_service_and_remote_tagger(self):
        server = modeld_http._Server(("127.0.0.1", 0), modeld_http._Handler)
        server.tagger = self.tagger
        server.model_lock = threading.Lock()
        server.model = "fixture.onnx"
        server.device = "cpu"
        server.token = "secret"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        url = "http://127.0.0.1:%d" % server.server_address[1]

        self.assertTrue(modeld.http_healthy(url))
        found = modeld.http_request(url, np.zeros((10, 20, 3), np.uint8), token="secret")
        self.assertEqual(found[0]["box"], [1.0, 2.0, 4.0, 6.0])
        with self.assertRaises(OSError):
            modeld.http_request(url, np.zeros((2, 2, 3), np.uint8), token="wrong")

        tagger = ram_tagger.RamTagger("/unused.onnx", plus_path="", remote=("url", url))
        with mock.patch.dict(os.environ, {"DIYKEY_MODELD_TOKEN": "secret",
                                          "DIYKEY_MODELD_URL": url}):
            self.assertEqual(tagger.detect(np.zeros((4, 4, 3), np.uint8))[0][0], "person")

    def test_an_uncreatable_socket_folder_is_not_an_error(self):
        modeld.stop()
        with mock.patch.object(modeld.os, "makedirs", side_effect=OSError(30, "read-only")):
            self.assertIsNone(modeld.start(self.tagger, os.path.join(self.tmp.name, "a", "s")))

    def test_discovery_skips_our_own_socket(self):
        with mock.patch.object(modeld, "http_healthy", return_value=False), \
                mock.patch.dict(os.environ, {"DIYKEY_MODELD_SOCKET": self.path}):
            self.assertIsNone(modeld.discover(wait=0))

    def test_a_probe_is_not_logged_as_a_failed_request(self):
        with self.assertNoLogs("diykey.modeld", level="WARNING"):
            self.assertTrue(modeld._socket_healthy(self.path))
            modeld.request(self.path, np.zeros((2, 2, 3), np.uint8))

    def test_health_of_something_else_is_just_false(self):
        for reply in (b"SSH-2.0-x\r\n", b"HTTP/1.0 200 OK\r\nContent-Length: 2\r\n\r\n[]",
                      b"HTTP/1.0 302 Found\r\nLocation: http://127.0.0.1:1/\r\n\r\n"):
            with self.subTest(reply=reply):
                self.assertFalse(modeld.http_healthy(_answer_once(self, reply)))

    def test_health_rejects_a_different_service(self):
        reply = (b"HTTP/1.0 200 OK\r\nContent-Type: application/json\r\n"
                 b"Content-Length: 37\r\n\r\n"
                 b'{"ok":true,"service":"other","api":1}')
        self.assertFalse(modeld.http_healthy(_answer_once(self, reply)))

    def test_health_accepts_the_versioned_service(self):
        body = b'{"ok":true,"service":"diy-inference","api":1}'
        reply = (b"HTTP/1.0 200 OK\r\nContent-Type: application/json\r\n"
                 b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        self.assertTrue(modeld.http_healthy(_answer_once(self, reply)))

    def test_health_rejects_an_unknown_api(self):
        for api in (0, 2, True):
            body = ('{"ok":true,"service":"diy-inference","api":%s}' % api).encode()
            reply = (b"HTTP/1.0 200 OK\r\nContent-Type: application/json\r\n"
                     b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
            with self.subTest(api=api):
                self.assertFalse(modeld.http_healthy(_answer_once(self, reply)))

    def test_health_rejects_a_partial_version_record(self):
        for body in (b'{"ok":true,"service":"diy-inference"}', b'{"ok":true,"api":1}'):
            reply = (b"HTTP/1.0 200 OK\r\nContent-Type: application/json\r\n"
                     b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
            with self.subTest(body=body):
                self.assertFalse(modeld.http_healthy(_answer_once(self, reply)))

    def test_token_is_sent_only_to_the_configured_url(self):
        seen = {}
        class Response:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return b'{"detections":[]}'
        def fake(req, timeout):
            seen[req.full_url] = req.get_header("Authorization")
            return Response()
        img = np.zeros((2, 2, 3), np.uint8)
        with mock.patch.dict(os.environ, {"DIYKEY_MODELD_TOKEN": "secret",
                                          "DIYKEY_MODELD_URL": "http://configured"}), \
                mock.patch.object(modeld.urls, "urlopen_no_redirect", side_effect=fake):
            modeld.http_request("http://discovered", img)
            modeld.http_request("http://configured", img)
        self.assertIsNone(seen["http://discovered/infer"])
        self.assertEqual(seen["http://configured/infer"], "Bearer secret")

    def test_vlm_and_stt_consent_stays_local_only(self):
        for name in ("DIYKEY_VLM", "DIYKEY_VLM_URL", "DIYKEY_VLM_API_KEY",
                     "DIYKEY_STT", "DIYKEY_STT_URL", "DIYKEY_STT_API_KEY",
                     "DIYKEY_STT_CAMERAS"):
            self.assertIn(name, env_reference.LOCAL_ONLY)

    def test_shared_inference_endpoints_are_orchestrator_managed(self):
        for name in ("DIYKEY_MODELD_MODE", "DIYKEY_MODELD_URL", "DIYKEY_MODELD_TOKEN",
                     "DIYKEY_FACE_MODE", "DIYKEY_LPR_MODE", "DIYKEY_MODELD_FALLBACK"):
            self.assertNotIn(name, env_reference.LOCAL_ONLY)

    def test_modes(self):
        with mock.patch.dict(os.environ, {"DIYKEY_MODELD_MODE": "remote"}):
            self.assertEqual(modeld.mode(), "remote")
        with mock.patch.dict(os.environ, {"DIYKEY_MODELD_MODE": "local"}):
            self.assertEqual(modeld.mode(), "local")
        with mock.patch.dict(os.environ, {"DIYKEY_MODELD_MODE": "off"}):
            self.assertEqual(modeld.mode(), "off")
        with mock.patch.dict(os.environ, {"DIYKEY_MODELD_MODE": "auto", "DIYKEY_MODELD": "0"}):
            self.assertEqual(modeld.mode(), "off")

    def test_converter_child_does_not_inherit_the_service_token(self):
        proc = mock.Mock()
        proc.wait.return_value = 0
        with mock.patch.object(modeld_http.os.path, "exists", return_value=True), \
                mock.patch.object(modeld_http.subprocess, "Popen", return_value=proc) as popen, \
                mock.patch.dict(os.environ, {
                    "DIYKEY_CONVERT_PYTHON": "/tmp/python",
                    "DIYKEY_RUN_JOB": "/tmp/run_job.py",
                    "DIY_MODELD_TOKEN": "secret",
                    "DIYKEY_MODELD_TOKEN": "secret2"}):
            child = modeld_http._start_converter(threading.Event(), exit_on_fail=False)
        self.assertIs(child, proc)
        env = popen.call_args.kwargs["env"]
        self.assertNotIn("DIY_MODELD_TOKEN", env)
        self.assertNotIn("DIYKEY_MODELD_TOKEN", env)

    def test_converter_is_optional(self):
        with mock.patch.dict(os.environ, {"DIYKEY_CONVERT_PYTHON": ""}):
            self.assertIsNone(modeld_http._start_converter(threading.Event()))

    def test_discovery_finds_http_before_socket(self):
        with mock.patch.object(modeld, "http_healthy",
                               side_effect=lambda url, **kw: url == "http://inference:8090"):
            self.assertEqual(modeld.discover(wait=0), ("url", "http://inference:8090"))

    def test_discovery_falls_back_to_socket(self):
        with mock.patch.object(modeld, "http_healthy", return_value=False), \
                mock.patch.object(modeld, "_socket_healthy", return_value=True):
            self.assertEqual(modeld.discover(wait=0), ("socket", modeld.DEFAULT_SOCKET))


class FakeSession:
    """One box of class 0, as the ONNX detector answers it."""

    def get_inputs(self):
        return [SimpleNamespace(name="images", shape=[1, 3, 32, 32])]

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map={"names": "{0: 'local', 1: 'other'}"})

    def run(self, names, feed):
        return [np.array([16, 16, 8, 8, 0.9, 0.1], np.float32).reshape(1, 6, 1)]


class DaemonFailoverTest(unittest.TestCase):
    frame = np.zeros((32, 32, 3), np.uint8)

    def setUp(self):
        patch = mock.patch.object(ram_tagger.ov_session, "session",
                                  return_value=FakeSession())
        self.load = patch.start()
        self.addCleanup(patch.stop)
        self.up = True
        send = mock.patch.object(modeld, "http_request", side_effect=self.answer)
        send.start()
        self.addCleanup(send.stop)

    def answer(self, url, image):
        if not self.up:
            raise OSError("connection refused")
        return [{"label": "daemon", "score": 0.9, "box": [0, 0, 1, 1]}]

    def find(self):
        return ("url", "http://d") if self.up else None

    def labels(self, tagger):
        return [label for label, _, _ in tagger.detect(self.frame)]

    def test_the_daemon_is_used_without_loading_the_model(self):
        tagger = ram_tagger.RamTagger("/m.onnx", plus_path="", remote=self.find(),
                                      find=self.find)
        self.assertEqual(self.labels(tagger), ["daemon"])
        self.load.assert_not_called()

    def test_outage_uses_the_local_model_then_returns_when_configured(self):
        tagger = ram_tagger.RamTagger("/m.onnx", plus_path="", remote=self.find(),
                                      find=self.find, fallback_local=True)
        self.up = False
        self.assertEqual(self.labels(tagger), ["local"])
        self.up = True
        self.assertEqual(self.labels(tagger), ["local"])  # not looked for again yet
        tagger._next_look = 0
        self.assertEqual(self.labels(tagger), ["daemon"])
        self.assertIsNone(tagger.session)

    def test_a_daemon_that_refuses_frames_does_not_cause_reloads(self):
        tagger = ram_tagger.RamTagger("/m.onnx", plus_path="", remote=self.find(),
                                      find=self.find, fallback_local=True)
        modeld.http_request.side_effect = OSError("unauthorized")
        for _ in range(3):
            tagger._next_look = 0
            self.assertEqual(self.labels(tagger), ["local"])
        self.assertEqual(self.load.call_count, 1)

    def test_remote_outage_waits_without_loading_the_local_model(self):
        tagger = ram_tagger.RamTagger("/m.onnx", plus_path="", remote=self.find(),
                                      find=self.find)
        self.up = False
        self.assertEqual(self.labels(tagger), [])
        self.load.assert_not_called()

    def test_a_daemon_that_starts_later_is_picked_up(self):
        self.up = False
        tagger = ram_tagger.RamTagger("/m.onnx", plus_path="", find=self.find)
        self.assertEqual(self.labels(tagger), ["local"])
        self.up = True
        tagger._next_look = 0
        self.assertEqual(self.labels(tagger), ["daemon"])


if __name__ == "__main__":
    unittest.main()
