# SPDX-License-Identifier: AGPL-3.0-or-later
"""The local detector socket: wire format and one loaded tagger."""
import os
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from diykey.ai import modeld
from diykey.ai import modeld_http
from diykey.ai import ram_tagger


class FakeTagger:
    def __init__(self):
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        return [("person", 0.9, (1.0, 2.0, 3.0, 4.0))]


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

        tagger = ram_tagger.RamTagger("/unused.onnx", plus_path="", remote_url=url)
        with mock.patch.dict(os.environ, {"DIYKEY_MODELD_TOKEN": "secret"}):
            self.assertEqual(tagger.detect(np.zeros((4, 4, 3), np.uint8))[0][0], "person")

    def test_modes(self):
        with mock.patch.dict(os.environ, {"DIYKEY_MODELD_MODE": "remote"}):
            self.assertEqual(modeld.mode(), "remote")
        with mock.patch.dict(os.environ, {"DIYKEY_MODELD_MODE": "local"}):
            self.assertEqual(modeld.mode(), "local")
        with mock.patch.dict(os.environ, {"DIYKEY_MODELD_MODE": "off"}):
            self.assertEqual(modeld.mode(), "off")
        with mock.patch.dict(os.environ, {"DIYKEY_MODELD_MODE": "auto", "DIYKEY_MODELD": "0"}):
            self.assertEqual(modeld.mode(), "off")

    def test_discovery_finds_http_before_socket(self):
        with mock.patch.object(modeld, "http_healthy",
                               side_effect=lambda url, **kw: url == "http://inference:8090"):
            self.assertEqual(modeld.discover(wait=0), ("url", "http://inference:8090"))

    def test_discovery_falls_back_to_socket(self):
        with mock.patch.object(modeld, "http_healthy", return_value=False), \
                mock.patch.object(modeld, "_socket_healthy", return_value=True):
            self.assertEqual(modeld.discover(wait=0), ("socket", modeld.DEFAULT_SOCKET))


if __name__ == "__main__":
    unittest.main()
