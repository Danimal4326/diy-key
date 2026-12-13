# SPDX-License-Identifier: AGPL-3.0-or-later
"""The local detector socket: wire format and one loaded tagger."""
import os
import tempfile
import unittest

import numpy as np

from diykey.ai import modeld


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


if __name__ == "__main__":
    unittest.main()
