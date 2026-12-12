# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""RequestAI segment (ai/handlers/segment.py)."""
import os
import unittest
from unittest import mock


from diykey.ai import clip_fetch
from diykey.ai import reid_model
from diykey.ai.handlers import segment
from diykey.ai.handlers import warmup
from diykey.protocol.ucp4 import state as ucp4_state
import requests

# The service environment must not leak into tests; each test sets what it needs.
for _key in [k for k in os.environ if k.startswith("DIYKEY_")]:
    os.environ.pop(_key, None)


class TestSegmentImage(unittest.TestCase):
    def test_posts_results(self):
        task = {"resUrl": "/internal/aiprocessors/segments",
                "payload": {"imageUrl": "/internal/image/i1"}}
        post = mock.Mock(return_value=mock.Mock(status_code=200, text="{}"))
        with mock.patch.object(warmup, "_get_tagger", return_value=object()), \
                mock.patch.object(reid_model, "enabled", return_value=True), \
                mock.patch.object(ucp4_state, "STATE_DIR", "/tmp/x"), \
                mock.patch.object(clip_fetch, "fetch_image", return_value=True), \
                mock.patch("cv2.imread", return_value=object()), \
                mock.patch.object(segment, "_segment_results",
                                  return_value=[{"bbox": [0, 0, 1, 1]}]), \
                mock.patch.object(requests, "post", post):
            segment._segment_image("192.0.2.5", "fec", task)
        self.assertEqual(post.call_args.kwargs["json"],
                         {"results": [{"bbox": [0, 0, 1, 1]}]})
        self.assertEqual(post.call_args.args[0],
                         "https://192.0.2.5:7444/internal/aiprocessors/segments")

    def test_no_model_reports_an_error(self):
        task = {"resUrl": "/x", "payload": {"imageUrl": "/i"}}
        post = mock.Mock(return_value=mock.Mock(status_code=200, text="{}"))
        with mock.patch.object(warmup, "_get_tagger", return_value=None), \
                mock.patch.object(requests, "post", post):
            segment._segment_image("192.0.2.5", "fec", task)
        self.assertEqual(post.call_args.kwargs["json"], {"error": "no re-ID model"})


if __name__ == "__main__":
    unittest.main()
