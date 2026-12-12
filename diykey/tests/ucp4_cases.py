# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Shared set-up for the ucp4 and AI handler tests: a temporary state directory and a scripted
recognize task."""
import os
import shutil
import tempfile
import unittest
from unittest import mock


from diykey.ai import clip_fetch
from diykey.ai import face_recog
from diykey.ai import lpr as lpr_module
from diykey.ai.handlers import recognize
from diykey.ai.handlers import warmup
from diykey.protocol.ucp4 import flags as feature_flags
from diykey.protocol.ucp4 import state as ucp4_state
import requests
from diykey.core import config

# The service environment must not leak into tests; each test sets what it needs.
for _key in [k for k in os.environ if k.startswith("DIYKEY_")]:
    os.environ.pop(_key, None)


class _StateDirTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)
        self._orig_state = ucp4_state.STATE_DIR
        self._orig_file = ucp4_state.ADOPT_STATE_FILE
        ucp4_state.STATE_DIR = self.d
        ucp4_state.ADOPT_STATE_FILE = os.path.join(self.d, "adopt_state.json")
        self.addCleanup(self._restore)

    def _restore(self):
        ucp4_state.STATE_DIR = self._orig_state
        ucp4_state.ADOPT_STATE_FILE = self._orig_file

    def _adopt(self, token="tok", extra=None):
        config.write_adopt_state(self.d, {"hosts": ["192.0.2.5:7442"], "token": token,
                                          **(extra or {})})


class _Stop(Exception):
    pass


class _RecognizeTest(_StateDirTest):
    """recognizeKeyFrames with the clip fetch, ffmpeg and models mocked out."""
    START = 1_760_000_000_000

    def setUp(self):
        super().setUp()
        import cv2
        import numpy as np
        self.cv2, self.np = cv2, np
        self.addCleanup(feature_flags._ai_settings.clear)
        self.extracted = []

        def extract(clip, start, moments):
            self.extracted.append((start, list(moments)))
            out = {}
            for ms in moments:
                path = os.path.join(self.d, f"{int(ms)}.jpg")
                cv2.imwrite(path, np.full((40, 60, 3), 100, np.uint8))
                out[int(ms)] = path
            return out

        self.post = mock.Mock(return_value=mock.Mock(status_code=200, text="{}"))
        for target, attr, value in (
                (clip_fetch, "fetch_clip", mock.Mock(return_value="/x.mp4")),
                (clip_fetch, "extract_frames", extract),
                (clip_fetch, "prune", mock.Mock()),
                (warmup, "_get_tagger", mock.Mock(return_value=None)),
                (requests, "post", self.post)):
            p = mock.patch.object(target, attr, value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.dict(os.environ, {"DIYKEY_VLM_QUEUE": "0"})
        p.start()
        self.addCleanup(p.stop)

    def _body(self, **kw):
        s = self.START
        return {"camera": "cam1", "event": "ev1", "start": s, "end": s + 10000,
                "reqUrl": "/internal/aiprocessors/video/export?start=1&format=ubv",
                "resUrl": "/internal/aiprocessors/recognize-anything",
                "keyMoments": [s + 1000, s + 2000, s + 3000], "thumbnailMs": [s + 2000], **kw}

    def _run(self, body, env=None, settings=None, face=None, lpr=None):
        feature_flags._ai_settings.update(settings or {})
        self.face = mock.Mock(return_value=face)
        self.lpr = mock.Mock(return_value=lpr)
        with mock.patch.dict(os.environ, env or {}), \
                mock.patch.object(face_recog, "build_face_result", self.face), \
                mock.patch.object(lpr_module, "build_lpr", self.lpr):
            recognize._handle_recognize("192.0.2.5", "fcecdaaabbcc", body)

    def _files(self, n=0):
        return self.post.call_args_list[n].kwargs["files"]
