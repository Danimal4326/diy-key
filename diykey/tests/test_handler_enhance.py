# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Face Enhance (ai/handlers/enhance.py)."""
import os
import unittest
from unittest import mock


from diykey.ai import clip_fetch
from diykey.ai import face_enhance
from diykey.ai.handlers import enhance
from diykey.protocol.ucp4 import actions
from diykey.protocol.ucp4 import tasks as task_queue
import requests

# The service environment must not leak into tests; each test sets what it needs.
for _key in [k for k in os.environ if k.startswith("DIYKEY_")]:
    os.environ.pop(_key, None)
from diykey.tests.ucp4_cases import _StateDirTest


class TestEnhanceImage(_StateDirTest):
    BODY = {"reqUrl": "/internal/aiprocessors/image/img1?type=face&camera=cam1"
                      "&smartDetectObject=obj1",
            "resUrl": "/internal/aiprocessors/image/enhanced", "imageId": "img1",
            "type": "face", "camera": "cam1", "smartDetectObject": "obj1"}

    def _run(self, env, body=None):
        def fetch(url, headers, cert, path):
            self.fetched = url
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(b"orig")
            return path

        post = mock.Mock(return_value=mock.Mock(status_code=200, text='{"bytes":3}'))
        self.enhance = mock.Mock(return_value=b"new")
        with mock.patch.dict(os.environ, env or {}), \
                mock.patch.object(clip_fetch, "fetch_image", fetch), \
                mock.patch.object(face_enhance, "enhance", self.enhance), \
                mock.patch.object(requests, "post", post):
            enhance._handle_enhance_image("192.0.2.5", "fcecdaaabbcc", body or self.BODY)
        return post

    def test_enhanced_upload(self):
        post = self._run({"DIYKEY_FACE_ENHANCE": "1"})
        self.assertEqual(self.fetched, "https://192.0.2.5:7444" + self.BODY["reqUrl"])
        self.enhance.assert_called_once_with(b"orig")
        url = post.call_args.args[0]
        self.assertEqual(url, "https://192.0.2.5:7444/internal/aiprocessors/image/enhanced")
        files = post.call_args.kwargs["files"]
        # syswrapper.sh upload_image: file, camera, type=face, smartDetectObject.
        self.assertEqual(files["file"], ("img1.jpg", b"new", "image/jpeg"))
        self.assertEqual(files["camera"], (None, "cam1"))
        self.assertEqual(files["type"], (None, "face", "text/plain"))
        self.assertEqual(files["smartDetectObject"], (None, "obj1", "text/plain"))
        self.assertEqual(post.call_args.kwargs["headers"]["x-ident"], "FCECDAAABBCC")
        self.assertEqual(os.listdir(os.path.join(self.d, "clips", "enhance")), [])

    def test_enhanced_without_env(self):
        post = self._run({})
        self.enhance.assert_called_once_with(b"orig")
        self.assertEqual(post.call_args.kwargs["files"]["file"][1], b"new")

    def test_original_when_enhance_off(self):
        post = self._run({"DIYKEY_FACE_ENHANCE": "0"})
        self.enhance.assert_not_called()
        self.assertEqual(post.call_args.kwargs["files"]["file"][1], b"orig")

    def test_no_smart_detect_object(self):
        # Protect 400s without it (M/761379:150-170): don't fetch or post.
        with self.assertLogs("diykey.ucp4", "WARNING"):
            post = self._run({}, {**self.BODY, "smartDetectObject": None})
        post.assert_not_called()

    def test_action_queued_and_counted(self):
        submit = mock.Mock(return_value=True)
        device = {"console_host": "192.0.2.5", "mac_nosep": "fcecdaaabbcc"}
        with mock.patch.object(task_queue, "_submit_task", submit):
            self.assertEqual(actions.handle_action({"action": "enhanceImage"}, self.BODY,
                                                       device), {})
        (kind, fn, args), kw = submit.call_args
        self.assertEqual((kind, fn, kw), ("enhanceImage", enhance._handle_enhance_image,
                                          {"group": "enhance"}))
        stats = {"queued": 3, "queued_ram": 1, "queued_enhance": 2, "running": 1,
                 "running_ram": 0, "running_enhance": 1, "dropped": 0}
        with mock.patch.object(task_queue, "_task_stats", stats):
            reply = actions.handle_action({"action": "getTaskQueueInfo"}, {}, device)
        self.assertEqual((reply["UI_MANUAL_FACE_ENHANCE"], reply["UI_AUTO_RAM"],
                          reply["UI_TASK_NUM"]), (3, 1, 4))


class TestEnhanceImageGroup(_StateDirTest):
    BODY = {"reqUrl": "/internal/aiprocessors/recognition/face/groups/g1/image?t=5",
            "resUrl": "/internal/aiprocessors/image/enhanced-group",
            "smartDetectObjectGroup": "g1", "imageUpdatedAt": 1760000000000}

    def _run(self, env, body=None):
        def fetch(url, headers, cert, path):
            self.fetched = url
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(b"orig")
            return path

        post = mock.Mock(return_value=mock.Mock(status_code=200, text="{}"))
        with mock.patch.dict(os.environ, env or {}), \
                mock.patch.object(clip_fetch, "fetch_image", fetch), \
                mock.patch.object(face_enhance, "enhance",
                                  mock.Mock(return_value=b"new")), \
                mock.patch.object(requests, "post", post):
            enhance._handle_enhance_image_group("192.0.2.5", "fcecdaaabbcc",
                                                    body or self.BODY)
        return post

    def test_upload_fields_follow_firmware(self):
        post = self._run({"DIYKEY_FACE_ENHANCE": "1"})
        self.assertEqual(post.call_args.args[0],
                         "https://192.0.2.5:7444/internal/aiprocessors/image/enhanced-group")
        files = post.call_args.kwargs["files"]
        # syswrapper.sh upload_image_group: file, imageUpdatedAt, type=face, group; no camera.
        self.assertEqual(files["file"][1], b"new")
        self.assertEqual(files["imageUpdatedAt"], (None, "1760000000000"))
        self.assertEqual(files["type"], (None, "face", "text/plain"))
        self.assertEqual(files["smartDetectObjectGroup"], (None, "g1", "text/plain"))
        self.assertNotIn("camera", files)

    def test_original_when_enhance_off(self):
        self.assertEqual(self._run({"DIYKEY_FACE_ENHANCE": "0"})
                         .call_args.kwargs["files"]["file"][1], b"orig")

    def test_missing_group_or_resurl_is_skipped(self):
        for bad in ({**self.BODY, "smartDetectObjectGroup": None},
                    {**self.BODY, "resUrl": None}):
            with self.assertLogs("diykey.ucp4", "WARNING"):
                self._run({}, bad).assert_not_called()

    def test_action_queued_counted_and_not_ack_only(self):
        self.assertNotIn("enhanceImageGroup", actions.ACK_ONLY_ACTIONS)
        submit = mock.Mock(return_value=True)
        device = {"console_host": "192.0.2.5", "mac_nosep": "fcecdaaabbcc"}
        with mock.patch.object(task_queue, "_submit_task", submit):
            actions.handle_action({"action": "enhanceImageGroup"}, self.BODY, device)
        (kind, fn, _args), kw = submit.call_args
        self.assertEqual((kind, fn, kw), ("enhanceImageGroup",
                                          enhance._handle_enhance_image_group,
                                          {"group": "enhance"}))


if __name__ == "__main__":
    unittest.main()
