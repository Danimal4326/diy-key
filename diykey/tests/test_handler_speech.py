# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""speechToText (ai/handlers/speech.py)."""
import os
import unittest
import wave
from unittest import mock


from diykey.ai import clip_fetch
from diykey.ai import speech_to_text
from diykey.ai.handlers import speech
from diykey.protocol.ucp4 import actions
from diykey.protocol.ucp4 import tasks as task_queue
import requests

# The service environment must not leak into tests; each test sets what it needs.
for _key in [k for k in os.environ if k.startswith("DIYKEY_")]:
    os.environ.pop(_key, None)
from diykey.tests.ucp4_cases import _StateDirTest


class TestSpeechToText(_StateDirTest):
    DEVICE = {"console_host": "192.0.2.1", "mac_nosep": "fcecdaaabbcc"}
    START, END = 1_764_000_000_000, 1_764_000_010_000
    BODY = {"camera": "cam1", "event": "ev1", "channel": 0, "start": START, "end": END,
            "type": "rotating", "format": "mp4", "skipVideo": True, "createEvent": False,
            "reqUrl": "/internal/aiprocessors/video/export?camera=cam1&event=ev1&start="
                      f"{START}&end={END}&format=mp4&skipVideo=true",
            "resUrl": "/internal/aiprocessors/speech-to-text"}
    ON = {"DIYKEY_STT": "openai", "DIYKEY_STT_URL": "http://127.0.0.1:8001/v3/audio/transcriptions",
          "DIYKEY_STT_MODEL": "whisper"}

    def setUp(self):
        super().setUp()
        speech._stt_refused_logged.clear()

    def _action(self, env, body=None):
        submit = mock.Mock(return_value=True)
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(task_queue, "_submit_task", submit):
            reply = actions.handle_action({"action": "speechToText"}, body or self.BODY,
                                              dict(self.DEVICE))
        return reply, submit

    def test_disabled_refused(self):
        with self.assertRaises(actions.ActionError) as cm, \
                self.assertLogs("diykey.ucp4", "WARNING"):
            self._action({"DIYKEY_STT": "0"})
        self.assertEqual(cm.exception.code, -95)

    def test_camera_outside_allow_list_refused_before_fetch(self):
        fetch = mock.Mock()
        env = {**self.ON, "DIYKEY_STT_CAMERAS": "other1,other2"}
        with mock.patch.object(clip_fetch, "fetch_clip", fetch), \
                self.assertLogs("diykey.ucp4", "WARNING") as logs:
            for _ in range(2):
                with self.assertRaises(actions.ActionError) as cm:
                    self._action(env)
                self.assertNotEqual(cm.exception.code, 0)
        self.assertEqual(len(logs.records), 1, logs.output)  # once per camera
        fetch.assert_not_called()

    def test_allowed_is_acked_and_queued(self):
        reply, submit = self._action({**self.ON, "DIYKEY_STT_CAMERAS": "CAM1"})
        self.assertEqual(reply, {})
        (kind, fn, args), kw = submit.call_args
        self.assertEqual((kind, fn, kw), ("speechToText", speech._handle_speech_to_text,
                                          {"group": "stt"}))
        self.assertEqual(args, ("192.0.2.1", "fcecdaaabbcc", self.BODY))

    def _run(self, segments, env=None, clip_start=None, fetch_ok=True, error=None):
        def fetch(url, headers, cert, clips_dir, event_id):
            self.fetched = (url, headers, clips_dir)
            if not fetch_ok:
                return None
            os.makedirs(clips_dir, exist_ok=True)
            path = os.path.join(clips_dir, f"{event_id}.mp4")
            open(path, "wb").close()
            if clip_start is not None:
                with open(path + ".start", "w") as f:
                    f.write(str(clip_start))
            return path

        def to_wav(src, dst):
            with wave.open(dst, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(b"\x00\x10" * 1600)
            return True

        post = mock.Mock(return_value=mock.Mock(status_code=200, text='{"stt":1}'))
        transcribe = mock.Mock(return_value=segments, side_effect=error)
        stt = speech_to_text
        with mock.patch.dict(os.environ, env or self.ON), \
                mock.patch.object(clip_fetch, "fetch_clip", fetch), \
                mock.patch.object(stt, "to_wav", to_wav), \
                mock.patch.object(stt, "transcribe", transcribe), \
                mock.patch.object(requests, "post", post), \
                self.assertLogs("diykey.ucp4", "INFO") as self.logs:
            speech._handle_speech_to_text("192.0.2.1", "fcecdaaabbcc", self.BODY)
        return post

    def test_transcript_posted_in_epoch_ms_clamped_to_window(self):
        # The export started 2 s before the window (x-start-timestamp, saved by fetch_clip).
        segs = [{"start": 0.0, "end": 3.0, "text": " Hello there."},
                {"start": 3.0, "end": 7.5, "text": " Who is it?"},
                {"start": 7.5, "end": 14.0, "text": " Bye."}]
        post = self._run(segs, clip_start=self.START - 2000)
        url, headers, clips_dir = self.fetched
        self.assertEqual(url, "https://192.0.2.1:7444" + self.BODY["reqUrl"])
        self.assertEqual(headers["x-ident"], "FCECDAAABBCC")
        self.assertEqual(post.call_args.args[0],
                         "https://192.0.2.1:7444/internal/aiprocessors/speech-to-text")
        self.assertEqual(post.call_args.kwargs["headers"]["x-type"], "UP-AI-KEY")
        S = self.START
        self.assertEqual(post.call_args.kwargs["json"], {
            "camera": "cam1", "event": "ev1", "stt": [
                {"startMs": S, "endMs": S + 1000, "text": "Hello there."},
                {"startMs": S + 1000, "endMs": S + 5500, "text": "Who is it?"},
                {"startMs": S + 5500, "endMs": self.END, "text": "Bye."}]})
        self.assertEqual(os.listdir(clips_dir), [])
        line = "\n".join(self.logs.output)
        self.assertIn("3 segments", line)
        self.assertNotIn("Hello", line)  # no transcript at INFO

    def test_request_start_without_export_start(self):
        post = self._run([{"start": 1.0, "end": 2.0, "text": "Hi"}])
        self.assertEqual(post.call_args.kwargs["json"]["stt"],
                         [{"startMs": self.START + 1000, "endMs": self.START + 2000,
                           "text": "Hi"}])

    def test_empty_transcript_posts_empty_list(self):
        post = self._run([{"start": 0.0, "end": 10.0, "text": " . "}])
        self.assertEqual(post.call_args.kwargs["json"]["stt"], [])

    def test_failures_post_nothing(self):
        post = self._run([], fetch_ok=False)
        post.assert_not_called()
        post = self._run(None, error=RuntimeError("HTTP 500"))
        post.assert_not_called()
        self.assertIn("HTTP 500", "\n".join(self.logs.output))

    def test_queue_info_counts_stt(self):
        stats = {"queued": 2, "queued_stt": 1, "running": 1, "running_stt": 1}
        with mock.patch.object(task_queue, "_task_stats", stats):
            reply = actions.handle_action({"action": "getTaskQueueInfo"}, {}, self.DEVICE)
        self.assertEqual((reply["UI_AUTO_STT"], reply["UI_TASK_NUM"]), (2, 3))


if __name__ == "__main__":
    unittest.main()
