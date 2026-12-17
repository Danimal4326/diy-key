# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for ai/speech_to_text.py against a fake transcription server."""
import email.parser
import http.server
import io
import json
import os
import shutil
import tempfile
import threading
import unittest
import wave
from unittest import mock

import numpy as np


from diykey.ai import speech_to_text as stt


def _wav(path, samples):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(stt.RATE)
        w.writeframes(b"".join(int(s).to_bytes(2, "little", signed=True) for s in samples))


class _FakeServer(http.server.BaseHTTPRequestHandler):
    requests = []
    auth = []
    status, reply, location = 200, b"", ""

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        type(self).auth.append(self.headers.get("Authorization"))
        if self.location and self.path != self.location:
            type(self).requests.append((self.path, {}))
            self.send_response(307)
            self.send_header("Location", self.location)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        msg = email.parser.BytesParser().parsebytes(
            b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + body)
        fields = {part.get_param("name", header="content-disposition"):
                  (part.get_filename(), part.get_payload(decode=True))
                  for part in msg.get_payload()}
        type(self).requests.append((self.path, fields))
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(self.reply)))
        self.end_headers()
        self.wfile.write(self.reply)

    def log_message(self, *args):
        pass


class TranscribeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeServer)
        cls.server.daemon_threads = True
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}/v3/audio/transcriptions"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _FakeServer.requests, _FakeServer.auth, _FakeServer.status = [], [], 200
        _FakeServer.location = ""
        _FakeServer.reply = json.dumps({"text": " Hello there. Bye.", "segments": [
            {"text": " Hello there.", "start": 0.0, "end": 1.5},
            {"text": " Bye.", "start": 1.5, "end": 2.25}]}).encode()
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)
        self.wav = os.path.join(self.d, "a.wav")
        _wav(self.wav, [0, 1000, -1000] * 100)

    def _env(self, **over):
        return {"DIYKEY_STT": "openai", "DIYKEY_STT_URL": self.url, "DIYKEY_STT_MODEL": "whisper",
                **over}

    def test_multipart_request_and_segments(self):
        segs = stt.transcribe(self.wav, self._env())
        self.assertEqual(segs, [{"start": 0.0, "end": 1.5, "text": " Hello there."},
                                {"start": 1.5, "end": 2.25, "text": " Bye."}])
        (path, fields), = _FakeServer.requests
        self.assertEqual(path, "/v3/audio/transcriptions")
        self.assertEqual(fields["model"], (None, b"whisper"))
        self.assertEqual(fields["timestamp_granularities[]"], (None, b"segment"))
        self.assertEqual(fields["response_format"], (None, b"verbose_json"))
        name, data = fields["file"]
        self.assertEqual(name, "audio.wav")
        with open(self.wav, "rb") as f:
            self.assertEqual(data, f.read())
        self.assertNotIn("language", fields)

    def test_language_when_set(self):
        stt.transcribe(self.wav, self._env(DIYKEY_STT_LANGUAGE="de"))
        self.assertEqual(_FakeServer.requests[0][1]["language"], (None, b"de"))

    def test_api_key_is_sent_as_a_bearer_token(self):
        stt.transcribe(self.wav, self._env(DIYKEY_STT_API_KEY="sk-test"))
        self.assertEqual(_FakeServer.auth, ["Bearer sk-test"])

    def test_server_error_raises(self):
        _FakeServer.status, _FakeServer.reply = 404, b'{"error": "graph not found"}'
        with self.assertRaisesRegex(RuntimeError, "404"):
            stt.transcribe(self.wav, self._env())

    def test_a_redirect_is_not_followed(self):
        _FakeServer.location = "/elsewhere"
        with self.assertRaisesRegex(RuntimeError, "307"):
            stt.transcribe(self.wav, self._env(DIYKEY_STT_API_KEY="sk-test"))
        self.assertEqual([path for path, _ in _FakeServer.requests], ["/v3/audio/transcriptions"])

    def test_bad_url_raises(self):
        with self.assertRaises(ValueError):
            stt.transcribe(self.wav, self._env(DIYKEY_STT_URL="127.0.0.1:8001"))

    def test_text_without_segments_is_one_line(self):
        _FakeServer.reply = b'{"text": " Hi."}'
        self.assertEqual(stt.transcribe(self.wav, self._env()),
                         [{"start": 0.0, "end": None, "text": " Hi."}])
        _FakeServer.reply = b'{"text": ""}'
        self.assertEqual(stt.transcribe(self.wav, self._env()), [])

    def test_warm_up_posts_one_second_of_silence(self):
        stt.warm_up(self._env())
        _, data = _FakeServer.requests[0][1]["file"]
        with wave.open(io.BytesIO(data)) as w:
            self.assertEqual((w.getnchannels(), w.getframerate(), w.getnframes()),
                             (1, 16000, 16000))


class EntriesTest(unittest.TestCase):
    START, END = 1_700_000_010_000, 1_700_000_020_000

    def test_epoch_ms_from_audio_start(self):
        segs = [{"start": 0.0, "end": 1.5, "text": " Hello there. "},
                {"start": 1.5, "end": 2.25, "text": "Bye."}]
        self.assertEqual(stt.stt_entries(segs, self.START, self.END, self.START), [
            {"startMs": self.START, "endMs": self.START + 1500, "text": "Hello there."},
            {"startMs": self.START + 1500, "endMs": self.START + 2250, "text": "Bye."}])

    def test_clamped_to_window(self):
        # The export can start before the window and run past it.
        segs = [{"start": 0.0, "end": 3.0, "text": "early"},
                {"start": 9.0, "end": 14.0, "text": "late"},
                {"start": 1.0, "end": None, "text": "open"}]
        got = stt.stt_entries(segs, self.START, self.END, self.START - 2000)
        self.assertEqual([(e["startMs"], e["endMs"]) for e in got], [
            (self.START, self.START + 1000), (self.START + 7000, self.END),
            (self.START, self.END)])
        for e in got:
            self.assertTrue(self.START <= e["startMs"] <= e["endMs"] <= self.END, e)

    def test_empty_and_punctuation_dropped(self):
        segs = [{"start": 0, "end": 1, "text": " "}, {"start": 1, "end": 2, "text": "."},
                {"start": 2, "end": 3, "text": None}, {"start": 3, "end": 4, "text": "Ok"}]
        self.assertEqual([e["text"] for e in stt.stt_entries(segs, 0, 10_000, 0)], ["Ok"])
        self.assertEqual(stt.stt_entries([], 0, 10_000, 0), [])


class MlxTest(unittest.TestCase):
    """DIYKEY_STT=mlx with a fake model; mlx-audio isn't needed."""
    ENV = {"DIYKEY_STT": "mlx"}

    def setUp(self):
        self.model = mock.Mock()
        self.model.generate.return_value = mock.Mock(text=" Hi.", segments=[
            {"start": 0.0, "end": 1.5, "text": " Hi.", "tokens": [1]}])
        patcher = mock.patch.object(stt, "_load_mlx", return_value=self.model)
        self.load = patcher.start()
        self.addCleanup(patcher.stop)
        for p in (mock.patch.dict(stt._mlx_loaded, clear=True),
                  mock.patch.object(stt, "_last_used", 0.0)):
            p.start()
            self.addCleanup(p.stop)
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        self.wav = os.path.join(d, "a.wav")
        _wav(self.wav, [0, 16384, -32768])

    def test_transcribes_the_samples_as_floats(self):
        self.assertEqual(stt.transcribe(self.wav, self.ENV),
                         [{"start": 0.0, "end": 1.5, "text": " Hi."}])
        (pcm,), kw = self.model.generate.call_args
        self.assertEqual(pcm.dtype, np.float32)
        self.assertEqual(pcm.tolist(), [0.0, 0.5, -1.0])
        # Any other verbose value prints the transcript or a progress bar to the log.
        self.assertEqual(kw, {"language": None, "verbose": None})

    def test_model_and_language_settings(self):
        stt.transcribe(self.wav, self.ENV)
        stt.transcribe(self.wav, {**self.ENV, "DIYKEY_STT_LANGUAGE": "de"})
        self.load.assert_called_once_with(stt.MLX_MODEL)
        self.assertEqual(self.model.generate.call_args[1]["language"], "de")
        stt.transcribe(self.wav, {**self.ENV, "DIYKEY_STT_MODEL": "~/whisper"})
        self.load.assert_called_with(os.path.expanduser("~/whisper"))
        self.assertEqual(len(stt._mlx_loaded), 1)

    def test_a_failed_load_raises(self):
        self.load.side_effect = ImportError("no mlx")
        with self.assertRaises(ImportError):
            stt.warm_up(self.ENV)
        self.assertEqual(stt._mlx_loaded, {})

    def test_unload_if_idle(self):
        self.assertFalse(stt.unload_if_idle(60, now=1e12))  # nothing loaded
        stt.warm_up(self.ENV)
        self.assertEqual(len(self.model.generate.call_args[0][0]), stt.RATE)
        self.assertFalse(stt.unload_if_idle(60, now=stt._last_used + 59))
        with stt._mlx_lock:
            self.assertFalse(stt.unload_if_idle(60, now=1e12))
        self.assertTrue(stt.unload_if_idle(60, now=stt._last_used + 60))
        self.assertEqual(stt._mlx_loaded, {})

    def test_enabled_only_with_mlx_audio(self):
        stt._warned.clear()
        self.addCleanup(stt._warned.clear)
        with mock.patch.object(stt, "mlx_installed", return_value=True):
            self.assertTrue(stt.enabled({"DIYKEY_STT": " MLX "}))
        with mock.patch.object(stt, "mlx_installed", return_value=False), \
                self.assertLogs("diykey.stt", "WARNING") as logs:
            self.assertFalse(stt.enabled(self.ENV))
            self.assertFalse(stt.enabled(self.ENV))
        self.assertEqual(len(logs.records), 1)


class SettingsTest(unittest.TestCase):
    URL = "http://127.0.0.1:8001/v3/audio/transcriptions"

    def test_enabled(self):
        self.assertTrue(stt.enabled({"DIYKEY_STT": "openai", "DIYKEY_STT_URL": self.URL}))
        self.assertTrue(stt.enabled({"DIYKEY_STT": " OpenAI ",
                                     "DIYKEY_STT_URL": " HTTPS://stt.example/v1/audio/transcriptions"}))
        for value in (None, "", "0", "off", "false"):
            env = {} if value is None else {"DIYKEY_STT": value}
            self.assertFalse(stt.enabled({**env, "DIYKEY_STT_URL": self.URL}), value)
        with self.assertLogs("diykey.stt", "WARNING"):
            self.assertFalse(stt.enabled({"DIYKEY_STT": "whisper", "DIYKEY_STT_URL": self.URL}))

    def test_openai_needs_an_http_url(self):
        stt._warned.clear()
        self.addCleanup(stt._warned.clear)
        with self.assertLogs("diykey.stt", "WARNING") as logs:
            for url in (None, "", "  ", "127.0.0.1:8001/v3/audio/transcriptions",
                        "ftp://stt.example/x"):
                env = {"DIYKEY_STT": "openai"}
                if url is not None:
                    env["DIYKEY_STT_URL"] = url
                self.assertFalse(stt.enabled(env), url)
                self.assertFalse(stt.enabled(env), url)
        # Once per setting: unset and blank are the same one.
        self.assertEqual(len(logs.records), 3, logs.output)

    def test_camera_allow_list(self):
        self.assertTrue(stt.camera_allowed("abc", {}))
        self.assertTrue(stt.camera_allowed("abc", {"DIYKEY_STT_CAMERAS": " , "}))
        env = {"DIYKEY_STT_CAMERAS": "AAA111, bbb222"}
        self.assertTrue(stt.camera_allowed("aaa111", env))
        self.assertTrue(stt.camera_allowed("bbb222", env))
        self.assertFalse(stt.camera_allowed("ccc333", env))
        self.assertFalse(stt.camera_allowed(None, env))


class TranscriptTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)
        self.clip = os.path.join(self.d, "ev1.mp4")
        open(self.clip, "wb").close()

    def _run(self, samples, segments=()):
        def fake_ffmpeg(cmd, **kw):
            self.cmd = cmd
            _wav(cmd[-1], samples)
            return mock.Mock(returncode=0, stderr="")

        transcribe = mock.Mock(return_value=list(segments))
        with mock.patch.object(stt.subprocess, "run", fake_ffmpeg), \
                mock.patch.object(stt, "transcribe", transcribe):
            got = stt.transcript(self.clip, 10_000, 20_000, 10_000)
        return got, transcribe

    def test_converts_transcribes_and_deletes_the_wav(self):
        (entries, timing), transcribe = self._run(
            [0, 5000] * 50, [{"start": 1.0, "end": 2.0, "text": " Hi."}])
        self.assertEqual(entries, [{"startMs": 11_000, "endMs": 12_000, "text": "Hi."}])
        self.assertEqual(self.cmd[self.cmd.index("-ar") + 1], "16000")
        self.assertEqual(self.cmd[self.cmd.index("-ac") + 1], "1")
        self.assertIn("pcm_s16le", self.cmd)
        transcribe.assert_called_once()
        self.assertEqual(set(timing), {"wav", "stt"})
        self.assertEqual(os.listdir(self.d), ["ev1.mp4"])

    def test_silence_is_not_sent(self):
        # Whisper answers digital silence with "Thank you.".
        (entries, _), transcribe = self._run([0, 3, -3] * 50)
        self.assertEqual(entries, [])
        transcribe.assert_not_called()

    def test_no_audio_raises(self):
        with mock.patch.object(stt.subprocess, "run",
                               return_value=mock.Mock(returncode=1, stderr="no stream")):
            with self.assertRaises(RuntimeError), self.assertLogs("diykey.stt", "WARNING"):
                stt.transcript(self.clip, 0, 1, 0)


if __name__ == "__main__":
    unittest.main()
