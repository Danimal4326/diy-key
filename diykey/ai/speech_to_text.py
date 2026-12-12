# SPDX-License-Identifier: AGPL-3.0-or-later
"""Speech to text for Protect's ``speechToText`` task.

Protect sends it for a smartAudioDetect event in which the camera heard speech (alrmSpeak). reqUrl
is an audio-only MP4 export of the event window; the transcript goes to resUrl as
``{camera, event, stt: [{startMs, endMs, text}]}`` (dispatchSpeechToText,
aiprocessorsInternalRouter, Protect 7.3.74). startMs/endMs are epoch ms: the player shows a line
while start <= wall clock <= end, and nothing subtracts the event start (RESEARCH-TRIGGERS §3).

The model runs in another process behind an OpenAI-compatible transcription endpoint, e.g.
OpenVINO Model Server's speech2text with Whisper (deploy/docker/compose.stt.yaml):

  DIYKEY_STT           ``openai`` turns it on; unset/off/0 leaves it off and unadvertised
  DIYKEY_STT_URL       full transcription URL (OVMS: http://127.0.0.1:8001/v3/audio/transcriptions);
                       without an http(s) URL speech to text stays off
  DIYKEY_STT_MODEL     the model name the server expects
  DIYKEY_STT_LANGUAGE  ISO-639-1 code; unset = the model detects it
  DIYKEY_STT_CAMERAS   comma-separated camera ids; when set, other cameras are refused before
                       any of their audio is fetched

It writes what people say near the cameras into the console's database, so it is opt-in, and
transcript text is logged at DEBUG only.
"""
import io
import logging
import os
import subprocess
import time
import wave

import numpy as np
import requests

log = logging.getLogger("diykey.stt")

RATE = 16000
# Protect waits 30 min for an STT task (resolveTaskTimeoutMs); a 5-minute event, its
# longest audio event (RESEARCH-TRIGGERS §3), took 24 s on an iGPU.
TIMEOUT_S = 300
# int16 peak below which the audio is digital silence: Whisper answers that with "Thank you.".
SILENT_PEAK = 10

_warned = set()


def enabled(env=None):
    """True when DIYKEY_STT=openai has a server to send audio to. Advertised without one,
    every speechToText task would be accepted and then wait out Protect's timeout."""
    env = os.environ if env is None else env
    value = (env.get("DIYKEY_STT") or "").strip().lower()
    if value in ("", "0", "off", "false", "no"):
        return False
    if value != "openai":
        if value not in _warned:
            _warned.add(value)
            log.warning("DIYKEY_STT=%r unknown (want openai or off); speech to text is off",
                        value)
        return False
    url = (env.get("DIYKEY_STT_URL") or "").strip()
    if not url.lower().startswith(("http://", "https://")):
        if ("url", url) not in _warned:
            _warned.add(("url", url))
            log.warning("DIYKEY_STT=openai needs DIYKEY_STT_URL, the server's http(s) "
                        "transcription URL (got %r); speech to text is off", url)
        return False
    return True


def allowed_cameras(env=None):
    """The DIYKEY_STT_CAMERAS ids (lower case), or None when every camera is allowed."""
    env = os.environ if env is None else env
    ids = {c.strip().lower() for c in (env.get("DIYKEY_STT_CAMERAS") or "").split(",")}
    ids.discard("")
    return ids or None


def camera_allowed(camera, env=None):
    ids = allowed_cameras(env)
    return ids is None or str(camera or "").strip().lower() in ids


def to_wav(src, dst, ffmpeg="ffmpeg"):
    """The first audio stream of src as 16 kHz mono PCM WAV; True when dst was written."""
    try:
        r = subprocess.run([ffmpeg, "-v", "error", "-y", "-i", src, "-vn", "-ac", "1",
                            "-ar", str(RATE), "-c:a", "pcm_s16le", dst],
                           capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("ffmpeg failed for %s: %r", src, e)
        return False
    if r.returncode != 0 or not os.path.exists(dst):
        log.warning("no audio from %s: %s", src, r.stderr.strip()[:300])
        return False
    return True


def is_silent(wav_path):
    with wave.open(wav_path, "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return pcm.size == 0 or int(np.abs(pcm.astype(np.int32)).max()) < SILENT_PEAK


def _post(wav_bytes, env=None):
    env = os.environ if env is None else env
    url = (env.get("DIYKEY_STT_URL") or "").strip()
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("DIYKEY_STT_URL must be the server's http(s) transcription URL")
    # OpenAI's API returns segments only with verbose_json; OVMS accepts it and ignores it.
    data = {"model": (env.get("DIYKEY_STT_MODEL") or "").strip(),
            "response_format": "verbose_json", "timestamp_granularities[]": "segment"}
    language = (env.get("DIYKEY_STT_LANGUAGE") or "").strip()
    if language:
        data["language"] = language
    headers = {}
    api_key = (env.get("DIYKEY_STT_API_KEY") or "").strip()
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    resp = requests.post(url, data=data, headers=headers,
                         files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                         timeout=TIMEOUT_S, allow_redirects=False)
    # A followed redirect would send the audio (and on the same host the key) somewhere else.
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    return resp.json()


def transcribe(wav_path, env=None):
    """[{start, end, text}] in seconds from the start of the audio; raises on a server error."""
    with open(wav_path, "rb") as f:
        reply = _post(f.read(), env)
    segments = reply.get("segments")
    if segments is None:
        # A server that ignores timestamp_granularities: the whole audio is one line.
        text = reply.get("text") or ""
        return [{"start": 0.0, "end": None, "text": text}] if text.strip() else []
    return [{"start": s.get("start") or 0.0, "end": s.get("end"), "text": s.get("text") or ""}
            for s in segments]


def stt_entries(segments, start_ms, end_ms, audio_start_ms):
    """Protect's stt list: epoch-ms lines clamped to the event window [start_ms, end_ms].
    Lines with no letter or digit are dropped (Whisper writes "." for noise)."""
    out = []
    for seg in segments:
        text = str(seg.get("text") or "").strip()
        if not any(ch.isalnum() for ch in text):
            continue
        s = audio_start_ms + float(seg.get("start") or 0.0) * 1000
        e = end_ms if seg.get("end") is None else audio_start_ms + float(seg["end"]) * 1000
        s = int(round(min(max(s, start_ms), end_ms)))
        e = int(round(min(max(e, s), end_ms)))
        out.append({"startMs": s, "endMs": e, "text": text})
    return out


def transcript(clip_path, start_ms, end_ms, audio_start_ms, env=None):
    """(stt list, timings) for an exported clip; raises when the audio or the server fails.
    The WAV is deleted afterwards; the clip is the caller's."""
    wav = os.path.splitext(clip_path)[0] + ".wav"
    t0 = time.monotonic()
    try:
        if not to_wav(clip_path, wav):
            raise RuntimeError("no audio in the export")
        t1 = time.monotonic()
        segments = [] if is_silent(wav) else transcribe(wav, env)
        t2 = time.monotonic()
    finally:
        try:
            os.remove(wav)
        except OSError:
            pass
    entries = stt_entries(segments, start_ms, end_ms, audio_start_ms)
    for e in entries:
        log.debug("stt %d-%d: %s", e["startMs"], e["endMs"], e["text"])
    return entries, {"wav": int((t1 - t0) * 1000), "stt": int((t2 - t1) * 1000)}


def warm_up(env=None):
    """One second of silence to the server, so the first event doesn't pay for its start."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(b"\0\0" * RATE)
    _post(buf.getvalue(), env)
