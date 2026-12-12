# SPDX-License-Identifier: AGPL-3.0-or-later
"""speechToText: transcribe an event's audio and post the captions."""
import logging
import os
import time
import requests
from diykey.ai import clip_fetch
from diykey.ai import speech_to_text

from diykey.ai.handlers import common as handler_common
from diykey.protocol.ucp4 import errors
from diykey.protocol.ucp4 import state as ucp4_state
from diykey.protocol.ucp4 import tasks as task_queue

log = logging.getLogger("diykey.ucp4")

# Cameras already warned about, so a camera outside the list logs its refusal once.
_stt_refused_logged = set()


def _accept_speech_to_text(device_info, body):
    """Queue a speechToText task, or raise ActionError. An ack tells Protect the transcript is
    coming, so without STT, or for a camera outside DIYKEY_STT_CAMERAS, the request fails."""
    if not speech_to_text.enabled():
        log.warning("speechToText refused: DIYKEY_STT is off")
        raise errors.ActionError(errors.UNKNOWN_ACTION_CODE, "speechToText is not supported")
    camera = str(body.get("camera") or "")
    if not speech_to_text.camera_allowed(camera):
        if camera not in _stt_refused_logged:
            _stt_refused_logged.add(camera)
            log.warning("speechToText refused for camera %s: not in DIYKEY_STT_CAMERAS", camera)
        raise errors.ActionError(errors.STT_REFUSED_CODE, "speechToText is not enabled for this camera")
    task_queue._submit_task("speechToText", _handle_speech_to_text,
                 (device_info["console_host"], device_info["mac_nosep"], body), group="stt")


def _handle_speech_to_text(console_host, mac_nosep, body):
    """Fetch the audio-only export (reqUrl), transcribe it and POST {camera, event, stt} to
    resUrl (/internal/aiprocessors/speech-to-text, IS-STT). Nothing is posted when a step
    fails: Protect then fails the task at its timeout instead of storing an empty transcript."""
    camera, event = body.get("camera"), body.get("event")
    req_url, res_url = body.get("reqUrl"), body.get("resUrl")
    try:
        start, end = int(body["start"]), int(body["end"])
    except (KeyError, TypeError, ValueError):
        start = end = None
    if not (camera and event and req_url and res_url and ucp4_state.STATE_DIR) or start is None:
        log.warning("speechToText without camera/event/start/end/reqUrl/resUrl (or state dir)"
                    ": %s", {k: body.get(k) for k in ("camera", "event", "start", "end")})
        return
    stt_dir = os.path.join(ucp4_state.STATE_DIR, "clips", "stt")
    hdr, cert = handler_common._callback_headers(mac_nosep), (ucp4_state.CERT_PATH, ucp4_state.KEY_PATH)
    t0 = time.monotonic()
    clip = clip_fetch.fetch_clip(clip_fetch.mp4_url(console_host, ucp4_state.CONSOLE_INTERNAL_API_PORT,
                                                    req_url), hdr, cert, stt_dir, event)
    fetch_ms = int((time.monotonic() - t0) * 1000)
    if not clip:
        log.warning("speechToText event=%s: no audio export; nothing posted", event)
        return
    try:
        stt, timing = speech_to_text.transcript(clip, start, end,
                                                clip_fetch.real_start(clip, start))
    except Exception as e:  # noqa: BLE001 -- ffmpeg, the server or its reply
        log.warning("speechToText event=%s failed: %r; nothing posted", event, e)
        return
    finally:
        for path in (clip, clip + ".start"):
            try:
                os.remove(path)
            except OSError:
                pass
    # An empty list stores no rows and leaves the event's metadata alone, but completes the
    # task (saveSpeechToText); the route accepts it (z.array, no minimum).
    out = {"camera": camera, "event": event, "stt": stt}
    url = handler_common._abs_url(console_host, res_url)
    summary = (f"speechToText event={event} camera={camera}: {len(stt)} segments, "
               f"{sum(len(e['text']) for e in stt)} chars, fetch={fetch_ms} ms "
               f"wav={timing['wav']} ms stt={timing['stt']} ms")
    try:
        resp = requests.post(url, headers=hdr, json=out, cert=cert, verify=False, timeout=15)
        log.info("%s; POST -> %s: %s", summary, resp.status_code, resp.text[:100])
    except requests.RequestException as e:
        log.warning("%s; POST %s failed: %r", summary, url, e)
