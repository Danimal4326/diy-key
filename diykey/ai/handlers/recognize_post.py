# SPDX-License-Identifier: AGPL-3.0-or-later
"""The recognizeKeyFrames result POST, shared by recognize.py (tags, faces, plates) and
summary.py (the AI Summary that follows them)."""
import json
import logging
import time
import requests
from diykey.ai.handlers import common as handler_common
from diykey.protocol.ucp4 import state as ucp4_state

log = logging.getLogger("diykey.ucp4")

# (connect, read) seconds. Read was 15: live 2026-11-11 two results of ~1,300 timed out while a
# swapping UDM-Pro took longer than that to save them (its own log showed DB pool timeouts).
RESULT_POST_TIMEOUT = (10, 45)
RESULT_POST_RETRY_S = 3


def _post_recognize_result(console_host, mac_nosep, res_url, camera_id, event_id, result=None,
                           parts=None, images=None):
    """POST our recognize-anything result to resUrl.

    CONFIRMED from the real firmware's syswrapper.sh: this is multipart/form-data with the
    JSON under form field ``ram`` (optionally with per-tracker JPEG fields), not a plain JSON
    POST. `result` is a ramInferenceSchema dict from ram_tagger.build_result, or None.
    `parts` adds other JSON parts by field name (e.g. {"face": ..., "lpr": ...}) and
    `images` per-tracker JPEGs ({trackerID: jpeg_bytes}, field str(trackerID)).

    Protect validates each JSON part against its schema and rejects the whole multipart if
    any fails, or if their eventIds differ (Protect M/761379:343-375), so every part gets
    this task's eventId. A ram part without `description` fails ramInferenceSchema
    (M/315148) and takes face/lpr down with it, so without a RAM result the ram part is left
    out and Protect keys the save on lpr/face's eventId instead (M/618986:51). With no JSON
    part at all nothing is POSTed: an empty upload has no eventId, so Protect's save returns
    before touching the task (M/618986:46-55), and the task times out on Protect's side.

    Returns True when Protect answered 2xx.
    """
    if not res_url:
        log.warning("recognizeKeyFrames task had no resUrl, nothing to post")
        return False
    json_parts = {}
    for name, part in (("ram", result), *((parts or {}).items())):
        if not part:
            continue
        part = dict(part)
        if part.get("eventId") not in (None, event_id):
            log.warning("%s part for event %s carried eventId %r; replacing it",
                        name, event_id, part["eventId"])
        part["eventId"] = event_id
        json_parts[name] = part
    if not json_parts:
        log.info("event %s: no ram/face/lpr result; nothing to POST to %s", event_id, res_url)
        return False
    url = res_url if res_url.startswith("http") else \
        f"https://{console_host}:{ucp4_state.CONSOLE_INTERNAL_API_PORT}{res_url}"
    files = {name: (f"{name}.json", json.dumps(part), "application/json")
             for name, part in json_parts.items()}
    for tracker_id, jpeg in (images or {}).items():
        if jpeg:
            files[str(tracker_id)] = (f"{tracker_id}.jpg", jpeg, "image/jpeg")
    ids = handler_common._result_ids(res_url, event_id)
    for attempt in (1, 2):
        try:
            resp = requests.post(url, headers=handler_common._callback_headers(mac_nosep),
                                 files=files, cert=(ucp4_state.CERT_PATH, ucp4_state.KEY_PATH),
                                 verify=False, timeout=RESULT_POST_TIMEOUT)
            log.info("recognizeKeyFrames %s: POST %s [%s] -> %s: %s", ids, url,
                     ", ".join(files), resp.status_code, resp.text[:2000])
            return 200 <= resp.status_code < 300
        except requests.ConnectionError as e:  # includes ConnectTimeout, not ReadTimeout
            # Never reached Protect: safe to send again. A ReadTimeout is not retried (it
            # lands in RequestException below): Protect may have saved it, only slowly.
            if attempt == 2:
                log.warning("recognizeKeyFrames %s: POST %s failed: %r", ids, url, e)
                return False
            log.warning("recognizeKeyFrames %s: POST %s failed (%r); retrying once", ids, url, e)
            time.sleep(RESULT_POST_RETRY_S)
        except requests.RequestException as e:
            log.warning("recognizeKeyFrames %s: POST %s failed: %r", ids, url, e)
            return False
