# SPDX-License-Identifier: AGPL-3.0-or-later
"""AI Summary: the one-image event description and the on-demand clip summary."""
import json
import logging
import os
import time
from urllib.parse import parse_qsl, urlsplit
import requests
from diykey.ai import clip_fetch
from diykey.ai import ram_tagger
from diykey.ai import vlm_describe
from diykey.ai import scene_memory
from diykey.protocol.ucp4.task_meta import EPOCH_MS_MIN, _flatten_meta, _meta_start_ms, _meta_wall_ms

from diykey.ai.handlers import common as handler_common
from diykey.protocol.ucp4 import flags as feature_flags
from diykey.ai.handlers import recognize_post
from diykey.protocol.ucp4 import state as ucp4_state
from diykey.protocol.ucp4 import tasks as task_queue

log = logging.getLogger("diykey.ucp4")


def _run_summary(console_host, mac_nosep, body, frames, scene):
    """The summary POST on its own queue, with its own "timing" line."""
    t0 = time.monotonic()
    try:
        _post_vlm_description(console_host, mac_nosep, body, frames, scene)
    finally:
        log.info("event %s: timing ms summary camera=%s wait=%d total=%d", body.get("event"),
                 body.get("camera"), getattr(task_queue._task_ctx, "wait_ms", 0),
                 (time.monotonic() - t0) * 1000)


def _vlm_key_ms(body, frames):
    """The ms of the still for the auto summary, picked like the AI Key 2.2.8 infer agent's
    keyFrameFile: of the thumbnailMeta moments (one full frame each), the one whose objects'
    confidences sum highest, the earliest on a tie. Without one, the first thumbnailMs frame
    (diy-key only), else the first key moment, as ui-vlm-agent falls back. None without a frame."""
    sums = {}
    for entry in _flatten_meta(body.get("thumbnailMeta")):
        try:
            ts = int(float(entry["ts"]))
            conf = float(entry["roi"].get("confidence") or 0)
        except (TypeError, ValueError):
            continue
        if ts in frames:
            sums[ts] = sums.get(ts, 0.0) + conf
    if sums:
        top = max(sums.values())
        return min(ts for ts, total in sums.items() if total == top)
    for ms in list(body.get("thumbnailMs") or []) + sorted(body.get("keyMoments") or []):
        if ms in frames:
            return ms
    return None


def _vlm_frame(body, frames):
    """Path of the frame _vlm_key_ms picks, or None."""
    ms = _vlm_key_ms(body, frames)
    return frames[ms] if ms is not None else None


# What triggered the event, for the auto summary. The firmware's auto summary gets no object
# type, box or history (fw 2.2.8 ui-vlm-agent app.py: one fixed prompt, one frame); Protect's Deep
# Understanding is the precedent for describing a crop of one object. From the whole frame a
# VLM describes passing cars as parked.
VLM_CROP_SCALE = 3.0  # boxes can land about 1 s off fast cars, so a tight crop misses them


VLM_EDGE_MARGIN = 20      # on 0..1000: a box this close to the frame edge is cut off or too near


VLM_EDGE_VEHICLE_SCALE = 1.5  # see _vlm_event_crop


_VLM_KIND = {"person": "person", "vehicle": "vehicle", "car": "vehicle", "truck": "vehicle",
             "bus": "vehicle", "motorcycle": "vehicle", "bicycle": "vehicle", "animal": "animal",
             "dog": "animal", "cat": "animal", "bird": "animal"}


_VLM_SUBJECT = {"person": ("person", "the person"), "vehicle": ("vehicle", "it"),
                "animal": ("animal", "it")}


def _valid_coord(coord):
    """[x, y, w, h] floats (0..1000) with a real area, or None."""
    try:
        x, y, w, h = (float(v) for v in coord[:4])
    except (TypeError, ValueError):
        return None
    return [x, y, w, h] if w > 0 and h > 0 else None


def _event_triggers(body):
    """[{ts, coord, objectType, trackerID}]: the objects that triggered this event, from
    thumbnailMeta, else roiMeta (roi a dict or a list; coord [x, y, w, h] on 0..1000)."""
    for key in ("thumbnailMeta", "roiMeta"):
        found = []
        for entry in _flatten_meta(body.get(key)):
            roi = entry["roi"]
            coord = _valid_coord(roi.get("coord"))
            try:
                ts = int(float(entry["ts"]))
            except (TypeError, ValueError):
                continue
            if coord:
                otype = roi.get("objectType") or (roi.get("attributes") or {}).get("objectType")
                found.append({"ts": ts, "coord": coord,
                              "objectType": str(otype).lower() if otype else None,
                              "trackerID": roi.get("trackerID", roi.get("trackerId"))})
        if found:
            return found
    return []


def _package_blockers(body):
    """[{ts, coord}] person and vehicle boxes Protect sent with the task (thumbnailMeta, roiMeta,
    personMeta, vehicleMeta), ts as wall-clock ms: a box inside one of them is being carried."""
    out = []
    metas = {k: _flatten_meta(body.get(k)) for k in ("personMeta", "vehicleMeta")}
    meta_start = _meta_start_ms(metas, int(body.get("start") or 0))
    for key in ("thumbnailMeta", "roiMeta", "personMeta", "vehicleMeta"):
        entries = metas.get(key) or _flatten_meta(body.get(key))
        for entry in entries:
            roi = entry["roi"]
            coord = _valid_coord(roi.get("coord"))
            otype = roi.get("objectType") or (roi.get("attributes") or {}).get("objectType")
            kind = ram_tagger.normalise_object_type(otype) or (
                "person" if key == "personMeta" else "vehicle" if key == "vehicleMeta" else "")
            if not coord or kind not in ("person", "vehicle"):
                continue
            try:
                ts = int(float(entry["ts"]))
            except (TypeError, ValueError):
                continue
            if key in metas:
                ts = _meta_wall_ms(ts, meta_start)
            out.append({"ts": ts, "coord": coord})
    return out


def _vlm_box_at_edge(coord):
    x, y, w, h = coord
    return (x < VLM_EDGE_MARGIN or y < VLM_EDGE_MARGIN or x + w > 1000 - VLM_EDGE_MARGIN
            or y + h > 1000 - VLM_EDGE_MARGIN)


def _vlm_trigger(triggers, key_ms):
    """The trigger box to describe on the key frame: a person if there is one, else the
    largest box. None when the key frame has no box."""
    group = [t for t in triggers if t["ts"] == key_ms]
    group = [t for t in group if t["objectType"] == "person"] or group
    return max(group, key=lambda t: t["coord"][2] * t["coord"][3], default=None)


def _vlm_event_crop(img, coord, object_type=None):
    """The box expanded to VLM_CROP_SCALE times its size about its centre, clamped to the frame
    and below the timestamp band the whole-frame path crops off; None if nothing is left.

    A vehicle box at the frame edge gets VLM_EDGE_VEHICLE_SCALE and keeps the band: the 3x crop
    would take in its neighbours and the band could cut it in half."""
    h, w = img.shape[:2]
    edge_vehicle = _VLM_KIND.get(object_type) == "vehicle" and _vlm_box_at_edge(coord)
    scale = VLM_EDGE_VEHICLE_SCALE if edge_vehicle else VLM_CROP_SCALE
    top = 0 if edge_vehicle else int(h * vlm_describe.CROP_TOP_FRAC)
    x, y, bw, bh = coord[0] * w / 1000, coord[1] * h / 1000, coord[2] * w / 1000, coord[3] * h / 1000
    cx, cy, half_w, half_h = x + bw / 2, y + bh / 2, bw * scale / 2, bh * scale / 2
    x0, x1 = max(0, int(cx - half_w)), min(w, int(cx + half_w))
    y0, y1 = max(top, int(cy - half_h)), min(h, int(cy + half_h))
    return img[y0:y1, x0:x1] if x1 - x0 >= 8 and y1 - y0 >= 8 else None


def _vlm_context(trigger):
    noun, pronoun = _VLM_SUBJECT.get(_VLM_KIND.get(trigger["objectType"]), ("object", "it"))
    return (f"This event was triggered by a moving {noun}. Describe {pronoun} and what "
            f"{'they are' if noun == 'person' else 'it is'} doing. "
            "Ignore parked or stationary objects.")


def _vlm_event_subject(body, frames):
    """(crop, context) for the object that triggered the event, or (None, None) to keep the
    firmware's whole-frame summary (setting off, no usable box, or no frame for it)."""
    import cv2
    if not feature_flags._truthy(os.environ.get("DIYKEY_VLM_EVENT_CONTEXT", "1")):
        return None, None
    trigger = _vlm_trigger(_event_triggers(body), _vlm_key_ms(body, frames))
    img = cv2.imread(frames[trigger["ts"]]) if trigger else None
    crop = _vlm_event_crop(img, trigger["coord"], trigger["objectType"]) if img is not None else None
    return (crop, _vlm_context(trigger)) if crop is not None else (None, None)


def _post_vlm_description(console_host, mac_nosep, body, frames, scene=None):
    """postVLM: the AI Key's VLM agent posts a second multipart after the RAM result, with
    only ram={eventId, status, description} (ui-vlm-agent app.py:376-405). Protect reads a
    ram without keyMomentsTags as a description update to the event (M/315148:99-105,
    M/618986:72-74 -> saveRamDescriptionEnhancement M/543268:18-29). cameraId is added: the
    firmware omits it, but Protect's description schema requires it (M/315148:99-104).

    Summarises the triggering object when the task names one (see _vlm_event_subject), and
    `scene` (scene_memory) adds what changed and what to leave out. Only the description
    string differs: no fields are added."""
    import cv2
    camera_id, event_id = body.get("camera"), body.get("event")
    img, context = _vlm_event_subject(body, frames)
    if img is not None:
        text = vlm_describe.describe(img, context=context, crop_top=False,
                                     camera=camera_id)
    else:
        path = _vlm_frame(body, frames)
        img = cv2.imread(path) if path else None
        if img is None:
            log.info("event %s: postVLM but no frame to describe", event_id)
            return
        context = scene_memory.ignore_context(scene)
        text = vlm_describe.describe(img, context=context or None, camera=camera_id)
    if not text:
        log.info("event %s: postVLM but no description", event_id)
        return
    text = scene_memory.summary_text(text, scene)
    log.info("event %s: summary %r (context %r)", event_id, text, context)
    recognize_post._post_recognize_result(console_host, mac_nosep, body.get("resUrl"), camera_id, event_id,
                                          {"cameraId": camera_id, "eventId": event_id, "status": "success",
                                           "description": text})


# requestAi's visionToLanguage target (Protect M/490990:11).
VLM_ON_DEMAND_URI = ":7968/on_demand_inference"


def _on_demand_frame_ms(timestamp, start):
    """Clip moment for visionToLanguage's timestamp. Protect builds the export as
    timestamp +/- 5 s (M/309156:22-30), so timestamp is epoch ms; a small value is taken as
    an offset from the export start in case another caller sends one (unverified)."""
    ts = int(float(timestamp))
    return ts if ts >= EPOCH_MS_MIN else int(start) + ts


def _summarize_clip(console_host, mac_nosep, payload):
    """(description, None) or (None, error) for an on-demand summary payload."""
    import cv2
    if not vlm_describe.enabled():
        return None, "AI summary is not enabled on this processor"
    video_url, ts = payload.get("videoUrl"), payload.get("timestamp")
    if not video_url or ts is None or not ucp4_state.STATE_DIR:
        return None, "missing videoUrl or timestamp"
    start = dict(parse_qsl(urlsplit(video_url).query)).get("start")
    try:
        start = int(start) if start else int(float(ts)) - 5000
        moment = _on_demand_frame_ms(ts, start)
    except (TypeError, ValueError):
        return None, f"bad timestamp {ts!r}"
    clips_dir = os.path.join(ucp4_state.STATE_DIR, "clips")
    clip = clip_fetch.fetch_clip(
        clip_fetch.mp4_url(console_host, ucp4_state.CONSOLE_INTERNAL_API_PORT, video_url),
        handler_common._callback_headers(mac_nosep), (ucp4_state.CERT_PATH, ucp4_state.KEY_PATH), clips_dir,
        f"{payload.get('eventId') or 'summary'}-summary")
    if not clip:
        return None, "could not fetch the clip"
    frames = clip_fetch.extract_frames(clip, start, [moment])
    img = cv2.imread(frames[moment]) if moment in frames else None
    clip_fetch.prune(clips_dir)
    if img is None:
        return None, "no frame at the timestamp"
    text = vlm_describe.describe(img, camera=payload.get("cameraId"))
    return (text, None) if text else (None, "no description")


def _on_demand_summary(console_host, mac_nosep, task_body):
    """RequestAI visionToLanguage: describe the frame at payload.timestamp and POST
    {"description": text} to resUrl. That is Protect's camera-upload callback, which resolves
    the waiting request with the body only when Content-Type is exactly application/json
    (M/854445:82-90) and then parses {description: string} (M/309156:18, 50-52) -- not the
    {model, result} wrapper the :7788 models get. Failures send {"error": ...}, which fails
    that parse, so Protect reports the summary as failed instead of waiting out 15 s."""
    res_url = task_body.get("resUrl")
    payload = task_body.get("payload") or {}
    try:
        text, error = _summarize_clip(console_host, mac_nosep, payload)
    except Exception as e:  # noqa: BLE001 -- Protect is waiting for an answer
        log.warning("on-demand summary failed: %r", e)
        text, error = None, "summary failed"
    reply = {"description": text} if text else {"error": error}
    log.info("on-demand summary camera %s at %s: %s", payload.get("cameraId"),
             payload.get("timestamp"), reply)
    if not res_url:
        log.warning("on-demand summary had no resUrl, nothing to post")
        return
    url = handler_common._abs_url(console_host, res_url)
    try:
        resp = requests.post(url, data=json.dumps(reply),
                             headers={**handler_common._callback_headers(mac_nosep),
                                      "Content-Type": "application/json"},
                             cert=(ucp4_state.CERT_PATH, ucp4_state.KEY_PATH), verify=False, timeout=15)
        log.info("on-demand summary %s: POST %s -> %s: %s",
                 handler_common._result_ids(res_url, payload.get("eventId")), url, resp.status_code,
                 resp.text[:300])
    except requests.RequestException as e:
        log.warning("on-demand summary %s: POST %s failed: %r",
                    handler_common._result_ids(res_url, payload.get("eventId")), url, e)
