# SPDX-License-Identifier: AGPL-3.0-or-later
"""RequestAI segment: object boxes for a video window or one image."""
import logging
import os
import uuid
import requests
from diykey.ai import clip_fetch
from diykey.ai import reid_model

from diykey.ai.handlers import common as handler_common
from diykey.protocol.ucp4 import state as ucp4_state
from diykey.ai.handlers import warmup

log = logging.getLogger("diykey.ucp4")


SEGMENT_MIN_CONF = 0.5  # trt_engine.py segment(conf_threshold=0.5)


def _segment_results(tagger, img):
    """fetchSegmentsResponseSchema results (M/370427) for the people in a frame. Coordinates are
    0..1000 and bbox is x1,y1,x2,y2 like the firmware (trt_engine.py postprocess). The firmware
    outlines each person with SmartSegment.engine (NVIDIA-only); here the outline is the
    detector's box, so a tap selects the rectangle rather than the silhouette."""
    h, w = img.shape[:2]
    results = []
    for label, score, (x, y, bw, bh) in tagger.detect(img):
        if label != "person" or score < SEGMENT_MIN_CONF:
            continue
        x0, y0, x1, y1 = (max(0, int(x)), max(0, int(y)), min(w, int(x + bw)), min(h, int(y + bh)))
        vec = reid_model.embed(img[y0:y1, x0:x1])
        if not vec:
            continue
        box = [int(x0 * 1000 / w), int(y0 * 1000 / h), int(x1 * 1000 / w), int(y1 * 1000 / h)]
        contour = [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]]
        results.append({"embedding": vec, "bbox": box, "contour": contour, "contours": [contour],
                        "objectType": "person"})
    return results


def _segment_video(console_host, mac_nosep, task_body):
    """RequestAI :7445/segment-video (M/126498 reidentifyFrame, firmware agent.py /segment-video):
    payload {cameraId, timestamp, videoUrl}; POST {"results": [...]} or {"error": ...} to resUrl.
    Like the firmware, only +-1 s of the +-5 s export is fetched."""
    import shutil

    import cv2
    payload = (task_body or {}).get("payload") or {}
    res_url = (task_body or {}).get("resUrl")
    if not res_url:
        return
    hdr, cert = handler_common._callback_headers(mac_nosep), (ucp4_state.CERT_PATH, ucp4_state.KEY_PATH)
    out, clip = {"error": "Failed to download video"}, None
    try:
        tagger = warmup._get_tagger()
        ts, url = int(payload["timestamp"]), str(payload["videoUrl"])
        if tagger is None or not reid_model.enabled() or not ucp4_state.STATE_DIR:
            out = {"error": "no re-ID model"}
        else:
            url = url.replace(f"start={ts - 5000}", f"start={ts - 1000}")
            url = url.replace(f"end={ts + 5000}", f"end={ts + 1000}")
            clip = clip_fetch.fetch_clip(
                clip_fetch.mp4_url(console_host, ucp4_state.CONSOLE_INTERNAL_API_PORT, url), hdr, cert,
                os.path.join(ucp4_state.STATE_DIR, "clips"), f"segment-{payload.get('cameraId')}-{ts}")
            frames = clip_fetch.extract_frames(clip, ts - 1000, [ts]) if clip else {}
            img = cv2.imread(frames[ts]) if ts in frames else None
            if img is not None:
                out = {"results": _segment_results(tagger, img)}
    except Exception as e:  # noqa: BLE001 -- Protect is waiting on this reply
        log.warning("segment-video failed: %r", e)
        out = {"error": "Internal server error"}
    finally:
        if clip:
            for path in (clip, clip + ".start"):
                try:
                    os.remove(path)
                except OSError:
                    pass
            shutil.rmtree(os.path.splitext(clip)[0], ignore_errors=True)
    url = handler_common._abs_url(console_host, res_url)
    try:
        resp = requests.post(url, headers=hdr, json=out, cert=cert, verify=False, timeout=15)
        log.info("segment-video %s: %s: POST %s -> %s", handler_common._result_ids(res_url),
                 f"{len(out['results'])} results" if "results" in out else out["error"], url,
                 resp.status_code)
    except requests.RequestException as e:
        log.warning("segment-video %s: POST %s failed: %r", handler_common._result_ids(res_url), url, e)


def _segment_image(console_host, mac_nosep, task_body):
    """RequestAI :7445/segment on a still: payload {imageUrl|reqUrl}; POST {"results": [...]}
    or {"error": ...} to resUrl, the same result shape as /segment-video."""
    import cv2

    payload = (task_body or {}).get("payload") or {}
    res_url = (task_body or {}).get("resUrl")
    if not res_url:
        return
    url = payload.get("imageUrl") or payload.get("reqUrl")
    out = {"error": "no image"}
    path = None
    try:
        tagger = warmup._get_tagger()
        if not tagger or not reid_model.enabled() or not ucp4_state.STATE_DIR:
            out = {"error": "no re-ID model"}
        elif url:
            path = os.path.join(ucp4_state.STATE_DIR, "clips", "segment",
                                f"segment-image-{uuid.uuid4().hex}.jpg")
            if clip_fetch.fetch_image(handler_common._abs_url(console_host, url), handler_common._callback_headers(mac_nosep),
                                      (ucp4_state.CERT_PATH, ucp4_state.KEY_PATH), path):
                img = cv2.imread(path)
                if img is not None:
                    out = {"results": _segment_results(tagger, img)}
    except Exception as e:  # noqa: BLE001 -- Protect is waiting on this reply
        log.warning("segment-image failed: %r", e)
        out = {"error": "Internal server error"}
    finally:
        if path:
            try:
                os.remove(path)
            except OSError:
                pass
    url = handler_common._abs_url(console_host, res_url)
    try:
        resp = requests.post(url, headers=handler_common._callback_headers(mac_nosep), json=out,
                             cert=(ucp4_state.CERT_PATH, ucp4_state.KEY_PATH), verify=False, timeout=15)
        log.info("segment-image %s: %s: POST %s -> %s", handler_common._result_ids(res_url),
                 f"{len(out['results'])} results" if "results" in out else out["error"], url,
                 resp.status_code)
    except requests.RequestException as e:
        log.warning("segment-image %s: POST %s failed: %r", handler_common._result_ids(res_url), url, e)
