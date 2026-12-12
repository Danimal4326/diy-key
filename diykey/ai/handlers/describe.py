# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deep Analysis: RequestAI describe and generate-embeddings, Protect's describe prompts and
attribute labels, and the deadline Protect allows."""
import logging
import os
import re
import time
from urllib.parse import parse_qsl, urlsplit
import requests
from diykey.core import config
from diykey.ai import clip_fetch
from diykey.ai import ram_tagger
from diykey.ai import e5_embed
from diykey.ai import reid_model
from diykey.ai import vlm_describe

from diykey.ai.handlers import common as handler_common
from diykey.protocol.ucp4 import flags as feature_flags
from diykey.protocol.ucp4 import state as ucp4_state
from diykey.ai.handlers import warmup

log = logging.getLogger("diykey.ucp4")


# Deep Understanding targets (Protect M/851272:196-255).
DESCRIBE_URI = ":7968/describe"


EMBED_URI = ":7445/generate-embeddings"


SEGMENT_URI = ":7445/segment-video"


SEGMENT_IMAGE_URI = ":7445/segment"


SEARCH_RERANK_URI = ":7445/search-reranking"


DESCRIBE_MODEL = "diykey-vlm"


PPE_MODEL = "ppe_mlabel"


# Protect's describe prompts (changeDescribePrompts) are keyed by describeComboKey and arrive
# base64. DIYKEY_DESCRIBE_ATTRS (off: a small VLM's JSON is unproven) runs the prompt for the
# session's main object for Protect's VLM-only attributes (carry, ageRange, vehicleBrand, ...).
# Without an objectType in the request, the frame's first family in this order.
_ATTR_FAMILIES = ("person", "vehicle", "animal")


# The detector has no face class; a face is found inside its person's box.
_BOX_FAMILY = {"face": "person"}


# Prompt keys to try per main object, first found wins: a face session uses its person's
# prompt when Protect sent no face one.
_PROMPT_KEYS = {"face": ("face", "face+person", "person")}


def _attribute_prompt(prompts, fam):
    """The stored prompt config for main object ``fam``, or None without a usable one."""
    for key in _PROMPT_KEYS.get(fam, (fam,)):
        cfg = prompts.get(key)
        if isinstance(cfg, dict) and cfg.get("systemPrompt") and cfg.get("userPrompt"):
            return cfg
    return None


def _describe_prompt_configs():
    """Stored describe prompts, decoded, keyed by describeComboKey ({} before any arrive)."""
    record = config.read_describe_prompts(ucp4_state.STATE_DIR)
    # "prompts" is the file's other layout (decoded prompts only). Protect won't resend while
    # the stored hash matches, so it has to stay readable.
    prompts = record.get("decoded") or record.get("prompts")
    return prompts if isinstance(prompts, dict) else {}


def _clear_describe_prompts():
    try:
        os.remove(config.describe_prompts_path(ucp4_state.STATE_DIR))
    except OSError:
        pass


def _attribute_labels(tagger, img, main_object=None, box=None, deadline=None, camera=None):
    """VLM key:value labels for the session's main object with Protect's prompt for its type,
    or [] (off, no prompt, nothing detected, VLM failure, too little time left).

    main_object: _describe_main_object of the request, or None to take the frame's first
    family. box: that object's pixel box (x, y, w, h) from the request; without it, the
    largest detector box of the family. deadline: time.monotonic() by which the VLM must
    have answered."""
    if not feature_flags._truthy(os.environ.get("DIYKEY_DESCRIBE_ATTRS")):
        return []
    prompts = _describe_prompt_configs()
    if not prompts:
        return []
    fam = main_object
    if box is None:
        if tagger is None:
            return []
        best = {}
        for label, _score, (x, y, bw, bh) in tagger.detect(img):
            f = next((f for f, members in ram_tagger.FAMILY.items() if label in members), None)
            if f and bw * bh > best.get(f, (0, None))[0]:
                best[f] = (bw * bh, (x, y, bw, bh))
        if fam is None:
            fam = next((f for f in _ATTR_FAMILIES if f in best and f in prompts), None)
        box = best.get(_BOX_FAMILY.get(fam, fam), (0, None))[1]
    cfg = _attribute_prompt(prompts, fam) if fam else None
    if box is None or cfg is None:
        return []
    h, w = img.shape[:2]
    x, y, bw, bh = box
    margin = float(cfg.get("bboxMargin") or 0)
    mx, my = (bw * margin, bh * margin) if margin < 1 else (margin, margin)
    x0, y0 = max(0, int(x - mx)), max(0, int(y - my))
    x1, y1 = min(w, int(x + bw + mx)), min(h, int(y + bh + my))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return []
    kwargs = {"kind": fam, "camera": camera}
    if deadline is not None:
        left = deadline - time.monotonic()
        if left < DESCRIBE_MIN_CALL_S:
            log.info("describe attributes (%s) skipped: %.1f s left for the description",
                     fam, left)
            return []
        kwargs["timeout"] = left
    labels = vlm_describe.attributes(img[y0:y1, x0:x1], cfg["systemPrompt"], cfg["userPrompt"],
                                     **kwargs)
    log.info("describe attributes (%s): %s", fam, labels)
    return labels


def _request_box(coord, img):
    """The pixel box (x, y, w, h) of a request coord [x, y, w, h] (top-left, 0..1000 of the
    frame), or None when coord is not one."""
    try:
        x, y, bw, bh = (float(v) for v in coord[:4])
    except (TypeError, ValueError):
        return None
    if bw <= 0 or bh <= 0:
        return None
    h, w = img.shape[:2]
    return x * w / 1000, y * h / 1000, bw * w / 1000, bh * h / 1000


def _dict_entries(items):
    """The dict entries of a request list; a null or malformed entry is skipped."""
    return [x for x in items if isinstance(x, dict)] if isinstance(items, list) else []


def _as_int(value):
    """``value`` as an int (epoch ms), or None when it is not a number."""
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _describe_frame(console_host, mac_nosep, payload, main_object=None):
    """(img, coord): the BGR still a describe task is about, or None, and the main object's
    box in it when the request gives one. The still is the middle main_object entry (any
    object's when none is of that type) of the first video that yields a frame (Protect sends
    `videos` [{reqUrl, objects:[{ts, coord, objectType, objectId}]}] from the close pass and
    `images` [{reqUrl, thumbnailId, objectId, objectType}] from the open pass,
    composeDescribeCalls, Protect 7.3.74; reqUrl's start/end are epoch ms like every export),
    else the first fetched image of the main object (any image when none is; no coord).
    Entries that are not objects, and objects without a numeric ts, are skipped."""
    import cv2
    clips_dir = os.path.join(ucp4_state.STATE_DIR, "clips")
    hdr, cert = handler_common._callback_headers(mac_nosep), (ucp4_state.CERT_PATH, ucp4_state.KEY_PATH)
    tag = re.sub(r"[^A-Za-z0-9_.-]", "_", str(payload.get("event") or "describe"))
    img, coord = None, None
    for i, video in enumerate(_dict_entries(payload.get("videos"))):
        req = video.get("reqUrl")
        if not isinstance(req, str):
            continue
        objs = sorted((o for o in _dict_entries(video.get("objects"))
                       if _as_int(o.get("ts")) is not None), key=lambda o: _as_int(o["ts"]))
        mine = [o for o in objs if main_object
                and ram_tagger.normalise_object_type(o.get("objectType")) == main_object]
        objs = mine or objs
        start = _as_int(dict(parse_qsl(urlsplit(req).query)).get("start"))
        if not objs or start is None:
            continue
        clip = clip_fetch.fetch_clip(clip_fetch.mp4_url(console_host, ucp4_state.CONSOLE_INTERNAL_API_PORT,
                                                        req), hdr, cert, clips_dir,
                                     f"{tag}-describe{i}")
        if not clip:
            continue
        obj = objs[len(objs) // 2]
        moment = _as_int(obj["ts"])
        frames = clip_fetch.extract_frames(clip, start, [moment])
        img = cv2.imread(frames[moment]) if moment in frames else None
        if img is not None:
            coord = obj.get("coord") if mine else None
            break
    if img is None:
        images = list(enumerate(_dict_entries(payload.get("images"))))
        mine = [(i, im) for i, im in images if main_object
                and ram_tagger.normalise_object_type(im.get("objectType")) == main_object]
        for i, image in mine or images:
            req = image.get("reqUrl")
            path = os.path.join(clips_dir, "describe", f"{tag}-{i}.jpg")
            if (isinstance(req, str) and req
                    and clip_fetch.fetch_image(handler_common._abs_url(console_host, req), hdr, cert, path)):
                img = cv2.imread(path)
                if img is not None:
                    break
    clip_fetch.prune(clips_dir)
    return img, coord


# Protect labels a session by its main object, ranked person > face > vehicle > animal
# (pickPrimaryRepresentative, Protect 7.3.74).
_MAIN_OBJECT_RANK = ("person", "face", "vehicle", "animal")


def _describe_main_object(payload):
    """The family Protect ranks first among the describe request's objects (videos[].objects[],
    images[]), or None when none carries an objectType."""
    entries = [o for video in _dict_entries(payload.get("videos"))
               for o in _dict_entries(video.get("objects"))]
    entries += _dict_entries(payload.get("images"))
    types = {ram_tagger.normalise_object_type(o.get("objectType")) for o in entries}
    return next((t for t in _MAIN_OBJECT_RANK if t in types), None)


def _describe_labels(img, main_object=None, box=None):
    """Protect key:value attribute labels (gender:male, upperClothingColor:red,
    vehicleType:car, species:dog, ...) from the frame's ram_tagger tags when DIYKEY_RAM_MODEL
    loads, else None. Bare tags are not sent: sanitizeSessionLabels drops any label without
    a known "key:" (see ram_tagger.describe_labels).

    main_object: _describe_main_object of the request. When given, only labels of its family
    are kept (ram_tagger.main_family_labels). A color: label (from the vehicle's own crop) is
    added only when that is a vehicle; with None, when the frame's tags have a vehicle and no
    person. box: the vehicle's pixel box from the request, the same crop the attribute prompt
    gets; else the largest detector box."""
    tagger = warmup._get_tagger()
    if not tagger:
        return None
    try:
        tags = [t["tag"] for t in tagger.tag_frame(img)]
        families = {ram_tagger.normalise_object_type(t) for t in tags}
        families |= {fam for fam, members in ram_tagger.FAMILY.items()
                     if any(t in members for t in tags)}
        requested = main_object
        if main_object is None:
            main_object = next((f for f in _MAIN_OBJECT_RANK if f in families), None)
        # [] rather than None: the frame's tags must not give the colour either.
        objects = (ram_tagger.vehicle_crop_objects(tagger, img, box)
                   if main_object == "vehicle" else [])
        labels = ram_tagger.main_family_labels(
            ram_tagger.describe_labels(tags, families, objects), requested)
    except Exception as e:  # noqa: BLE001 -- labels are optional
        log.warning("describe: tagging failed: %r", e)
        return None
    return labels or None


# Namespaces with one value per object. The VLM answers them from the main object's crop, the
# tagger from the whole frame, so the VLM's value wins. Lower-case: keys are compared so.
_SINGLE_VALUED_NAMESPACES = {"gender", "vehicletype", "species"}


def _merge_describe_labels(tag_labels, attrs, main_object=None):
    """The VLM's attribute labels first, then the tagger's not already there. A tagger color:
    comes from the vehicle's own crop and replaces every VLM color:, so the session keeps one
    colour. With the request's main_object, a VLM value for a _SINGLE_VALUED_NAMESPACES key
    drops the tagger's other values of it."""
    def key(label):
        return label.partition(":")[0].strip().lower()

    tag_labels, attrs = tag_labels or [], attrs or []
    if any(key(x) == "color" for x in tag_labels):
        attrs = [x for x in attrs if key(x) != "color"]
    if main_object:
        answered = {key(x) for x in attrs} & _SINGLE_VALUED_NAMESPACES
        tag_labels = [x for x in tag_labels if key(x) not in answered]
    return attrs + [x for x in tag_labels if x not in attrs]


def _describe_failed(payload, reason):
    ids = [im.get("objectId") for im in payload.get("images") or []
           if isinstance(im, dict) and im.get("objectId") is not None]
    return [{"objectId": oid, "reason": reason} for oid in ids] or [{"reason": reason}]


def _desc_embedding(text):
    """The description's e5 vector for descEmbedding, or None when e5 is off or fails."""
    if not e5_embed.enabled():
        if feature_flags._truthy(os.environ.get("DIYKEY_DESC_EMBED")):
            log.warning("DIYKEY_DESC_EMBED needs DIYKEY_E5_MODEL (multilingual-e5-small); "
                        "descEmbedding omitted")
        return None
    if not feature_flags._enabled(os.environ, "DIYKEY_DESC_EMBED"):
        return None
    try:
        vec = e5_embed.passage_embed(text)
    except Exception as e:  # noqa: BLE001 -- the description still goes out
        log.warning("describe: e5 embedding failed: %r", e)
        return None
    return vec if vec and len(vec) == e5_embed.DIM else None


# Just under the 3 minutes after which Protect fails a describe task (resolveTaskTimeoutMs,
# Protect 7.3.74); it does not enforce the request's own timeoutMs.
DESCRIBE_DEADLINE_S = 170.0


DESCRIBE_DEADLINE_BOUNDS_S = (10.0, 1800.0)


# With less time left than this, a VLM call would only time out.
DESCRIBE_MIN_CALL_S = 3.0


_describe_deadline_warned = set()


def _describe_deadline_s(env=None):
    """Seconds from a describe task's arrival by which its VLM calls must finish
    (DIYKEY_DESCRIBE_DEADLINE_S), or DESCRIBE_DEADLINE_S with one warning when the setting is
    not a number within DESCRIBE_DEADLINE_BOUNDS_S."""
    env = os.environ if env is None else env
    raw = (env.get("DIYKEY_DESCRIBE_DEADLINE_S") or "").strip()
    if not raw:
        return DESCRIBE_DEADLINE_S
    lo, hi = DESCRIBE_DEADLINE_BOUNDS_S
    try:
        value = float(raw)
    except ValueError:
        value = None
    if value is not None and lo <= value <= hi:
        return value
    if raw not in _describe_deadline_warned:
        _describe_deadline_warned.add(raw)
        log.warning("DIYKEY_DESCRIBE_DEADLINE_S=%r is not a number of seconds from %g to %g; "
                    "using %g", raw, lo, hi, DESCRIBE_DEADLINE_S)
    return DESCRIBE_DEADLINE_S


def _handle_describe(console_host, mac_nosep, task_body, version=None, received=None):
    """RequestAI :7968/describe (deep mode): describe one representative frame and POST
    {camera, event, pass, description, labels?, descEmbedding?, model, version?} to resUrl
    (/internal/aiprocessors/descriptions/<taskId>, schema M/761379:420-466). An empty
    description is how a failure is reported: saveDescriptions then logs "leaving session for
    retry" and completes the task instead of waiting out Protect's task timeout.
    descEmbedding fills smartDetectSessionsSearch.descEmbedding vector(384), the column session
    search ranks by (readRankedSessionIds): e5_embed's passage vector, sent
    when DIYKEY_E5_MODEL is set unless DIYKEY_DESC_EMBED=0. Without it no session is ever found.

    version: Protect only checks it is a string; a real key's value is unknown, so the firmware
    version stands in. received: time.monotonic() when the task arrived (default: now); the
    VLM calls must finish _describe_deadline_s() after it, else it posts failed "out of time"."""
    deadline = (time.monotonic() if received is None else received) + _describe_deadline_s()
    payload = (task_body or {}).get("payload") or {}
    res_url = (task_body or {}).get("resUrl")
    body = {"camera": payload.get("camera"), "event": payload.get("event"),
            "pass": payload.get("pass"), "description": "", "model": DESCRIBE_MODEL}
    if version:
        body["version"] = str(version)
    if not res_url or not ucp4_state.STATE_DIR:
        log.warning("describe without resUrl (or state dir): %s", task_body)
        return
    if not vlm_describe.enabled():
        body["failed"] = _describe_failed(payload,
                                          "AI summary is not enabled on this processor")
    else:
        main = _describe_main_object(payload)
        try:
            img, coord = _describe_frame(console_host, mac_nosep, payload, main)
        except Exception as e:  # noqa: BLE001 -- Protect must still get its failure POST
            log.warning("describe %s: no frame: %r", payload.get("event"), e)
            img, coord = None, None
        text, reason = None, "no frame"
        if img is not None:
            left = deadline - time.monotonic()
            if left < DESCRIBE_MIN_CALL_S:
                reason = "out of time"
                log.warning("describe %s: %.1f s left of Protect's limit; not described",
                            payload.get("event"), left)
            else:
                text = vlm_describe.describe(img, timeout=min(vlm_describe.summary_timeout(),
                                                              left),
                                             camera=payload.get("camera"))
                reason = "no description"
        if not text:
            body["failed"] = _describe_failed(payload, reason)
        else:
            body["description"] = text
            box = _request_box(coord, img)
            try:
                labels = _merge_describe_labels(
                    _describe_labels(img, main, box),
                    _attribute_labels(warmup._get_tagger(), img, main, box, deadline=deadline,
                                      camera=payload.get("camera")), main)
            except Exception as e:  # noqa: BLE001 -- the description still goes out
                log.warning("describe %s: labels failed: %r", payload.get("event"), e)
                labels = None
            if labels:
                body["labels"] = labels
            vec = _desc_embedding(text)
            if vec:
                body["descEmbedding"] = vec
    url = handler_common._abs_url(console_host, res_url)
    try:
        resp = requests.post(url, headers=handler_common._callback_headers(mac_nosep), json=body,
                             cert=(ucp4_state.CERT_PATH, ucp4_state.KEY_PATH), verify=False, timeout=15)
        log.info("describe %s pass=%s: POST %s -> %s: %s", handler_common._result_ids(res_url, body["event"]),
                 body["pass"], url, resp.status_code, resp.text[:300])
    except requests.RequestException as e:
        log.warning("describe %s: POST %s failed: %r", handler_common._result_ids(res_url, body["event"]), url,
                    e)


def _handle_generate_embeddings(console_host, mac_nosep, task_body):
    """RequestAI :7445/generate-embeddings (M/851272:212-225): payload {camera, event,
    images:[{reqUrl, thumbnailId, objectId, ...}]}; reply POSTs {camera, event, embeddings:
    [{objectId, objectType, reidEmbed, model, dim}], failed:[{objectId, reason}]} to resUrl
    (schema M/761379:376-400; saveEmbeddings M/579892:21-70 keeps only vectors for person objects
    of that event and groups them into sessions). This table is vector(512) per protocol.md §6,
    so the model's native vector is sent; ramDetections.reidEmbedding is the 1024-d padded one.
    Without DIYKEY_REID_MODEL, or per crop that cannot be fetched/embedded, objects are
    reported failed so the task completes at once instead of timing out."""
    import cv2
    payload = (task_body or {}).get("payload") or {}
    res_url = (task_body or {}).get("resUrl")
    if not res_url:
        return
    embeddings, failed = [], []
    on = reid_model.enabled() and bool(ucp4_state.STATE_DIR)
    hdr, cert = handler_common._callback_headers(mac_nosep), (ucp4_state.CERT_PATH, ucp4_state.KEY_PATH)
    tag = re.sub(r"[^A-Za-z0-9_.-]", "_", str(payload.get("event") or "embed"))
    for i, im in enumerate(payload.get("images") or []):
        oid = im.get("objectId")
        if not on:
            failed.append({"objectId": oid, "reason": "no re-ID model"})
            continue
        vec = None
        req = im.get("reqUrl")
        path = os.path.join(ucp4_state.STATE_DIR, "clips", "embed", f"{tag}-{i}.jpg")
        if req and clip_fetch.fetch_image(handler_common._abs_url(console_host, req), hdr, cert, path):
            try:
                vec = reid_model.embed_raw(cv2.imread(path))
            except Exception as e:  # noqa: BLE001 -- one bad crop must not sink the task
                log.warning("generateEmbeddings: embed failed for %s: %r", oid, e)
        if vec:
            embeddings.append({"objectId": oid, "objectType": im.get("objectType") or "person",
                               "reidEmbed": vec, "model": reid_model.MODEL_NAME,
                               "dim": len(vec)})
        else:
            failed.append({"objectId": oid, "reason": "no crop" if not req else "embed failed"})
    body = {"camera": payload.get("camera"), "event": payload.get("event"),
            "embeddings": embeddings, "failed": failed}
    url = handler_common._abs_url(console_host, res_url)
    try:
        resp = requests.post(url, headers=hdr, json=body, cert=cert, verify=False, timeout=15)
        log.info("generateEmbeddings %s: %d embedded, %d failed: POST %s -> %s",
                 handler_common._result_ids(res_url, body["event"]), len(embeddings), len(failed), url,
                 resp.status_code)
    except requests.RequestException as e:
        log.warning("generateEmbeddings %s: POST %s failed: %r",
                    handler_common._result_ids(res_url, body["event"]), url, e)
