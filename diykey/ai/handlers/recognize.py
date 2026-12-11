# SPDX-License-Identifier: AGPL-3.0-or-later
"""recognizeKeyFrames: fetch the event's video or images, tag the objects, and post the result
with the metas, faces, plates and embeddings Protect stores."""
import concurrent.futures
import logging
import os
import threading
import time
from diykey.host import runtime_snapshot
from diykey.host import activity
from diykey.ai import clip_fetch
from diykey.ai import ram_tagger
from diykey.ai import face_recog
from diykey.ai import lpr
from diykey.ai import plate_frames
from diykey.ai import vlm_describe
from diykey.ai import scene_memory
from diykey.ai import package_detect
from diykey.ai import plate_memory
from diykey.protocol.ucp4.task_meta import _event_vehicles, _flatten_meta, _meta_start_ms, _meta_wall_ms, _roi_derived_metas

from diykey.ai.handlers import common as handler_common
from diykey.ai.handlers.recognize_post import _post_recognize_result
from diykey.protocol.ucp4 import flags as feature_flags
from diykey.protocol.ucp4 import state as ucp4_state
from diykey.ai.handlers import summary
from diykey.protocol.ucp4 import tasks as task_queue
from diykey.ai.handlers import warmup

log = logging.getLogger("diykey.ucp4")


# The last recognizeKeyFrames tasks' stage times, for the web UI.
_recognize_stages = runtime_snapshot.StageWindow("recognizeKeyFrames")


class _StageTimer:
    """Milliseconds per named stage of one task; mark(name) closes the stage just finished."""

    def __init__(self):
        self.start = self.last = time.monotonic()
        self.stages = {}
        self.frames = 0
        self.detail = ""  # inside the tags stage: ram_tagger.prof_format

    def mark(self, name):
        now = time.monotonic()
        self.stages[name] = self.stages.get(name, 0) + (now - self.last) * 1000
        self.last = now

    def total_ms(self):
        return (time.monotonic() - self.start) * 1000


def _handle_recognize(console_host, mac_nosep, body, fetch=None):
    """_recognize, then one "timing" line per event, even if it failed. Live 2026-11-09: events
    waited up to 842 s in the queue, and that could only be worked out from unrelated log
    lines. wait = queue, total = the work after it; a stage that did not run is left out.
    With a prefetch (fetch, a Future of _fetch_media), clip= and frames= are how long those
    took on the prefetch pool, outside total; fetchwait= is the part the worker still waited."""
    timer = _StageTimer()
    ok = True
    try:
        _recognize(console_host, mac_nosep, body, timer, fetch)
    except Exception:
        ok = False
        raise
    finally:
        _recognize_stages.add(timer.stages, getattr(task_queue._task_ctx, "wait_ms", 0), timer.total_ms())
        objects = sorted({str(t).lower() for key in ("roiMeta", "thumbnailMeta")
                          for t in (e["roi"].get("objectType") or
                                    (e["roi"].get("attributes") or {}).get("objectType")
                                    for e in _flatten_meta(body.get(key))) if t})
        metas = [k for k in ("personMeta", "vehicleMeta", "faceMeta") if body.get(k)]
        if ucp4_state.STATE_DIR:
            detail = ",".join(objects) or "-"
            if metas:
                detail += " · " + ",".join(metas)
            activity.record(ucp4_state.STATE_DIR, "recognizeKeyFrames", ok=ok,
                            wait_ms=getattr(task_queue._task_ctx, "wait_ms", 0),
                            total_ms=timer.total_ms(), camera=body.get("camera") or "",
                            detail=detail, stages=timer.stages)
        log.info("event %s: timing ms camera=%s ramType=%s objects=%s metas=%s frames=%d "
                 "wait=%d total=%d %s", body.get("event"), body.get("camera"),
                 body.get("ramType"), ",".join(objects) or "-", ",".join(metas) or "-",
                 timer.frames, getattr(task_queue._task_ctx, "wait_ms", 0), timer.total_ms(),
                 " ".join([f"{name}={ms:.0f}" for name, ms in timer.stages.items()]
                          + ([timer.detail] if timer.detail else [])))


def _frame_moments(body):
    """(ram_moments, metas, meta_start, face_meta, meta_moments) for a video task: the key
    moments/thumbnails RAM tags, and the extra face/plate grabs."""
    start = int(body["start"])
    ram_moments = set(body.get("keyMoments") or []) | set(body.get("thumbnailMs") or [])
    metas = _wanted_metas(body)
    meta_start = _meta_start_ms(metas, start)
    face_meta = _flatten_meta(body.get("faceMeta")) if "face" in metas else []
    meta_moments = {_meta_wall_ms(e["ts"], meta_start)
                    for entries in (*metas.values(), face_meta) for e in entries}
    return ram_moments, metas, meta_start, face_meta, meta_moments


def _fetch_media(console_host, mac_nosep, body):
    """Download the task's clip and grab its frames: the console and ffmpeg part of an event,
    no models. {clip, frames, clip_ms, frames_ms}."""
    t = time.monotonic()
    clips_dir = os.path.join(ucp4_state.STATE_DIR, "clips")
    url = clip_fetch.mp4_url(console_host, ucp4_state.CONSOLE_INTERNAL_API_PORT, body.get("reqUrl"))
    clip = clip_fetch.fetch_clip(url, handler_common._callback_headers(mac_nosep), (ucp4_state.CERT_PATH, ucp4_state.KEY_PATH),
                                 clips_dir, body.get("event"))
    clip_ms = (time.monotonic() - t) * 1000
    t = time.monotonic()
    frames, plates = {}, {}
    if clip and body.get("start") is not None:
        ram_moments, metas, meta_start, _, meta_moments = _frame_moments(body)
        # One ffmpeg pass list for both: the meta frames are extra grabs, not key moments.
        frames = clip_fetch.extract_frames(clip, int(body["start"]),
                                           sorted(ram_moments | meta_moments))
        plates = _plate_frames(clip, body, metas, meta_start, ram_moments | meta_moments)
    return {"clip": clip, "frames": frames, "plates": plates, "clip_ms": clip_ms,
            "frames_ms": (time.monotonic() - t) * 1000}


def _vehicle_points(body, vehicles, meta_start):
    """(wall ms, trackerId, box) of the event's vehicles: their vehicleMeta boxes, plus the
    thumbnailMeta and roiMeta boxes of the same trackers, which place them at more moments."""
    points, ids = [], set()
    for e in vehicles:
        tid = e["roi"].get("trackerId", e["roi"].get("trackerID"))
        points.append((_meta_wall_ms(e["ts"], meta_start), tid, e["roi"].get("coord")))
        ids.add(str(tid))
    for key in ("thumbnailMeta", "roiMeta"):
        for e in _flatten_meta(body.get(key)):
            tid = e["roi"].get("trackerId", e["roi"].get("trackerID"))
            if str(tid) in ids and e["roi"].get("coord"):
                points.append((e["ts"], tid, e["roi"]["coord"]))
    return points


def _plate_frames(clip, body, metas, meta_start, taken):
    """More frames of the event's vehicles for fused plate reads (plate_frames): {trackerId:
    crops}, or {} when fusion or LPR is off."""
    count = plate_frames.frame_count()
    if "lpr" not in metas or count <= 0 or not lpr.fusion_enabled():
        return {}
    try:
        paths = plate_frames.tracks(_vehicle_points(body, metas["lpr"], meta_start))
        planned = plate_frames.plan(paths, taken, count)
        if not planned:
            return {}
        out = plate_frames.collect(clip, int(body["start"]), planned, count)
    except Exception as e:  # noqa: BLE001 -- Protect's own frames are still read
        log.warning("event %s: extra plate frames failed: %r", body.get("event"), e)
        return {}
    for crops in out.values():  # lpr times a plate as Protect's vehicleMeta ts are given
        for c in crops:
            c["ms"] -= meta_start or 0
    log.info("event %s: %d extra plate frame(s) for %d vehicle(s) from %d candidates",
             body.get("event"), sum(len(c) for c in out.values()), len(out),
             sum(len(c) for c in planned.values()))
    return out


_prefetch_pool = None


class _Prefetch:
    """A prefetch future that only starts after the task queue admits the task."""

    def __init__(self):
        self.future = None
        self.cancelled = False
        self.ready = threading.Event()

    def start(self, future):
        if self.cancelled:
            if future is not None:
                future.cancel()
            return
        self.future = future
        self.ready.set()

    def result(self):
        self.ready.wait()
        return self.future.result() if self.future is not None else None

    def cancel(self):
        self.cancelled = True
        if self.future is not None:
            self.future.cancel()


def _start_prefetch(console_host, mac_nosep, body):
    """Start _fetch_media for a video task on the prefetch pool (DIYKEY_PREFETCH_WORKERS,
    default 2, 0 = off) and return its Future, or None. Downloads then overlap the one task
    worker's model work; the models stay one event at a time. Live 2026-11-10 08:40: an event
    waited 26.5 s on the single worker while the one ahead of it spent 39 s downloading."""
    global _prefetch_pool
    body = body or {}
    workers = task_queue._env_number("DIYKEY_PREFETCH_WORKERS", 2)
    if workers <= 0 or not body.get("reqUrl") or not ucp4_state.STATE_DIR \
            or body.get("ramType") in ("image", "multipleImages"):
        return None
    with task_queue._task_lock:
        if _prefetch_pool is None:
            _prefetch_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="diykey-prefetch")
        pool = _prefetch_pool
    return pool.submit(_fetch_media, console_host, mac_nosep, body)


def _recognize(console_host, mac_nosep, body, timer, fetch=None):
    """Fetch the task's clip (or take the prefetched one), tag its key-moment and thumbnail
    frames, add face/plate parts when asked, and POST the result; then, for postVLM, a second
    POST with the summary. Every step is best effort: on a failure that part is left out."""
    camera_id, event_id = body.get("camera"), body.get("event")
    result = None
    parts, images, frames = {}, {}, {}
    scene = None
    delivery = package_detect.Delivery()
    req_url = body.get("reqUrl")
    if body.get("ramType") in ("image", "multipleImages") and ucp4_state.STATE_DIR:
        # Retroactive processing (and image RAM): cropped JPEGs by imageId, no clip.
        ram_tagger.prof_reset()
        try:
            result = _recognize_images(console_host, mac_nosep, body)
        finally:
            timer.mark("tags")
            timer.detail = ram_tagger.prof_format(ram_tagger.prof_take())
    elif req_url and ucp4_state.STATE_DIR:
        t0 = time.monotonic()
        clips_dir = os.path.join(ucp4_state.STATE_DIR, "clips")
        media = None
        if fetch is not None:
            try:
                media = fetch.result()
            except Exception as e:  # noqa: BLE001 -- fetch again here instead
                log.warning("event %s: prefetch failed (%r); fetching now", event_id, e)
            timer.mark("fetchwait")
        if media is None:
            media = _fetch_media(console_host, mac_nosep, body)
            timer.mark("clip")  # the whole fetch; split below
            timer.stages["clip"] -= media["frames_ms"]
            timer.stages["frames"] = media["frames_ms"]
        else:
            # preProcessMs: the download and frame grabs happened before this worker started.
            t0 -= (media["clip_ms"] + media["frames_ms"]) / 1000
            timer.stages["clip"] = media["clip_ms"]
            timer.stages["frames"] = media["frames_ms"]
        clip = media["clip"]
        if clip and body.get("start") is not None:
            ram_moments, metas, meta_start, face_meta, meta_moments = _frame_moments(body)
            frames = media["frames"]
            timer.frames = len(frames)
            ram_frames = {ms: p for ms, p in frames.items() if ms in ram_moments}
            log.info("event %s: %d/%d frames (%d for face/lpr)", event_id, len(frames),
                     len(ram_moments | meta_moments), len(meta_moments - ram_moments))
            tagger = warmup._get_tagger()
            timer.mark("load")
            if tagger and ram_frames:
                scene = scene_memory.observe(ucp4_state.STATE_DIR, tagger, camera_id, event_id, ram_frames,
                                             summary._event_triggers(body))
                timer.mark("scene")
                ram_tagger.prof_reset()
                try:
                    delivery = package_detect.observe(ucp4_state.STATE_DIR, camera_id, event_id, ram_frames,
                                                      summary._package_blockers(body), tagger)
                    # Only Protect's key moments/thumbnails: a keyMomentsTags row per extra
                    # face/plate grab would be a key moment Protect never asked about.
                    result = ram_tagger.build_result(
                        tagger, camera_id, event_id, ram_frames,
                        pre_ms=(time.monotonic() - t0) * 1000,
                        objects=_video_objects(body, frames), roi_meta=body.get("roiMeta"),
                        packages=delivery.packages)
                    result = scene_memory.filter_result(result, scene)
                    log.info("event %s: %s", event_id, result["description"])
                    _merge_images(images, package_detect.images(delivery.packages), "package",
                                  event_id)
                except Exception as e:  # noqa: BLE001
                    log.warning("RAM tagging failed for event %s: %r", event_id, e)
                    delivery.release()
                    delivery = package_detect.Delivery()
                timer.mark("tags")
                timer.detail = ram_tagger.prof_format(ram_tagger.prof_take())
            if metas:
                _add_face_lpr(parts, images, metas, frames, meta_start, camera_id, event_id,
                              face_meta=face_meta, plates=media.get("plates"))
                timer.mark("face")
        clip_fetch.prune(clips_dir)
    accepted = _post_recognize_result(console_host, mac_nosep, body.get("resUrl"), camera_id,
                                      event_id, result, parts=parts or None,
                                      images=images or None)
    if accepted and result:
        delivery.commit()
    else:
        delivery.release()  # a package Protect never got is sent at a later event
    plate_memory.settle(ucp4_state.STATE_DIR, event_id, accepted and "lpr" in parts)
    timer.mark("post")
    if body.get("postVLM") and vlm_describe.enabled():
        if feature_flags._truthy(os.environ.get("DIYKEY_VLM_QUEUE", "1")):
            task_queue._submit_task("summary", summary._run_summary, (console_host, mac_nosep, body, frames, scene),
                         q=task_queue._summary_queue())
        else:
            summary._post_vlm_description(console_host, mac_nosep, body, frames, scene)
            timer.mark("summary")


# Epoch ms from Sep 2001 up; anything smaller is an offset into the clip. Protect's own ts
# fields (keyMeta, thumbnailMeta, personMeta: Protect M/346308:89-100) all share one
# z.number() with nothing saying which; keyMoments/thumbnailMs are epoch ms (they seek
# against body.start), so epoch is the expected case and the offset branch a guard.
def _wanted_metas(body):
    """{"face": personMeta, "lpr": vehicleMeta} for the features this task should run.

    Each is on by default, matching getInfo.featureFlags; its DIYKEY_* key is an explicit
    off switch. Protect's AI setting is the second gate: the firmware deletes personMeta
    unless enableFaceRecognize (or pose) is on and vehicleMeta unless enableLprRecognize is
    (aikey-fw 2.2.8 syswrapper.sh:2456-2482), and Protect only adds them for cameras with
    the feature enabled on this processor (M/851272:421-425). faceMeta (Protect's own face
    boxes) is passed separately as face_meta (see _handle_recognize)."""
    metas = {}
    derived = _roi_derived_metas(body)
    # Protect 7.3.74: with "Legacy Camera Enhancement" on, changeAiInferAgentSettings can
    # still send enableFaceRecognize False, but those cameras' tasks arrive with ramType
    # 'videoWithRecognition': Protect already chose them for recognition, so the
    # per-processor flags are not consulted there. Other ramTypes keep the 7.3.70 gates
    # (explicit metas + enable flags).
    legacy = body.get("ramType") == "videoWithRecognition"
    if feature_flags._enabled(os.environ, "DIYKEY_FACE") and (
            legacy or feature_flags.ai_setting_enabled("enableFaceRecognize")):
        person = _flatten_meta(body.get("personMeta"))
        if not person and "person" in derived:
            person = derived["person"]
        if person:
            metas["face"] = person
    if feature_flags._enabled(os.environ, "DIYKEY_LPR") and (
            legacy or feature_flags.ai_setting_enabled("enableLprRecognize")):
        vehicle = _flatten_meta(body.get("vehicleMeta"))
        if not vehicle and "vehicle" in derived:
            vehicle = derived["vehicle"]
        vehicle = _event_vehicles(body, vehicle)
        if vehicle:
            metas["lpr"] = vehicle
    return metas


def _add_face_lpr(parts, images, metas, frames, meta_start, camera_id, event_id,
                  face_meta=None, plates=None):
    """Run face_recog/lpr on the grabbed frames and add their parts and JPEGs. face_meta is
    Protect's own camera face boxes (body faceMeta, personMeta-shaped, roi flattened); plates
    the extra vehicle crops from _plate_frames."""
    import cv2
    bgr = {}  # ts as Protect sent it (both modules look frames up by that) -> BGR frame
    for entries in (*metas.values(), face_meta or []):
        for e in entries:
            if e["ts"] in bgr:
                continue
            path = frames.get(_meta_wall_ms(e["ts"], meta_start))
            img = cv2.imread(path) if path else None
            if img is not None:
                bgr[e["ts"]] = img
    for name, build in (("face", face_recog.build_face_result), ("lpr", lpr.build_lpr)):
        if name not in metas:
            continue
        try:
            if name == "face" and face_meta:
                try:
                    out = build(camera_id, event_id, bgr, metas[name], start_ms=meta_start,
                                face_meta=face_meta)
                except TypeError:  # face_recog without the face_meta keyword yet
                    out = build(camera_id, event_id, bgr, metas[name], start_ms=meta_start)
            elif name == "face":
                out = build(camera_id, event_id, bgr, metas[name], start_ms=meta_start)
            else:
                out = build(camera_id, event_id, bgr, metas[name], extra=plates or None,
                            state_dir=ucp4_state.STATE_DIR)
        except Exception as e:  # noqa: BLE001 -- the other parts still go
            log.warning("%s failed for event %s: %r", name, event_id, e)
            continue
        if not out:
            log.info("event %s: no %s result", event_id, name)
            continue
        part, jpegs = out
        parts[name] = part
        _merge_images(images, jpegs, name, event_id)


def _merge_images(images, new, source, event_id):
    """Add `new` JPEGs ({key: bytes}) to `images` without replacing one already there: the
    multipart field is the snapshot trackerID, and face (+100000), plate (+200000) and package
    (+300000) ids are offset to stay clear of RAM's tracker ids, so a collision means an id
    scheme broke."""
    for key, jpeg in (new or {}).items():
        key = str(key)
        if key in images:
            log.warning("event %s: %s image %s collides with an earlier part's; kept the first",
                        event_id, source, key)
            continue
        images[key] = jpeg


def _video_objects(body, frames):
    """Tracked objects of a video RAM task, cropped out of the frame at their thumbnail time."""
    import cv2
    objects = []
    for entry in _flatten_meta(body.get("thumbnailMeta")):
        ts = entry.get("ts")
        img = cv2.imread(frames[ts]) if ts in frames else None
        roi = entry["roi"]
        tracker = roi.get("trackerID", roi.get("trackerId"))
        if img is None or tracker is None or not roi.get("coord"):
            continue
        objects.append({"trackerID": tracker, "keyMomentMs": ts,
                        "img": ram_tagger.crop_box(img, roi["coord"]), "hint": roi})
    return objects


def _recognize_images(console_host, mac_nosep, body):
    """RAM result for an image task: ramType "image" (reqUrl + keyMoment) or "multipleImages"
    (images[] with their own reqUrl and timestamps). None when nothing could be tagged."""
    tagger = warmup._get_tagger()
    if not tagger:
        return None
    t0 = time.monotonic()
    event_id = body.get("event") or "event"
    if body.get("ramType") == "image":
        entries = [body]
    else:
        entries = list(body.get("images") or [])
    items = [(e.get("reqUrl"), e.get("keyMoment") or body.get("keyMoment") or body.get("start"),
              e.get("imageId"), e) for e in entries]
    clips_dir = os.path.join(ucp4_state.STATE_DIR, "clips")
    frames, hints, objects = {}, {}, []
    for n, (url, ms, image_id, entry) in enumerate(items):
        if not url or ms is None:
            continue
        url = url if url.startswith("http") else \
            f"https://{console_host}:{ucp4_state.CONSOLE_INTERNAL_API_PORT}{url}"
        path = os.path.join(clips_dir, f"{event_id}-images", f"{image_id or n}.jpg")
        if clip_fetch.fetch_image(url, handler_common._callback_headers(mac_nosep), (ucp4_state.CERT_PATH, ucp4_state.KEY_PATH), path):
            frames[int(ms)] = path
            if entry.get("objectType") or entry.get("attributes"):
                hints[int(ms)] = entry
            tracker = entry.get("trackerId", entry.get("trackerID"))
            if tracker is not None:
                import cv2
                objects.append({"trackerID": tracker, "keyMomentMs": int(ms),
                                "img": cv2.imread(path), "hint": entry})
    clip_fetch.prune(clips_dir)
    log.info("event %s: %d/%d images (%s)", event_id, len(frames), len(items), body.get("ramType"))
    if not frames:
        return None
    try:
        result = ram_tagger.build_result(tagger, body.get("camera"), body.get("event"), frames,
                                         pre_ms=(time.monotonic() - t0) * 1000, hints=hints,
                                         objects=objects)
    except Exception as e:  # noqa: BLE001
        log.warning("RAM image tagging failed for event %s: %r", event_id, e)
        return None
    log.info("event %s: %s", event_id, result["description"])
    return result
