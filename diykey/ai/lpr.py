# SPDX-License-Identifier: AGPL-3.0-or-later
"""Licence-plate reads for an AI Key LPR result (Protect's lprInferenceSchema).

Ported from pi-port/diy-port (same author, AGPL): diyport/enrich.py vehicle_attributes /
dominant_color (vehicle colour + type) and Enricher.plates (fast-alpr: YOLOv9 plate detector
+ CCT OCR, both MIT). Here the input is the event's vehicle track metadata, not a live
detection: per trackerId the best plate read over all of its frames is reported.

Shape (Protect M/315148:59-71 lprAttrs record, :106-115 lprInferenceSchema; M =
up/service-expanded/modules):
  {cameraId, eventId, eventTracks: [{timestamp, descriptors: [plate]}], lprAttrs: {<vehicle trackerId>: {matchedName,
   namesTopK, objectType, topKCandidate: [{name, confidence}], color?, vehicleType?}},
   lprSnapshots: [snapshotSchema], inferMs, preProcessMs, status, timeElapsedMs}
lprAttrs is keyed by the *vehicle* trackerId because Protect saves the plate onto the
smart-detect object whose attributes.trackerId matches. lprSnapshots is always []: Protect
saves each snapshot as its own licensePlate object, never linked to the plate's named group
(only vehicles are grouped), so it would show as an unnamed second card on the License
Plates page.
"""
import contextlib
import importlib.util
import logging
import os
import threading
import time

import numpy as np

from diykey.ai import plate_fusion
from diykey.ai import plate_memory

log = logging.getLogger("diykey.lpr")

COORD_END = 1000  # roi coords are normalised 0..1000 (M/346308:76-80)

# Plate descriptor trackerID in eventTracks = vehicle trackerId + this, so it can't be taken
# for the vehicle's own track. lprAttrs stays on the vehicle id.
PLATE_TRACKER_OFFSET = 200000

# enrich.py:73-79. Plate-detector score floor; plates narrower than PLATE_MIN_PX (crop pixels)
# aren't reported (pi-port live: every read under 75 px was wrong).
PLATE_SCORE_THRESH = float(os.environ.get("DIYKEY_LPR_THRESH", "0.5"))
PLATE_MIN_PX = int(os.environ.get("DIYKEY_LPR_MIN_PX") or 60)
# OCR floor: a plate whose least certain character scores under this is not reported. The
# detector finds plate *shapes* even when IR flare or blur leaves the characters unreadable,
# and the OCR always emits some text; one unreadable character makes the whole read wrong,
# so the weakest character decides.
PLATE_OCR_MIN = float(os.environ.get("DIYKEY_LPR_OCR_MIN") or 0.4)
# With fusion a small plate only counts for less (plate_fusion.weight), so it may still help.
FUSION_MIN_PX = int(os.environ.get("DIYKEY_LPR_FUSION_MIN_PX") or 24)
# enrich.py CROP_MARGIN 1.3 grows the box 15% each side (the frame can lag the box).
CROP_MARGIN = 0.15
TOP_K = 5
# fast-plate-ocr's default (cct-xs-v2) reads Q as O on real plates; cct-s-v2 doesn't, at about
# 1.6x the time per crop. The defaults must match deploy/docker/Dockerfile's LPR_* build args.
OCR_MODEL_DEFAULT = "cct-s-v2-global-model"
DETECTOR_MODEL_DEFAULT = "yolo-v9-t-384-license-plate-end2end"
OCR_MODEL = os.environ.get("DIYKEY_LPR_OCR_MODEL", "").strip() or OCR_MODEL_DEFAULT
DETECTOR_MODEL = os.environ.get("DIYKEY_LPR_DETECTOR_MODEL", "").strip() or DETECTOR_MODEL_DEFAULT


def ocr_model_kwargs(value=None):
    """ALPR keywords for DIYKEY_LPR_OCR_MODEL: a fast-plate-ocr model name, or a local model (a
    folder with one .onnx and one *config.yaml, or the .onnx with that .yaml beside it)."""
    value = os.path.expanduser(value or OCR_MODEL)
    if not (os.path.isdir(value) or value.lower().endswith(".onnx")):
        return {"ocr_model": value}
    folder = value if os.path.isdir(value) else os.path.dirname(value) or "."
    onnx = [value] if not os.path.isdir(value) else sorted(
        os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".onnx"))
    yaml = sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith("config.yaml"))
    if len(onnx) != 1 or len(yaml) != 1:
        raise ValueError(f"DIYKEY_LPR_OCR_MODEL={value}: needs one .onnx and one *config.yaml, "
                         f"found {len(onnx)} and {len(yaml)}")
    return {"ocr_model": None, "ocr_model_path": onnx[0], "ocr_config_path": yaml[0]}

# vehicleMeta says "vehicle"; legacy roiMeta names the body type (car/truck/...). Both are
# vehicles for plate reading; person/animal are not.
VEHICLE_OBJECT_TYPES = frozenset({
    "vehicle", "car", "truck", "bus", "motorcycle", "motorbike", "bicycle", "bike", "van",
    "suv", "pickup truck",
})

# --- vehicle type + colour (enrich.py:33-46, 123-192) ----------------------

# COCO label -> Protect vehicleType; Protect knows car/suv/truck/van/bus/motorcycle/bike.
VEHICLE_TYPES = {
    "car": "car", "truck": "truck", "bus": "bus", "motorbike": "motorcycle",
    "motorcycle": "motorcycle", "bicycle": "bike",
}
# Protect's colour vocabulary; the classifier's "silver" has no Protect value.
PROTECT_COLORS = {"red", "orange", "yellow", "green", "blue", "purple", "pink", "brown",
                  "black", "white", "gray"}
COLOR_ALIASES = {"silver": "gray"}


def _rgb_to_hsv(rgb):
    """uint8 Nx3 RGB -> float Nx3 HSV (h in degrees, s/v in 0-1)."""
    c = rgb.astype(np.float32) / 255.0
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    v = c.max(axis=1)
    mn = c.min(axis=1)
    d = v - mn
    s = np.where(v > 0, d / np.maximum(v, 1e-6), 0.0)
    h = np.zeros_like(v)
    nz = d > 1e-6
    rm = nz & (v == r)
    gm = nz & (v == g) & ~rm
    bm = nz & ~rm & ~gm
    h[rm] = (60 * ((g[rm] - b[rm]) / d[rm])) % 360
    h[gm] = 60 * ((b[gm] - r[gm]) / d[gm]) + 120
    h[bm] = 60 * ((r[bm] - g[bm]) / d[bm]) + 240
    return np.stack([h, s, v], axis=1)


def _pixel_colors(hsv):
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    names = np.full(len(h), "gray", dtype=object)
    chroma = s >= 0.25
    names[~chroma & (v >= 0.8)] = "white"
    names[~chroma & (v >= 0.55) & (v < 0.8)] = "silver"
    names[v < 0.2] = "black"
    hue = chroma & (v >= 0.2)
    bins = [(0, 15, "red"), (15, 40, "orange"), (40, 70, "yellow"), (70, 170, "green"),
            (170, 260, "blue"), (260, 330, "purple"), (330, 361, "red")]
    for lo, hi, name in bins:
        names[hue & (h >= lo) & (h < hi)] = name
    # dark, desaturated orange/red reads as brown
    names[hue & (h < 40) & (v < 0.45)] = "brown"
    return names


def dominant_color(frame_rgb, coord):
    """(color, confidence 0-100) for the central body of a box; None if the crop is empty."""
    fh, fw = frame_rgb.shape[:2]
    x, y, w, h = (float(v) for v in coord[:4])
    # Central region: skips road/background at the edges and glass at the top.
    x1 = int((x + 0.2 * w) * fw / COORD_END)
    x2 = int((x + 0.8 * w) * fw / COORD_END)
    y1 = int((y + 0.35 * h) * fh / COORD_END)
    y2 = int((y + 0.85 * h) * fh / COORD_END)
    crop = frame_rgb[max(0, y1):min(fh, y2), max(0, x1):min(fw, x2)]
    if crop.size == 0:
        return None
    names = _pixel_colors(_rgb_to_hsv(crop.reshape(-1, 3)))
    values, counts = np.unique(names, return_counts=True)
    i = int(np.argmax(counts))
    return str(values[i]), int(round(100 * counts[i] / counts.sum()))


# CLIP colour: pixel hue can't tell paint from reflections (a silver hood mirroring a blue sky
# reads blue). CLIP alone is brittle on small crops and its 224 px centre crop sees only the
# middle of a wide box, so it is averaged over the centre crop and the box padded square.
# choose_color takes the neutral answer (white/gray/black) when only one method gives one:
# coloured light and reflections push both toward vivid. Protect has no silver (folds into gray,
# like COLOR_ALIASES). IR/greyscale crops have no colour for CLIP, so the pixel heuristic stays.
CLIP_COLOR_LABELS = ("red", "orange", "yellow", "green", "blue", "purple", "pink", "brown",
                     "black", "white", "gray", "silver")
CLIP_COLOR_TEMPLATES = ("a photo of a {} car.", "a photo of a {} vehicle.")
NEUTRAL_COLORS = frozenset({"white", "gray", "black"})
GRAYSCALE_MAX_SAT = 0.08  # median HSV saturation of an IR night crop is ~0
# Protect's vehicle-meta rois carry no class, so the type comes from CLIP (prompt -> Protect
# vehicleType). Shape survives IR, so unlike colour it also runs on greyscale crops; a weak
# winner is left out rather than shown as a wrong type.
CLIP_TYPE_LABELS = {"car": "car", "SUV": "suv", "pickup truck": "truck", "truck": "truck",
                    "van": "van", "bus": "bus", "motorcycle": "motorcycle", "bicycle": "bike"}
CLIP_TYPE_TEMPLATES = ("a photo of a {}.", "a photo of a {} on the road.")
CLIP_TYPE_MIN = 0.5


def _box_crop(frame_rgb, coord):
    fh, fw = frame_rgb.shape[:2]
    x, y, w, h = (float(v) for v in coord[:4])
    x1, x2 = max(0, int(x * fw / COORD_END)), min(fw, int((x + w) * fw / COORD_END))
    y1, y2 = max(0, int(y * fh / COORD_END)), min(fh, int((y + h) * fh / COORD_END))
    return frame_rgb[y1:y2, x1:x2]


def _pad_square(img, value=128):
    h, w = img.shape[:2]
    side = max(h, w)
    out = np.full((side, side, 3), value, dtype=img.dtype)
    y, x = (side - h) // 2, (side - w) // 2
    out[y:y + h, x:x + w] = img
    return out


def _clip_box_vectors(frame_rgb, coord):
    """(clip_embed, [vectors of the centre crop and the box padded square]) for the vehicle
    box, or None when CLIP is off or unavailable or the crop is empty or tiny."""
    try:
        from diykey.ai import clip_embed
    except ImportError:
        return None
    if not clip_embed.enabled():
        return None
    crop = _box_crop(frame_rgb, coord)
    if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
        return None
    bgr = np.ascontiguousarray(crop[..., ::-1])  # image_embed wants BGR
    return clip_embed, [clip_embed.image_embed(view) for view in (bgr, _pad_square(bgr))]


def _mean_label_probs(clip, vectors, labels, templates, aliases):
    """{alias(label): probability averaged over the views}, or None if any view fails."""
    merged = {}
    for vec in vectors:
        probs = clip.label_probs(vec, list(labels), templates)
        if not probs:
            return None
        for name, p in probs.items():
            name = aliases.get(name, name)
            merged[name] = merged.get(name, 0.0) + p / len(vectors)
    return merged


def _is_greyscale(frame_rgb, coord):
    crop = _box_crop(frame_rgb, coord)
    if crop.size == 0:
        return True
    sample = crop[::4, ::4].reshape(-1, 3)
    return float(np.median(_rgb_to_hsv(sample)[:, 1])) < GRAYSCALE_MAX_SAT


def clip_color_probs(frame_rgb, coord, box=None):
    """{Protect colour: probability} from CLIP zero-shot over the vehicle box (mean of the centre
    crop and the box padded square), or None when CLIP is off or unavailable, the crop is empty,
    or the crop is greyscale (IR). box: _clip_box_vectors' result, to reuse its vectors."""
    if _is_greyscale(frame_rgb, coord):
        return None
    box = box or _clip_box_vectors(frame_rgb, coord)
    if not box:
        return None
    return _mean_label_probs(box[0], box[1], CLIP_COLOR_LABELS, CLIP_COLOR_TEMPLATES,
                             COLOR_ALIASES)


def clip_vehicle_type(box):
    """(Protect vehicleType, confidence 0-100) from CLIP over _clip_box_vectors' result, or None
    when CLIP is unavailable or no type reaches CLIP_TYPE_MIN."""
    if not box:
        return None
    probs = _mean_label_probs(box[0], box[1], CLIP_TYPE_LABELS, CLIP_TYPE_TEMPLATES,
                              CLIP_TYPE_LABELS)
    if not probs:
        return None
    name = max(probs, key=probs.get)
    return (name, int(round(100 * probs[name]))) if probs[name] >= CLIP_TYPE_MIN else None


def choose_color(clip_probs, pixel):
    """(color, confidence 0-100) from CLIP's probabilities and the pixel heuristic's
    (color, confidence); either may be None. CLIP wins, except that when exactly one of the two
    calls the car neutral (white/gray/black), the neutral answer wins."""
    if pixel:
        pixel = (COLOR_ALIASES.get(pixel[0], pixel[0]), pixel[1])
    if not clip_probs:
        return pixel
    name = max(clip_probs, key=clip_probs.get)
    clip = (name, int(round(100 * clip_probs[name])))
    if pixel and pixel[0] != name and pixel[0] in NEUTRAL_COLORS and name not in NEUTRAL_COLORS:
        return pixel
    return clip


def vehicle_attributes(label, frame_rgb, coord, roi_attrs=None):
    """{vehicleType?, color?} as {val, confidence}, or None. Confidence is 0-100 as in
    pi-port's descriptor attributes (scale there came from the Protect decompile). A camera
    vehicleType/color in the ROI wins over the detector label; otherwise the type comes from
    CLIP (clip_vehicle_type) and colour from choose_color (CLIP, with the pixel heuristic as
    fallback and neutral tiebreak). Both share one pair of CLIP box vectors."""
    roi_attrs = roi_attrs or {}
    attrs = {}
    vt = roi_attrs.get("vehicleType") or {}
    vtype = vt.get("val") or VEHICLE_TYPES.get((label or "").strip())
    color_attr = roi_attrs.get("color") or {}
    box = None
    if frame_rgb is not None and (not vtype or (not color_attr.get("val")
                                                and not _is_greyscale(frame_rgb, coord))):
        try:
            box = _clip_box_vectors(frame_rgb, coord)
        except Exception as e:  # noqa: BLE001 -- keep the rest of the LPR result without CLIP
            log.warning("CLIP vehicle embedding failed; continuing without it: %r", e)
    if vtype:
        attrs["vehicleType"] = {"val": str(vtype).lower(),
                                "confidence": vt.get("confidence", 70)}
    else:
        try:
            clip_type = clip_vehicle_type(box)
        except Exception as e:  # noqa: BLE001
            log.warning("CLIP vehicle type failed; continuing without it: %r", e)
            clip_type = None
        if clip_type:
            attrs["vehicleType"] = {"val": clip_type[0], "confidence": clip_type[1]}
    if color_attr.get("val"):
        name = COLOR_ALIASES.get(str(color_attr["val"]).lower(), str(color_attr["val"]).lower())
        if name in PROTECT_COLORS:
            attrs["color"] = {"val": name,
                              "confidence": color_attr.get("confidence", 70)}
    elif frame_rgb is not None:
        try:
            probs = clip_color_probs(frame_rgb, coord, box)
        except Exception as e:  # noqa: BLE001 -- keep the rest of the LPR result without colour
            log.warning("CLIP colour inference failed; continuing without it: %r", e)
            probs = None
        pixel = dominant_color(frame_rgb, coord)
        color = choose_color(probs, pixel)
        log.debug("vehicle colour %s (clip %s, pixel %s)", color,
                  None if probs is None else
                  {k: round(v, 2) for k, v in sorted(probs.items(), key=lambda kv: -kv[1])[:3]},
                  pixel)
        if color:
            name = COLOR_ALIASES.get(color[0], color[0])
            if name in PROTECT_COLORS:
                attrs["color"] = {"val": name, "confidence": color[1]}
    return attrs or None


# --- fast-alpr reader (enrich.py:241-299) ----------------------------------

_lock = threading.Lock()
_alpr = None
_unavailable_logged = False


def _have(mod):
    return importlib.util.find_spec(mod) is not None


def lpr_available():
    from diykey.ai import remote_infer
    return remote_infer.lpr_enabled() or (_have("fast_alpr") and _have("cv2"))


def _load_alpr():
    """fast-alpr, loaded once; call with _lock held."""
    global _alpr
    if _alpr is None:
        from fast_alpr import ALPR
        # Both on CPU: the CCT OCR graph and the YOLOv9 dynamic NMS output don't work
        # under Core ML (enrich.py:244-247).
        _alpr = ALPR(detector_model=DETECTOR_MODEL, **ocr_model_kwargs(),
                     detector_providers=["CPUExecutionProvider"],
                     ocr_providers=["CPUExecutionProvider"])
    return _alpr


def fusion_enabled():
    return os.environ.get("DIYKEY_LPR_FUSION", "0").strip().lower() in ("1", "true", "yes", "on")


def _fusion_reader(crop):
    """crop (BGR) -> [(detector confidence, (x1, y1, x2, y2) crop px, slot probabilities,
    region probabilities or None)]: fast-alpr's plate boxes, read by its OCR model directly so
    the per-slot probabilities survive (fast-alpr keeps only the top character of each)."""
    from fast_plate_ocr.inference.plate_recognizer import _load_image_from_source, preprocess_image
    out = []
    with _lock:
        alpr = _load_alpr()
        rec = alpr.ocr.ocr_model
        for det in alpr.detector.predict(crop):
            if det.confidence < PLATE_SCORE_THRESH:
                continue
            b = det.bounding_box
            x1, y1 = max(b.x1, 0), max(b.y1, 0)
            x2, y2 = min(b.x2, crop.shape[1]), min(b.y2, crop.shape[0])
            plate = crop[y1:y2, x1:x2]
            if plate.size == 0:
                continue
            if rec.config.image_color_mode == "rgb":
                plate = plate[..., ::-1]
            elif rec.config.image_color_mode == "grayscale":
                import cv2
                plate = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
            x = preprocess_image(_load_image_from_source(np.ascontiguousarray(plate), rec.config))
            fetch = rec._fetch_outputs if rec.has_region_head else [rec.plate_output_name]
            outs = dict(zip(fetch, rec.model.run(fetch, {"input": x})))
            probs = np.asarray(outs[rec.plate_output_name]).reshape(
                rec.config.max_plate_slots, rec.config.vocabulary_size)
            region = outs.get(rec.region_output_name) if rec.has_region_head else None
            out.append((float(det.confidence), (int(x1), int(y1), int(x2), int(y2)), probs,
                        None if region is None else np.asarray(region).reshape(-1)))
    return out


def ocr_meta():
    """(alphabet, pad character, region names) of the loaded OCR model."""
    with _lock:
        cfg = _load_alpr().ocr.ocr_model.config
    return cfg.alphabet, cfg.pad_char, list(cfg.plate_regions or [])


class _RemoteFusionReader:
    """Raw fusion reads from the shared daemon, with optional manual local fallback."""

    def __init__(self):
        self._meta = None
        self._remote = True

    @property
    def meta(self):
        if self._meta is None:
            from diykey.ai import remote_infer
            try:
                raw = remote_infer.fusion_meta()
                self._meta = (raw.get("alphabet") or [], raw.get("pad") or "",
                              raw.get("regions") or [])
            except Exception as e:  # noqa: BLE001
                if not remote_infer.lpr_fallback():
                    log.warning("shared LPR metadata unavailable; waiting for it: %s", e)
                    raise
                log.warning("shared LPR metadata unavailable; using local fusion: %s", e)
                self._remote = False
                self._meta = ocr_meta()
        return self._meta

    def __call__(self, crop):
        if self._remote:
            from diykey.ai import remote_infer
            try:
                out = []
                for plate in remote_infer.fusion(crop):
                    box = plate.get("box") or []
                    slots = plate.get("slots") or []
                    if len(box) != 4 or not slots:
                        continue
                    region = plate.get("region")
                    out.append((float(plate.get("detection_confidence") or 0.0),
                                (int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                                np.asarray(slots, dtype=np.float32),
                                None if region is None else np.asarray(region, dtype=np.float32)))
                return out
            except Exception as e:  # noqa: BLE001
                if not remote_infer.lpr_fallback():
                    log.warning("shared LPR fusion failed; waiting for it: %s", e)
                    return []
                log.warning("shared LPR fusion failed; using local fusion: %s", e)
                self._remote = False
        return _fusion_reader(crop)


def _alpr_reader(crop):
    """crop (BGR) -> [(text, confidence 0-1, (x1, y1, x2, y2) crop px)]. Lazy-loads fast-alpr
    once; the lock also serialises predict(), which isn't known to be thread-safe."""
    from diykey.ai import remote_infer
    if remote_infer.lpr_enabled():
        if remote_infer.lpr_healthy():
            out = []
            for plate in remote_infer.plates(crop):
                text = str(plate.get("text") or "").strip()
                detection = float(plate.get("detection_confidence")
                                  or plate.get("confidence") or 0)
                ocr = float(plate.get("ocr_confidence") or detection)
                box = plate.get("box") or []
                if (not text or detection < PLATE_SCORE_THRESH or ocr < PLATE_OCR_MIN
                        or len(box) != 4):
                    continue
                out.append((text, min(detection, ocr),
                            (int(box[0]), int(box[1]), int(box[2]), int(box[3]))))
            return out
        if not remote_infer.lpr_fallback():
            log.warning("LPR: shared inference unavailable; waiting for it")
            return []
        log.warning("LPR: shared inference unavailable; "
                    "DIYKEY_LPR_FALLBACK=local loads the local plate models")
    out = []
    with _lock:
        results = _load_alpr().predict(crop)
    for r in results:
        if r.detection.confidence < PLATE_SCORE_THRESH or not r.ocr or not r.ocr.text:
            continue
        conf = ocr_confidence(r.ocr.text, r.ocr.confidence)
        if conf is None:
            log.debug("plate %r dropped: OCR character confidence under %.2f (%s)",
                      r.ocr.text, PLATE_OCR_MIN, r.ocr.confidence)
            continue
        b = r.detection.bounding_box
        out.append((r.ocr.text, min(float(r.detection.confidence), conf),
                    (int(b.x1), int(b.y1), int(b.x2), int(b.y2))))
    return out


def ocr_confidence(text, probs, floor=None):
    """Mean OCR confidence over the plate's own characters, or None when any of them is
    under `floor` (default PLATE_OCR_MIN) or there are none.

    fast-plate-ocr returns one probability per model slot, trailing pad slots included, and
    strips the pad from the text; the pad slots are near-certain, so averaging them all lets
    an unreadable plate look confident. Only the first len(text) slots are the characters."""
    floor = PLATE_OCR_MIN if floor is None else floor
    if isinstance(probs, (list, tuple, np.ndarray)):
        chars = [float(p) for p in list(probs)[:len(text or "")]]
    else:
        chars = [float(probs)] if text else []
    if not chars or min(chars) < floor:
        return None
    return float(np.mean(chars))


def _crop(img, coord, margin):
    try:
        from diykey.ai.ram_tagger import crop_box
    except ImportError:
        crop_box = None
    if crop_box is not None:
        return crop_box(img, coord, margin=margin)
    h, w = img.shape[:2]
    x, y, bw, bh = (float(v) * s / COORD_END for v, s in zip(coord[:4], (w, h, w, h)))
    x0, y0 = max(0, int(x - bw * margin)), max(0, int(y - bh * margin))
    x1, y1 = min(w, int(x + bw * (1 + margin))), min(h, int(y + bh * (1 + margin)))
    return img[y0:y1, x0:x1] if x1 - x0 >= 8 and y1 - y0 >= 8 else None


def _crop_origin(img, coord, margin):
    """Top-left (x0, y0) frame pixel of _crop's fallback crop, to map the plate bbox (crop px)
    back into frame px for eventTracks. ram_tagger.crop_box is assumed to use the same
    margin-grown clamp; if it ever differs the track box is off by the margin only."""
    h, w = img.shape[:2]
    x, y, bw, bh = (float(v) * s / COORD_END for v, s in zip(coord[:4], (w, h, w, h)))
    return max(0, int(x - bw * margin)), max(0, int(y - bh * margin))


def _norm_box(x1, y1, x2, y2, fw, fh):
    """Frame-px box -> [x, y, w, h] in 0..1000 (the descriptor coord, M/116837:30-31,
    smartDetectTrackPayload.coord "normalized to 0-1000 of the frame")."""
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)
    return [round(x1 * COORD_END / fw, 1), round(y1 * COORD_END / fh, 1),
            round((x2 - x1) * COORD_END / fw, 1), round((y2 - y1) * COORD_END / fh, 1)]


def plate_descriptor(snap_id, text, conf, coord):
    """One lprInferenceSchema eventTracks descriptor (all fields required, M/315148:26-38;
    Protect's smartDetectObjectDescriptorAjvParse also wants coord = 4 finite numbers and
    zones/lines = number arrays, M/116837:33-49). objectType licensePlate with the plate
    text as name, as firmware lprSnapshots name the object; confidenceLevel 0-100.
    Protect's face linker (M/321055) matches eventTracks by timestamp to personMeta ts, so
    the track timestamp is the frame ts as given, not wall time."""
    return {"boxColor": "cyan", "confidenceLevel": int(round(100 * conf)), "coord": coord,
            "coord3d": [], "lines": [], "name": text, "objectType": "licensePlate",
            "stationary": False, "tag": "", "trackerID": snap_id, "zones": []}


def build_lpr(camera_id, event_id, frames, vehicle_meta, reader=None, fusion_reader=None,
              extra=None, state_dir=None, now_ms=None):
    """(lpr_json, jpegs) for an event's vehicle tracks, or None when no plate was read.

    frames: {ts: BGR ndarray}. vehicle_meta: [{ts, roi: {coord: [x, y, w, h] 0..1000,
    objectType, trackerId}}] (M/346308:76-80, 96: roi is a single object). reader: optional
    callable(crop) -> [(text, confidence, bbox)] replacing fast-alpr (tests). fusion_reader:
    optional callable like _fusion_reader with a `meta` attribute (alphabet, pad, regions);
    given, or with DIYKEY_LPR_FUSION on, each vehicle's frames are fused into one plate.
    With fusion only: extra, more frames of the vehicles (plate_frames.collect); state_dir, the
    instance folder for plate_memory (known plates, parked cars); now_ms, the time it records.
    jpegs: always {} (no plate snapshots are sent, see the module docstring).
    """
    global _unavailable_logged
    t0 = time.monotonic()
    fused = fusion_reader is not None or (reader is None and fusion_enabled())
    if (fused and fusion_reader is None) or (not fused and reader is None):
        if not lpr_available():
            if not _unavailable_logged:
                log.warning("fast-alpr/opencv not installed -- licence plates disabled")
                _unavailable_logged = True
            return None
        if fused:
            from diykey.ai import remote_infer
            fusion_reader = (_RemoteFusionReader()
                             if remote_infer.lpr_enabled() else _fusion_reader)
        else:
            reader = _alpr_reader
    if fused:
        return _build_lpr_fused(camera_id, event_id, frames, vehicle_meta, fusion_reader, t0,
                                extra, state_dir, now_ms)
    pre_s = infer_s = 0.0
    best = {}    # trackerId -> the read with the highest confidence
    cands = {}   # trackerId -> {text: best confidence}
    for m in vehicle_meta or ():
        roi = m.get("roi") or {}
        tid, coord, ts = roi.get("trackerId"), roi.get("coord"), m.get("ts")
        if tid is None or not coord or ts is None:
            continue
        if str(roi.get("objectType") or "vehicle").lower() not in VEHICLE_OBJECT_TYPES:
            continue
        frame = frames.get(ts)
        if frame is None:
            continue
        p0 = time.monotonic()
        crop = _crop(frame, coord, CROP_MARGIN)
        pre_s += time.monotonic() - p0
        if crop is None or crop.shape[0] < 16 or crop.shape[1] < 16:
            continue
        i0 = time.monotonic()
        try:
            reads = reader(crop) or []
        except Exception:
            log.exception("plate read failed on tracker %s", tid)
            reads = []
        infer_s += time.monotonic() - i0
        tid = int(tid)
        for text, conf, bbox in reads:
            text = (text or "").replace("_", "").strip().upper()
            if len(text) < 3:
                continue
            x1, y1, x2, y2 = (int(v) for v in bbox)
            if x2 - x1 < PLATE_MIN_PX:
                log.debug("plate %r skipped: %d px wide, under %d px", text, x2 - x1,
                          PLATE_MIN_PX)
                continue
            conf = float(conf)
            c = cands.setdefault(tid, {})
            c[text] = max(conf, c.get(text, 0.0))
            if tid not in best or conf > best[tid]["conf"]:
                ox, oy = _crop_origin(frame, coord, CROP_MARGIN)
                best[tid] = {"text": text, "conf": conf, "ts": ts, "coord": coord,
                             "frame": frame, "box_px": (ox + x1, oy + y1, ox + x2, oy + y2),
                             "label": roi.get("label") or m.get("label"),
                             "roi_conf": roi.get("confidence"),
                             "attrs": roi.get("attributes") or {}}
    return _lpr_result(camera_id, event_id, best, cands, pre_s, infer_s, t0)


def _lpr_result(camera_id, event_id, best, cands, pre_s, infer_s, t0):
    """(lpr_json, {}) from each vehicle's chosen read, or None when there is none."""
    if not best:
        return None

    attrs, snaps, jpegs, tracks = {}, [], {}, []
    for tid, b in best.items():
        top = sorted(cands[tid].items(), key=lambda kv: -kv[1])[:TOP_K]
        entry = {
            "matchedName": b["text"],
            "namesTopK": [t for t, _ in top],
            "objectType": "vehicle",
            # 0-100, same as color/vehicleType: every Protect attribute confidence is a
            # percentage (smartDetectTrackPayload.confidence "(0-100)" M/116837:126; sample
            # attributes color 95 / vehicleType 88 M/116837:157-158; descriptor
            # confidenceLevel is the same scale). topKCandidate sits in the same attribute
            # family (482984:31 {name, confidence}) and 785414 only copies it, so a 0..1
            # fast-alpr score would read as ~1% there. No Protect code compares it.
            "topKCandidate": [{"name": t, "confidence": round(100 * c, 1)} for t, c in top],
        }
        frame = b.get("frame")
        va = vehicle_attributes(b["label"], None if frame is None else frame[..., ::-1],
                                b["coord"], b["attrs"])
        if va:
            entry.update(va)
        plate_conf = int(round(100 * b["conf"]))
        # Protect replaces the vehicle object's attributes with lprAttrs[vehicle id], dropping
        # the camera's confidence, and its thumbnail card shows attributes.confidence: send the
        # camera's own (0-100, sent at roi level) when the roi carries one, else the plate read's.
        roi_conf = b.get("roi_conf")
        attrs[str(tid)] = {**entry, "confidence": roi_conf if isinstance(roi_conf, (int, float))
                           else plate_conf}
        # No plate snapshot (see the module docstring): the plate rides on the vehicle object.
        snap_id = tid + PLATE_TRACKER_OFFSET
        fh, fw = b.get("shape") or b["frame"].shape[:2]
        tracks.append({"timestamp": int(b["ts"]), "descriptors": [plate_descriptor(
            snap_id, b["text"], b["conf"], _norm_box(*b["box_px"], fw, fh))]})
    lpr_json = {
        "cameraId": camera_id,
        "eventId": event_id,
        "eventTracks": tracks,
        "lprAttrs": attrs,
        "lprSnapshots": snaps,
        "inferMs": int(round(infer_s * 1000)),
        "preProcessMs": int(round(pre_s * 1000)),
        "status": "success",
        "timeElapsedMs": int(round((time.monotonic() - t0) * 1000)),
    }
    return lpr_json, jpegs


def _read_top(reader, crop, tid, origin, base):
    """The frame's most trusted plate read, as a fusion entry ({w, probs, region, box_px} plus
    base), or None. origin: the crop's top-left in the frame."""
    try:
        reads = reader(crop) or []
    except Exception:
        log.exception("plate read failed on tracker %s", tid)
        return None
    top = None
    for det_conf, bbox, probs, region in reads:
        x1, y1, x2, y2 = (int(v) for v in bbox)
        if x2 - x1 < FUSION_MIN_PX:
            continue
        w = plate_fusion.weight(det_conf, x2 - x1)
        if top is None or w > top["w"]:
            ox, oy = origin
            top = {**base, "w": w, "probs": probs, "region": region,
                   "box_px": (ox + x1, oy + y1, ox + x2, oy + y2)}
    return top


def _build_lpr_fused(camera_id, event_id, frames, vehicle_meta, reader, t0, extra=None,
                     state_dir=None, now_ms=None):
    """build_lpr with each vehicle's frames fused into one plate (plate_fusion), checked
    against the plates the key has sent before (plate_memory)."""
    alphabet, pad, regions = getattr(reader, "meta", None) or ocr_meta()
    pre_s = infer_s = 0.0
    seen = {}     # trackerId -> [one entry per frame: the frame's most trusted plate]
    vehicles = {}  # trackerId -> its roi details, and its largest box with a frame
    for m in vehicle_meta or ():
        roi = m.get("roi") or {}
        tid, coord, ts = roi.get("trackerId"), roi.get("coord"), m.get("ts")
        if tid is None or not coord or ts is None:
            continue
        if str(roi.get("objectType") or "vehicle").lower() not in VEHICLE_OBJECT_TYPES:
            continue
        v = vehicles.setdefault(int(tid), {"label": roi.get("label") or m.get("label"),
                                           "roi_conf": roi.get("confidence"),
                                           "attrs": roi.get("attributes") or {},
                                           "frame": None, "coord": coord})
        frame = frames.get(ts)
        if frame is None:
            continue
        if v["frame"] is None or coord[2] * coord[3] > v["coord"][2] * v["coord"][3]:
            v["frame"], v["coord"] = frame, coord
        p0 = time.monotonic()
        crop = _crop(frame, coord, CROP_MARGIN)
        pre_s += time.monotonic() - p0
        if crop is None or crop.shape[0] < 16 or crop.shape[1] < 16:
            continue
        i0 = time.monotonic()
        top = _read_top(reader, crop, tid, _crop_origin(frame, coord, CROP_MARGIN),
                        {"ts": ts, "coord": coord, "frame": frame, "shape": frame.shape[:2]})
        infer_s += time.monotonic() - i0
        if top is not None:
            seen.setdefault(int(tid), []).append(top)
    for tid, crops in (extra or {}).items():
        if int(tid) not in vehicles:
            continue
        i0 = time.monotonic()
        for x in crops:
            top = _read_top(reader, x["crop"], tid, x["origin"],
                            {"ts": x["ms"], "coord": x["coord"], "frame": None,
                             "shape": tuple(x["shape"])})
            if top is not None:
                seen.setdefault(int(tid), []).append(top)
        infer_s += time.monotonic() - i0
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    use_known = plate_memory.known_enabled()
    cooldown = plate_memory.cooldown_ms()
    memory = (plate_memory.opened(state_dir, now_ms)
              if seen and state_dir and (use_known or cooldown) else contextlib.nullcontext())
    best, cands = {}, {}
    with memory as store:
        known = plate_memory.known(store) if store is not None and use_known else {}
        for tid, entries in seen.items():
            logp, region = plate_fusion.fuse([(e["probs"], e["region"], e["w"]) for e in entries])
            dec = plate_fusion.decode(logp, alphabet, pad, region, regions)
            read = dec["text"] if dec else ""
            alt = plate_memory.match(logp, alphabet, pad, dec, known) if known and dec else None
            if len(read) < 3 or (dec["min_conf"] < PLATE_OCR_MIN and not alt and read not in known):
                log.debug("tracker %s: no plate from %d frames (%s)", tid, len(entries), dec)
                continue
            if alt:
                log.info("tracker %s: read %s, reported as known plate %s", tid, read, alt["text"])
                dec = {**dec, **alt}
            anchor = max(entries, key=lambda e: e["w"])
            v = vehicles[tid]
            if anchor["frame"] is None:  # an extra frame: attributes from Protect's frames
                anchor = {**anchor, "frame": v["frame"], "coord": v["coord"]}
            if store is not None and cooldown and (
                    plate_memory.recent(store, dec["text"], camera_id, anchor["coord"], now_ms,
                                        cooldown)
                    or plate_memory.held(dec["text"], camera_id, anchor["coord"], now_ms)):
                log.info("tracker %s: plate %s already sent from this spot; skipped", tid,
                         dec["text"])
                continue
            best[tid] = {**anchor, "label": v["label"], "roi_conf": v["roi_conf"],
                         "attrs": v["attrs"], "text": dec["text"], "conf": dec["conf"]}
            if store is not None:
                plate_memory.hold(event_id, dec["text"], camera_id, anchor["coord"], now_ms)
            c = cands.setdefault(tid, {dec["text"]: dec["conf"]})
            if alt:  # the read itself as the runner-up; a tie keeps the known plate first
                c[read] = dec["conf"]
            for e in entries:  # each frame's own reading, as the runner-up names
                one = plate_fusion.decode(np.log(np.asarray(e["probs"]) + plate_fusion.EPS),
                                          alphabet, pad)
                if one and one["text"] != dec["text"]:
                    c[one["text"]] = max(c.get(one["text"], 0.0), min(one["conf"], dec["conf"]))
    log.debug("fused plates from %d vehicle(s), %d extra frame(s)", len(seen),
              sum(len(c) for c in (extra or {}).values()))
    return _lpr_result(camera_id, event_id, best, cands, pre_s, infer_s, t0)
