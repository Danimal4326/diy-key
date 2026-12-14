# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tag key-moment frames for a recognizeKeyFrames (RAM) result.

Protect stores RAM results by tag *name* from its fixed vocabulary
(app/fixtures/ram_tags.csv on the console, ~7.3k tags), keeps every
key-moment tag on the event and the description as ramDescription. Here the
tags come from a COCO object detector (an Ultralytics-style anchor-free ONNX
export, [1, 84, N] output, e.g. Frigate's yolov9-s-320.onnx), plus "night"
for IR (greyscale) frames. COCO names are already vocabulary tags except the
ones mapped or dropped below.

DIYKEY_RAM_PLUS_MODEL (path to an ONNX export of RAM++, Recognize Anything Plus, Apache-2.0)
adds the attributes COCO has no class for (gender, clothing, accessories, sedan/SUV...): see
RamPlus. COCO still supplies the boxes and its tags; RAM++ runs on the whole frame and on every
person/vehicle crop and its tags are merged in.
"""
import ast
import logging
import os
import threading
import time
from http.client import HTTPException

import cv2
import numpy as np

from diykey.ai import clip_embed
from diykey.ai import modeld
from diykey.ai import ov_session
from diykey.ai import reid_model
from diykey.ai import rknn_model

log = logging.getLogger("diykey.ram")

# Per-model time inside one task's tags stage, for its timing log line. Live 2026-11-09: tags was
# 24 s median of 36 s per event and swung 8.7-43 s on the same camera with the same 2 frames, but
# one timer could not say whether YOLO, RAM++, CLIP or the crop count was to blame. Thread-local:
# each task runs build_result on its own worker thread; nothing is counted until prof_reset().
_prof = threading.local()


def prof_reset():
    _prof.stats = {}


def prof_take():
    """{name: [ms, calls]} since prof_reset() on this thread; counting stops."""
    stats = getattr(_prof, "stats", None) or {}
    _prof.stats = None
    return stats


def _prof_add(name, t0, calls=1):
    stats = getattr(_prof, "stats", None)
    if stats is not None:
        s = stats.setdefault(name, [0.0, 0])
        s[0] += (time.monotonic() - t0) * 1000 if t0 is not None else 0
        s[1] += calls


_PROF_COUNTS = ("ramframes", "crops")  # counted, not timed


def prof_format(stats):
    """'ramframes=2 crops=2 yolo=310/4 ramplus=9120/4 ...': counts first, then ms/calls."""
    counts = [f"{k}={stats[k][1]}" for k in _PROF_COUNTS if k in stats]
    return " ".join(counts + [f"{k}={ms:.0f}/{n}" for k, (ms, n) in stats.items()
                              if k not in _PROF_COUNTS])

# COCO name -> Protect RAM tag; None = no supported tag for it.
COCO_TO_RAM = {
    "airplane": "plane", "suitcase": "luggage", "skis": "ski", "toilet": "toilet bowl",
    "tv": "television", "refrigerator": "fridge", "potted plant": "plant",
    "dining table": "table", "cell phone": "phone",
    "fire hydrant": None, "teddy bear": None, "sports ball": None, "hot dog": None,
    "scissors": None, "hair drier": None,
}
NIGHT_TAG = "night"
# Camera attribute values -> the fixture's name. Protect drops a thumbnail tag that is not an
# enabled ram_tags.csv row ("Some tags are not found in ramTagBidirectionalMap",
# M/12387_aiprocessors.js:181); the fixture has "gray" and "bicycle" but no "grey"/"bike"
# (lpr.py's vehicleType list includes "bike").
ATTR_TO_RAM = {"grey": "gray", "bike": "bicycle"}
# Protect object type -> the tag every one of its crops carries in thumbnailTags. Those tags are
# the object row's ramTagIds, and an alarm rule only matches a row sharing a tag id with it
# (M/718745_aiprocessors.js:23,33); nl_search.parse adds the same umbrella tag to queries naming
# an object of that type, so a "suv" or "deer" rule can still match a crop the detector called
# "car" or nothing at all.
UMBRELLA = {"person": "person", "vehicle": "vehicle", "animal": "animal"}
# ...but only when one of our own models backs the type up (claimed_type_supported): the
# detector calls static things such as a pavement crack "animal", which animal alarm rules and
# tag search would then match.
# Words that back each type when RAM++ finds them on the crop: the ones that are both RAM++ tags
# and enabled rows of Protect's ram_tags.csv (7.3.70; RamPlus.tags drops the rest).
KIND_WORDS = {
    "person": frozenset({"person", "man", "woman", "boy", "girl", "child", "pedestrian", "baby",
                         "toddler"}),
    "vehicle": frozenset({"car", "vehicle", "sedan", "suv", "truck", "van", "bus", "motorcycle",
                          "bicycle", "taxi", "police car", "ambulance", "fire truck", "school bus",
                          "tow truck", "jeep", "scooter"}),
    "animal": frozenset({"animal", "dog", "cat", "bird", "deer", "squirrel", "raccoon", "fox",
                         "rabbit", "horse", "cow", "sheep", "bear", "coyote", "goose", "duck", "pet",
                         "wildlife", "rat", "mouse", "crow", "pigeon", "turkey", "moose", "wolf",
                         "hen", "chicken", "owl", "eagle", "insect", "butterfly", "frog", "snake",
                         "turtle"}),
}


# Species on an animal crop, which plus_filter would drop (Protect's filter labels have no
# species). Kept only when the event's whole-frame tags name it too, as on tiny crops RAM++
# invents animals (a pavement crack as bird); without whole frames (image tasks) the crop's
# short side must reach DIYKEY_SPECIES_MIN_PX.
SPECIES = KIND_WORDS["animal"] - {"animal", "pet", "wildlife"}


# CLIP as a second opinion on a claimed animal: it tells a non-animal (a pavement crack) from an
# animal reliably but often names the wrong species, so it vetoes here and does not name species.
NOT_ANIMAL = ("crack in the pavement", "stain on the pavement", "empty yard", "empty driveway",
              "shadow", "pile of leaves", "tree stump", "garbage bin", "blanket", "person", "car",
              "bicycle")
ANIMAL_LABELS = tuple(sorted(SPECIES)) + ("animal",)


def clip_veto_threshold():
    """DIYKEY_CLIP_VETO: the CLIP probability of "not an animal" that removes a claimed animal's
    animal tags (default 0.9; 0 turns the check off)."""
    try:
        return float(os.environ.get("DIYKEY_CLIP_VETO") or 0.9)
    except ValueError:
        return 0.9


def not_animal_prob(image_vec):
    """CLIP's probability that a crop is one of NOT_ANIMAL rather than an animal; None without
    CLIP."""
    probs = clip_embed.label_probs(image_vec, ANIMAL_LABELS + NOT_ANIMAL)
    return None if probs is None else sum(probs[label] for label in NOT_ANIMAL)


def _species_min_px():
    try:
        return int(os.environ.get("DIYKEY_SPECIES_MIN_PX") or 160)
    except ValueError:
        return 160


def agreed_species(raw_plus, img_bgr, frame_tags):
    """{species: score} from a crop's RAM++ tags that may stand: named by the event's whole
    frames too, or (no frames, frame_tags None) from a crop big enough to trust on its own."""
    found = {t: s for t, s in (raw_plus or {}).items() if t in SPECIES}
    if frame_tags is not None:
        return {t: s for t, s in found.items() if t in frame_tags}
    return found if min(img_bgr.shape[:2]) >= _species_min_px() else {}


def _trust_claimed_type():
    """DIYKEY_TRUST_CLAIMED_TYPE=1: tag every crop with Protect's type, as before 2026-11-09."""
    return (os.environ.get("DIYKEY_TRUST_CLAIMED_TYPE") or "").strip().lower() in (
        "1", "true", "yes", "on")


# RAM++ tags only meaningful on one kind of object: dropped from crops of another kind (a "man"
# on a car crop is the driver behind the glass; Protect would file the car under gender:male).
PLUS_PERSON_ONLY = {"man", "woman", "boy", "girl"}
PLUS_VEHICLE_ONLY = {"sedan", "suv", "truck", "van", "bus", "motorcycle", "bicycle", "pickup truck",
                     "minivan", "taxi", "limo"}
# Also kept on a vehicle crop though Protect makes no filter label of them: RAM++ names these
# confidently only on a crop, not the whole frame, and not on ordinary vehicles.
PLUS_VEHICLE_KINDS = {"police car", "ambulance", "fire truck", "school bus", "tow truck"}
# Used when DIYKEY_RAM_TAGS is unset: the RAM++ tags Protect's convertRamTagsToLabels turns into a
# Find Anything filter (gender, clothing type, accessory, vehicle type), all enabled rows of
# ram_tags.csv on 7.3.70 (587258_convertRamTagsToLabels.js, 594367_*.js).
PLUS_FALLBACK_VOCAB = frozenset({
    "man", "woman", "boy", "girl", "shirt", "hoodie", "coat", "suit", "pant", "short", "skirt",
    "glasses", "hat", "backpack", "handbag", "helmet", "mask", "sedan", "suv", "truck", "van",
    "bus", "motorcycle", "bicycle", "person", "car", "dog", "cat", "bird", "night",
})


def _protect_vocab():
    """Enabled tag names of Protect's ram_tags.csv (DIYKEY_RAM_TAGS), or the fallback set."""
    path = os.path.expanduser(os.environ.get("DIYKEY_RAM_TAGS") or "")
    names = set()
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) >= 3 and parts[2].strip().lower() == "true":
                    names.add(parts[1].strip().lower())
    except OSError:
        pass
    return names or set(PLUS_FALLBACK_VOCAB)


class RamPlus:
    """RAM++ (swin-L, 384x384) image tagging from an ONNX export: image [1,3,384,384] (RGB,
    ImageNet-normalised) -> sigmoid probabilities [1, 4585], one per tag of ram_plus_tags.txt.
    Next to the model: ram_plus_tags.txt (RAM++'s ram_tag_list.txt) and ram_plus_thresholds.txt
    (its ram_tag_list_threshold.txt, one per-class threshold per line; a tag is output when its
    probability exceeds its own threshold, not a global one). Lazy: the session loads on first use
    (CoreML on Apple Silicon, OpenVINO with DIYKEY_ACCEL=openvino, else CPU), under one lock.
    Names are lowercased and only tags that are enabled rows of Protect's ram_tags.csv are kept."""
    SIZE = 384
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, model_path, vocab=None, max_tags=None):
        self.model_path = os.path.expanduser(model_path)
        self.vocab = vocab
        self.max_tags = int(max_tags if max_tags is not None
                            else os.environ.get("DIYKEY_RAM_PLUS_MAX") or 16)
        self._lock = threading.Lock()
        self._session = None
        self._failed = False
        self._failed_key = None

    def _load(self):
        import onnxruntime as ort
        d = os.path.dirname(self.model_path)
        with open(os.path.join(d, "ram_plus_tags.txt"), encoding="utf-8") as f:
            names = [ln.strip().lower() for ln in f.read().splitlines()]
        with open(os.path.join(d, "ram_plus_thresholds.txt"), encoding="utf-8") as f:
            thr = [float(ln) for ln in f.read().split()]
        if len(thr) != len(names):
            raise ValueError(f"{len(names)} RAM++ tags but {len(thr)} thresholds")
        vocab = self.vocab if self.vocab is not None else _protect_vocab()
        self.names, self.thresholds = names, np.array(thr, np.float32)
        self.keep = np.array([n in vocab for n in names])
        provs = ["CPUExecutionProvider"]
        if os.environ.get("DIYKEY_RAM_PLUS_PROVIDER", "coreml").lower() == "coreml" \
                and "CoreMLExecutionProvider" in ort.get_available_providers():
            provs.insert(0, ("CoreMLExecutionProvider", {
                "ModelFormat": "MLProgram", "MLComputeUnits": "ALL",
                "ModelCacheDirectory": os.path.join(d, ".coreml_cache")}))
        self._session = ov_session.session(self.model_path, provs)
        log.info("RAM++: %s (%s, %d of %d tags in Protect's vocabulary)", self.model_path,
                 self._session.get_providers()[0], int(self.keep.sum()), len(names))

    def _prep(self, img_bgr):
        h, w = img_bgr.shape[:2]
        interp = cv2.INTER_AREA if max(h, w) > self.SIZE else cv2.INTER_LINEAR
        x = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (self.SIZE, self.SIZE),
                       interpolation=interp).astype(np.float32) / 255
        return ((x - self.MEAN) / self.STD).transpose(2, 0, 1)[None]

    def tags(self, img_bgr):
        """{tag: probability} for one image: tags above their per-class threshold that Protect
        knows, best max_tags by probability. {} when the model cannot load."""
        t0 = time.monotonic()
        try:
            return self._tags(img_bgr)
        finally:
            _prof_add("ramplus", t0)  # includes waiting for the lock (warm-up, scene memory)

    def _key(self):
        try:
            return (self.model_path, os.path.getmtime(self.model_path))
        except OSError:
            return (self.model_path, None)

    def _probs(self, img_bgr):
        """The sigmoid output for one image, or None when the model cannot load."""
        with self._lock:
            if self._failed:
                if self._failed_key == self._key():
                    return None
                # The model appeared or was replaced since the failure: retry once.
                self._failed = False
                self._session = None
            try:
                if self._session is None:
                    self._load()
                return self._session.run(None, {self._session.get_inputs()[0].name:
                                                self._prep(img_bgr)})[0][0]
            except Exception as e:  # noqa: BLE001 -- RAM++ is an extra; COCO tags still go out
                log.warning("RAM++ failed (%r); disabled until the model changes", e)
                self._failed = True
                self._failed_key = self._key()
                return None

    def _tags(self, img_bgr):
        probs = self._probs(img_bgr)
        if probs is None:
            return {}
        hit = np.nonzero(self.keep & (probs > self.thresholds))[0]
        hit = hit[np.argsort(-probs[hit])][:self.max_tags]
        return {self.names[i]: float(probs[i]) for i in hit}

    def scores(self, img_bgr, names):
        """{name: (probability, RAM++'s own threshold)} for the named tags, whether or not Protect's
        vocabulary keeps them (package_detect checks a crop with words it sends itself); {} when
        the model cannot load."""
        t0 = time.monotonic()
        try:
            probs = self._probs(img_bgr)
        finally:
            _prof_add("ramplus", t0)
        if probs is None:
            return {}
        index = {n: i for i, n in enumerate(self.names)}
        return {n: (float(probs[index[n]]), float(self.thresholds[index[n]]))
                for n in names if n in index}


# Words Protect's convertRamTagsToLabels turns into a filter label (594367_*.js lists), optionally
# behind a colour: gender, clothing types, accessories, vehicle types.
_LABEL_NOUNS = {"man", "boy", "woman", "girl", "shirt", "hoodie", "coat", "suit", "skirt", "pant",
                "short", "glasses", "glass", "hat", "backpack", "handbag", "helmet", "mask",
                "bike", "motorcycle", "sedan", "suv", "truck", "van", "bus", "clothing"}
_LABEL_COLOURS = {"red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black",
                  "white", "gray", "grey"}


def label_tag(tag):
    """True when Protect maps this tag to a Find Anything label (or it is an umbrella tag)."""
    first, _, rest = tag.partition(" ")
    noun = rest if first in _LABEL_COLOURS else tag
    return noun in _LABEL_NOUNS or tag in UMBRELLA.values()


# Deep-mode describe labels. Protect's sanitizeSessionLabels (Protect 7.3.70) drops a label
# unless it is "key:value" with a key in LABEL_NAMESPACES, so these are the labels Protect's
# own convertRamTagsToLabels derives from thumbnail tags, plus animal `species`. Vehicle and
# species labels need a detector box of that family in the frame, as Protect only derives
# vehicleType/color for a vehicle object.
_UPPER = {"shirt", "hoodie", "coat", "suit"}
_LOWER = {"skirt", "pant", "short"}
_ACCESSORIES = {"glasses", "hat", "backpack", "handbag", "helmet", "mask"}
_VEHICLE_TYPES = {"bike": "bike", "bicycle": "bike", "motorcycle": "motorcycle", "sedan": "car",
                  "suv": "suv", "truck": "truck", "van": "van", "bus": "bus"}
# Protect's describe `carry` map has no "package", but a `carrying:` label passes the
# sanitizer unchanged, so a person frame with a parcel tag files under Find Anything's
# Carrying filter as `carrying:package`.
_PACKAGE_TAGS = {"package", "parcel", "box", "cardboard box", "cardboard", "carton"}
DESCRIBE_SPECIES = {"dog", "cat", "bird", "deer", "horse", "cow", "rabbit", "squirrel",
                    "raccoon", "fox", "skunk", "bear", "coyote", "rodent", "reptile"}


# Protect's sanitizeSessionLabels keeps color:<c> only for its LABEL_COLORS (gray, not grey) and
# folds these into them; the session search's colour filter looks labels up by that name.
_SESSION_COLOUR_ALIASES = {"grey": "gray", "silver": "gray", "beige": "brown", "gold": "yellow"}


def session_colour(name):
    """Protect's session-label colour for one of COLOURS, or None."""
    name = _SESSION_COLOUR_ALIASES.get(name, name)
    return name if name in _LABEL_COLOURS - {"grey"} else None


def describe_labels(tags, families=(), objects=None):
    """Protect key:value labels for a frame's tags. families: the Protect object families
    (person/vehicle/animal) the detector found in the frame.

    objects: thumbnailTags-shaped entries for the frame's objects (vehicle_crop_objects), or
    None. When given, the color: label comes from a vehicle's own crop (object_colour) and
    never from the frame's tags: RAM++ on a whole frame gives a parked car's colour to a
    passing one."""
    out = []
    for tag in tags:
        tag = str(tag).lower()
        first, _, rest = tag.partition(" ")
        colour, noun = (first, rest) if first in _LABEL_COLOURS and rest else (None, tag)
        colour = "gray" if colour == "grey" else colour
        found = []
        if colour and (noun in _UPPER or noun == "clothing"):
            found.append(f"upperClothingColor:{colour}")
        if colour and noun in _LOWER:
            found.append(f"lowerClothingColor:{colour}")
        acc = "glasses" if noun == "glass" else noun
        if acc in _ACCESSORIES:
            found.append(f"accessory:{acc}")
        if noun in _UPPER or noun in _LOWER:
            found.append(f"clothingType:{noun}")
        if noun in ("man", "boy"):
            found.append("gender:male")
        elif noun in ("woman", "girl"):
            found.append("gender:female")
        if "vehicle" in families and noun in _VEHICLE_TYPES:
            found.append(f"vehicleType:{_VEHICLE_TYPES[noun]}")
            if colour and objects is None:
                found.append(f"color:{colour}")
        if "person" in families and noun in _PACKAGE_TAGS:
            found.append("carrying:package")
        if "animal" in families and noun in DESCRIBE_SPECIES:
            found.append(f"species:{noun}")
        out.extend(x for x in found if x not in out)
    colour = session_colour(object_colour(objects)) if objects else None
    if colour and f"color:{colour}" not in out:
        out.append(f"color:{colour}")
    return out


# The object family each describe_labels namespace is about. Tags come from the whole frame,
# so a session keeps only its main object's family (a pickup session must not get gender:male).
DESCRIBE_LABEL_FAMILY = {
    "gender": "person", "upperClothingColor": "person", "lowerClothingColor": "person",
    "clothingType": "person", "accessory": "person", "carrying": "person",
    "vehicleType": "vehicle", "color": "vehicle",
    "species": "animal",
}


def main_family_labels(labels, main_object):
    """describe_labels output without other families' namespaces than main_object's (a face
    session is its person's); labels unchanged when main_object is None."""
    if not main_object:
        return list(labels)
    family = "person" if main_object == "face" else main_object
    return [x for x in labels
            if DESCRIBE_LABEL_FAMILY.get(x.partition(":")[0], family) == family]


# Protect names a class by family (personMeta/vehicleMeta) or by the concrete objectType of a
# legacy roiMeta entry (car/truck/dog); normalise before the family/umbrella/species lookups.
TYPE_ALIASES = {
    "car": "vehicle", "truck": "vehicle", "bus": "vehicle", "motorcycle": "vehicle",
    "motorbike": "vehicle", "bicycle": "vehicle", "bike": "vehicle", "van": "vehicle",
    "suv": "vehicle", "pickup truck": "vehicle",
    "dog": "animal", "cat": "animal", "bird": "animal",
}


def normalise_object_type(object_type):
    """The Protect family (person/vehicle/animal) for an objectType, or '' when absent."""
    otype = str(object_type or "").lower()
    return TYPE_ALIASES.get(otype, otype)


def plus_filter(plus_tags, object_type):
    """RAM++ tags that fit a crop of this Protect object type (see PLUS_PERSON_ONLY). On a
    person/vehicle/animal crop only label-producing tags survive: RAM++ puts words like
    oven/baker/tray on person crops, which would pollute Find Anything."""
    kinds = PLUS_VEHICLE_KINDS if object_type == "vehicle" else ()
    out = {t: v for t, v in plus_tags.items() if label_tag(t) or t in kinds} \
        if object_type else dict(plus_tags)
    special = sorted((t for t in out if t in kinds), key=out.get)
    for t in special[:-1]:  # one vehicle, one kind: the 12:56 police car also scored ambulance 0.66
        del out[t]
    if object_type and object_type != "person":
        for t in PLUS_PERSON_ONLY:
            out.pop(t, None)
    if object_type and object_type != "vehicle":
        for t in PLUS_VEHICLE_ONLY:
            out.pop(t, None)
    if object_type:
        # RAM++ says "person" on a car (or on the crack called "animal"); keeping another
        # family's umbrella would make that family's alarms match. Keep only the crop's own.
        own = UMBRELLA.get(object_type)
        for t in set(UMBRELLA.values()) - {own}:
            out.pop(t, None)
    return out


class _RknnYoloSession:
    """The part of an onnxruntime session RamTagger uses, on the Rockchip NPU.

    The converter writes the input size and COCO names beside the .rknn file as
    `<model>.rknn.json` (RKNN does not keep ONNX metadata). The int8 model takes NHWC uint8 and
    answers boxes and class scores as two tensors (see tools/model_export/rknn_convert.py).
    `<model>.rknn.check.npz` holds one image and what the ONNX model found in it; a model that
    does not find the same here is refused.
    """

    def __init__(self, path):
        import types
        self.path = path
        self.model = rknn_model.RknnModel(path)
        side = rknn_model.read_sidecar(path)
        self.size = int(side.get("input_size") or 0)
        self.names = side.get("names")
        if not self.size or not isinstance(self.names, dict):
            raise RuntimeError(f"RKNN detector {path} needs {rknn_model.sidecar(path)} "
                               "with input_size and names")
        self.input_name = "images"
        self._types = types
        self._check()

    def _check(self):
        try:
            with np.load(self.path + ".check.npz") as ref:
                image, expected = ref["image"], ref["expected"]
        except (OSError, KeyError, ValueError) as e:
            raise RuntimeError(f"no usable {os.path.basename(self.path)}.check.npz: {e}")
        x = image.transpose(2, 0, 1)[None].astype(np.float32) / 255
        rows = self.run(None, {self.input_name: x})[0][0].T
        for cls, *box in expected:
            hits = rows[rows[:, 4 + int(cls)] >= 0.35, :4]
            if not any(_iou(box, hit) >= 0.6 for hit in hits):
                raise RuntimeError(f"RKNN detector misses class {int(cls)} that the ONNX "
                                   "model found in the reference image")

    def get_inputs(self):
        return [self._types.SimpleNamespace(
            name=self.input_name, shape=[1, 3, self.size, self.size])]

    def get_outputs(self):
        return [self._types.SimpleNamespace(name="output", shape=[1, 84, None])]

    def get_modelmeta(self):
        return self._types.SimpleNamespace(
            custom_metadata_map={"names": repr(self.names)})

    def get_providers(self):
        return ["RKNN"]

    def run(self, names, feed):
        x = np.rint(feed[self.input_name] * 255).astype(np.uint8).transpose(0, 2, 3, 1)
        boxes, scores = self.model.infer([np.ascontiguousarray(x)])[:2]
        return [np.concatenate([boxes.reshape(1, 4, -1),
                                scores.reshape(1, len(self.names), -1)], axis=1)]


def _iou(a, b):
    """Overlap of two (centre x, centre y, width, height) boxes."""
    w = min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2)
    h = min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2)
    inter = max(w, 0) * max(h, 0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


# Seconds between looks for a daemon that is away or has not appeared yet.
DAEMON_RETRY_S = 30.0


class RamTagger:
    """With a daemon (`remote`, a ("url"|"socket", address) pair) detection runs there and the
    local model is not loaded. `find` returns such a pair or None; with it the tagger moves to a
    daemon that appears later, and back to the local model while the daemon is away."""

    def __init__(self, model_path, conf=0.35, iou=0.5, plus_path=None, remote=None, find=None,
                 fallback_local=False):
        self.conf, self.iou = conf, iou
        self.model_path = model_path
        self.remote, self.find = remote, find
        self.fallback_local = fallback_local
        self._next_look = time.monotonic() + DAEMON_RETRY_S
        self._load_lock = threading.Lock()
        self.session = None
        self.input_name = None
        self.size = 0
        self.labels = {}
        if plus_path is None:
            from diykey.core import config
            plus_path = config.model_path("DIYKEY_RAM_PLUS_MODEL", what="RAM++")
        self.plus = RamPlus(plus_path) if plus_path else None
        if remote:
            log.info("RAM tagger: detector at %s", remote[1])
        else:
            self._local_session()

    def _local_session(self):
        """The local model's session, loaded at first use."""
        with self._load_lock:
            if self.session is None:
                self._load(self.model_path)
            # Read under the lock: another thread may drop it once the daemon answers.
            return self.session

    def _load(self, model_path):
        device = os.environ.get("DIYKEY_RAM_DEVICE", "").strip().lower()
        rknn_path = (rknn_model.model_for(model_path)
                     if device in ("npu", "rknn", "rockchip") or
                     model_path.lower().endswith(".rknn") else None)
        session = None
        if rknn_path and os.path.exists(rknn_path) and rknn_model.available():
            try:
                session = _RknnYoloSession(rknn_path)
            except Exception as e:  # noqa: BLE001 - fall back to the ONNX model
                log.warning("RAM tagger: RKNN model %s not usable (%r); using the CPU",
                            rknn_path, e)
        if session is None:
            if model_path.lower().endswith(".rknn"):
                raise RuntimeError(f"RKNN detector {model_path} is not usable")
            if rknn_path and not (os.path.exists(rknn_path) and rknn_model.available()):
                log.warning("RAM tagger: %s is missing or rknnlite is not installed; using "
                            "the CPU", rknn_path)
            session = ov_session.session(model_path, ["CPUExecutionProvider"])
        inp = session.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2])
        raw_names = session.get_modelmeta().custom_metadata_map.get("names")
        try:
            labels = ast.literal_eval(raw_names) if isinstance(raw_names, str) else raw_names
        except (ValueError, SyntaxError):
            labels = {}
        self.labels = {}
        if isinstance(labels, dict):
            for key, value in labels.items():
                try:
                    self.labels[int(key)] = value
                except (TypeError, ValueError):
                    pass
        used = session.path + " on Rockchip NPU" \
            if isinstance(session, _RknnYoloSession) else model_path
        log.info("RAM tagger: %s (%dpx, %d classes)", used, self.size, len(self.labels))
        self.session = session

    def _daemon(self):
        """The daemon to use for this frame, looking again when the last look is old."""
        if self.remote or not self.find or time.monotonic() < self._next_look:
            return self.remote
        self._next_look = time.monotonic() + DAEMON_RETRY_S
        found = self.find()
        if found:
            log.info("RAM tagger: detector now at %s", found[1])
            self.remote = found
        return found

    def _detect_remote(self, remote, img_bgr):
        kind, address = remote
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        send = modeld.http_request if kind == "url" else modeld.request
        out = []
        for item in send(address, rgb):
            score = float(item.get("score") or 0.0)
            if score < self.conf:
                continue
            x1, y1, x2, y2 = (float(v) for v in (item.get("box") or [0, 0, 0, 0]))
            out.append((str(item.get("label") or ""), score, (x1, y1, x2 - x1, y2 - y1)))
        return out

    def _letterbox(self, img):
        h, w = img.shape[:2]
        scale = self.size / max(h, w)
        nh, nw = round(h * scale), round(w * scale)
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
        return canvas, scale, left, top

    def detect(self, img_bgr):
        """[(label, score, (x, y, w, h) in image pixels)], after NMS."""
        t0 = time.monotonic()
        remote = self._daemon()
        if remote:
            try:
                out = self._detect_remote(remote, img_bgr)
                if self.session is not None:
                    # Only now that it has answered a frame: a healthy daemon can still refuse
                    # them (wrong token), and reloading ours every retry would cost seconds.
                    with self._load_lock:
                        self.session = None
                _prof_add("yolo", t0)
                return out
            except (OSError, ValueError, HTTPException) as e:
                if not self.find:
                    raise
                if not self.fallback_local:
                    log.warning("RAM tagger: detector at %s failed (%s); "
                                "waiting for the shared detector", remote[1], e)
                    self._next_look = time.monotonic() + DAEMON_RETRY_S
                    return []
                log.warning("RAM tagger: detector at %s failed (%s); using the local model",
                            remote[1], e)
                self.remote = None
                self._next_look = time.monotonic() + DAEMON_RETRY_S
        session = self._local_session()
        canvas, scale, left, top = self._letterbox(img_bgr)
        x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255
        out = session.run(None, {self.input_name: x})[0][0].T  # [N, 4 + classes]
        _prof_add("yolo", t0)
        scores = out[:, 4:]
        cls = scores.argmax(1)
        best = scores[np.arange(len(cls)), cls]
        keep = best >= self.conf
        boxes, best, cls = out[keep, :4], best[keep], cls[keep]
        rects = [[float((cx - bw / 2 - left) / scale), float((cy - bh / 2 - top) / scale),
                  float(bw / scale), float(bh / scale)] for cx, cy, bw, bh in boxes]
        idx = cv2.dnn.NMSBoxes(rects, best.tolist(), self.conf, self.iou) if rects else []
        return [(self.labels.get(int(cls[i]), str(int(cls[i]))), float(best[i]), tuple(rects[i]))
                for i in np.array(idx).flatten()]

    def tag_frame(self, img_bgr, plus=True):
        """[{tag, confScore}] for one frame, best score per tag. plus=False leaves RAM++ out
        (tag_crop runs it itself, after the family filter)."""
        found = {}
        for label, score, _ in self.detect(img_bgr):
            tag = COCO_TO_RAM.get(label, label)
            if tag and score > found.get(tag, 0):
                found[tag] = score
        if self.plus and plus:
            for tag, score in self.plus.tags(img_bgr).items():
                found[tag] = max(found.get(tag, 0), score)
        if is_greyscale(img_bgr):
            found[NIGHT_TAG] = 0.9
        return [{"tag": t, "confScore": round(s, 3)}
                for t, s in sorted(found.items(), key=lambda kv: -kv[1])]


# Detector labels that are consistent with each Protect object type (crops are of one object).
FAMILY = {
    "person": {"person"},
    "vehicle": {"car", "truck", "bus", "motorcycle", "bicycle", "train", "boat", "airplane"},
    "animal": {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
               "giraffe"},
}


def claimed_type_supported(object_type, coco_tags, plus_tags, plus_ran, camera_typed=False):
    """Whether a crop may carry Protect's claimed type as a tag (tag_crop's object_type and
    thumbnail_tags' umbrella). Yes when COCO found a label of that family on the crop, RAM++ found
    one of KIND_WORDS, or the camera classified the vehicle itself; also whenever RAM++ did not
    run (no second opinion), for types without a word list, and with DIYKEY_TRUST_CLAIMED_TYPE=1.
    No only when RAM++ looked at the crop and saw nothing of that kind (see KIND_WORDS)."""
    words = KIND_WORDS.get(object_type)
    if words is None or not plus_ran or camera_typed or _trust_claimed_type():
        return True
    family_tags = {COCO_TO_RAM.get(lbl, lbl) for lbl in FAMILY.get(object_type, ())}
    return any(t in family_tags for t in coco_tags) or any(t in words for t in plus_tags or ())


def tag_crop(tagger, img_bgr, hint, frame_tags=None):
    """Tags for a crop of one tracked object. hint is the task's image entry: objectType plus the
    camera's attributes (vehicleType, color). Detector labels outside the object's family are
    dropped (car crops read as boat/train), and the camera's own attributes are added.
    frame_tags: tag names from the event's whole frames, or None (see agreed_species)."""
    return crop_tags(tagger, img_bgr, hint, frame_tags)[0]


def crop_tags(tagger, img_bgr, hint, frame_tags=None):
    """(tag_crop's tags, claimed_type_supported for this crop)."""
    attrs = hint.get("attributes") or {}
    object_type = normalise_object_type(hint.get("objectType") or attrs.get("objectType"))
    if not object_type and (attrs.get("vehicleType") or {}).get("val"):
        object_type = "vehicle"  # the camera named the body type; the class is implicit
    family = FAMILY.get(object_type)
    family_tags = {COCO_TO_RAM.get(lbl, lbl) for lbl in family or ()}
    found = {}
    plus = getattr(tagger, "plus", None)
    coco = tagger.tag_frame(img_bgr, plus=False) if plus else tagger.tag_frame(img_bgr)
    for t in coco:
        if t["tag"] == NIGHT_TAG or family is None:
            found[t["tag"]] = t["confScore"]
        elif t["tag"] in family_tags and not (attrs.get("vehicleType") or {}).get("val") \
                and not any(k in family_tags for k in found):
            found[t["tag"]] = t["confScore"]  # one object: only the best label of its family
    raw_plus = {}
    if plus:
        # RAM++ on the crop: gender, clothing, accessories, vehicle body type. Added after the
        # family filter above (which exists to stop COCO's wrong-class guesses on crops).
        raw_plus = plus.tags(img_bgr)
        extra = plus_filter(raw_plus, object_type)
        if (attrs.get("vehicleType") or {}).get("val"):  # the camera already named the body type
            extra = {t: v for t, v in extra.items() if t not in PLUS_VEHICLE_ONLY}
        for tag, score in extra.items():
            found[tag] = max(found.get(tag, 0), round(score, 3))
    species = agreed_species(raw_plus, img_bgr, frame_tags) if object_type == "animal" else {}
    if species:
        # One animal, one species: RAM++'s agreed word replaces COCO's family guess (bear on a cat).
        best = max(species, key=species.get)
        for t in family_tags:
            found.pop(t, None)
        found[best] = round(species[best], 3)
    elif object_type == "animal":
        # COCO's family label needs the same backing: it knows 10 animals, so any other gets
        # the nearest (a squirrel as bear). A real bear is still named by RAM++ on the crop or
        # the whole frame.
        for t in [t for t in family_tags if t in found]:
            if t in raw_plus:
                continue
            backed = t in frame_tags if frame_tags is not None \
                else min(img_bgr.shape[:2]) >= _species_min_px()
            if not backed:
                del found[t]
    # Colour only on a vehicle: Protect's label port emits color: for vehicles alone
    # (protect_labels.py:35-38), and a lone red/white on a person matched colour rules.
    for key in (("vehicleType", "color") if object_type == "vehicle" else ()):
        val = (attrs.get(key) or {}).get("val")
        if val:
            conf = round(min(1.0, (attrs[key].get("confidence") or 0) / 100), 3)
            tag = ATTR_TO_RAM.get(str(val).lower(), str(val).lower())
            found[tag] = max(found.get(tag, 0), conf)
    # RAM++ species words back "animal" only under the same agreement rule.
    evidence = {t: s for t, s in raw_plus.items() if t not in SPECIES or t in species} \
        if object_type == "animal" else raw_plus
    supported = claimed_type_supported(
        object_type, [t["tag"] for t in coco], evidence,
        plus_ran=bool(plus) and not getattr(plus, "_failed", False),
        camera_typed=object_type == "vehicle" and bool((attrs.get("vehicleType") or {}).get("val")))
    if supported and object_type and object_type not in ("vehicle",) and object_type not in found:
        found[object_type] = round((hint.get("confidence") or 0) / 100, 3)
    tags = [{"tag": t, "confScore": c} for t, c in sorted(found.items(), key=lambda kv: -kv[1])]
    return tags, supported


def is_greyscale(img_bgr, tol=3.0):
    """IR night frames come through with (nearly) equal channels."""
    small = cv2.resize(img_bgr, (64, 36)).astype(np.int16)
    b, g, r = small[..., 0], small[..., 1], small[..., 2]
    return float(np.mean(np.abs(b - g)) + np.mean(np.abs(g - r))) / 2 < tol


COLOURS = {"white", "black", "grey", "gray", "silver", "red", "blue", "green", "yellow",
           "orange", "brown", "purple", "pink", "beige", "gold"}


# What a lone colour tag can describe. It is the vehicle's (camera attribute or RAM++ on the frame);
# clothing colours come as one tag ("black jacket"), so a lone colour never goes on a road or person.
_COLOURABLE = {"car", "vehicle"} | PLUS_VEHICLE_ONLY | PLUS_VEHICLE_KINDS


# A package object carries all three tags; the sentence names it once.
_PACKAGE_WORDS = {"cardboard box", "box"}


def object_colour(objects):
    """The colour of the first tracked vehicle in thumbnailTags entries, from its own crop (the
    camera's color attribute, or a RAM++ "white van" style tag), or None when it has none."""
    for o in objects or ():
        tags = sorted(o.get("tags") or (), key=lambda t: -t.get("confScore", 0))
        if all(t["tag"] != UMBRELLA["vehicle"] for t in tags):
            continue
        for t in tags:
            first, _, rest = t["tag"].partition(" ")
            if t["tag"] in COLOURS or (first in COLOURS and rest in _COLOURABLE):
                return first
        return None
    return None


def _has_vehicle(objects):
    return any(t["tag"] == UMBRELLA["vehicle"] for o in objects or () for t in o.get("tags") or ())


# Below this, lpr skips CLIP and only the pixel heuristic would name the colour.
_COLOUR_MIN_PX = 16


def vehicle_crop_objects(tagger, img_bgr, box=None):
    """thumbnailTags-shaped entries for a still with no tracked objects (a describe frame): one
    vehicle, tagged with the colour of its own crop as the plate card gets it (lpr: CLIP, pixel
    heuristic as fallback), or [] when there is no vehicle.

    box: the vehicle's pixel box (x, y, w, h) when the request gives one; else the largest
    vehicle box the detector finds."""
    from diykey.ai import lpr  # only the describe path needs lpr's colour helpers

    h, w = img_bgr.shape[:2]
    if box is not None:
        score, label, (x, y, bw, bh) = 1.0, None, box
    else:
        boxes = [(bw * bh, score, label, (x, y, bw, bh))
                 for label, score, (x, y, bw, bh) in tagger.detect(img_bgr)
                 if label in lpr.VEHICLE_TYPES]
        if not boxes:
            return []
        _area, score, label, (x, y, bw, bh) = max(boxes)
    tags = [{"tag": UMBRELLA["vehicle"], "confScore": round(score, 3)}]
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(w, int(x + bw)), min(h, int(y + bh))
    crop = img_bgr[y0:y1, x0:x1]
    # An IR frame has no paint colour; the pixel heuristic would call every car gray or white.
    # Checked on the frame, as a white or gray car's own crop is nearly greyscale by day.
    if min(crop.shape[:2]) >= _COLOUR_MIN_PX and not is_greyscale(img_bgr):
        coord = [x0 * lpr.COORD_END / w, y0 * lpr.COORD_END / h,
                 (x1 - x0) * lpr.COORD_END / w, (y1 - y0) * lpr.COORD_END / h]
        attrs = lpr.vehicle_attributes(label, img_bgr[..., ::-1], coord) or {}
        colour = attrs.get("color")
        if colour:
            tags.insert(0, {"tag": colour["val"],
                            "confScore": round(colour["confidence"] / 100, 3)})
    return [{"tags": tags}]


def describe(tags, objects=None):
    """One sentence from the tags, e.g. "Person and car detected at night." or "Person and
    white car detected." (a colour tag goes in front of the first vehicle; with none it is left
    out).

    objects: the event's thumbnailTags. When one is a vehicle, the colour comes from its crop
    only: RAM++ colours the whole frame, so a parked car's colour would go to a passing one."""
    names = [t["tag"] for t in tags if t["tag"] != NIGHT_TAG]
    if "package" in names:
        names = [n for n in names if n not in _PACKAGE_WORDS]
    colours = [n for n in names if n in COLOURS]
    if _has_vehicle(objects):
        colour = object_colour(objects)
        colours = [colour] if colour else []
    things = [n for n in names if n not in COLOURS]
    target = next((i for i, n in enumerate(things) if n in _COLOURABLE), None)
    if colours and target is not None:
        things[target] = f"{colours[0]} {things[target]}"
    when = " at night" if any(t["tag"] == NIGHT_TAG for t in tags) else ""
    if not things:
        return f"Motion detected{when}."
    listed = things[0] if len(things) == 1 else ", ".join(things[:-1]) + " and " + things[-1]
    return f"{listed[0].upper()}{listed[1:]} detected{when}."


def crop_box(img, coord, margin=0.1):
    """The box [x, y, w, h] (0..1000 of the frame, top-left) cut out of img, or None."""
    h, w = img.shape[:2]
    x, y, bw, bh = (float(v) for v in coord[:4])
    x, y, bw, bh = x * w / 1000, y * h / 1000, bw * w / 1000, bh * h / 1000
    x0, y0 = max(0, int(x - bw * margin)), max(0, int(y - bh * margin))
    x1, y1 = min(w, int(x + bw * (1 + margin))), min(h, int(y + bh * (1 + margin)))
    return img[y0:y1, x0:x1] if x1 - x0 >= 8 and y1 - y0 >= 8 else None


def thumbnail_tags(tagger, objects, frame_tags=None):
    """thumbnailTags for tracked objects: [{trackerID, keyMomentMs, img, hint}] ->
    [{trackerID, keyMomentMs, tags, imgEmbed?, reidEmbed?}]. Protect stores an object's row in
    the AI Key's ramDetections (what search queries) only when it carries imgEmbed, matched to
    the smart-detect object by trackerId and keyMomentMs == detectedAt. reidEmbed is what
    tap-to-find searches (ramDetections.reidEmbedding, M/499374:40); the firmware fills it for
    one object class only (FUN_0030d234 `*param_4 == 1`, infer agent 0.0.24.4) and its segmenter
    is person-only (trt_engine.py class_pred), so people only here too."""
    out = []
    for o in objects:
        if o.get("img") is None:
            continue
        _prof_add("crops", None)
        hint = o.get("hint") or {}
        attrs = hint.get("attributes") or {}
        tags, supported = crop_tags(tagger, o["img"], hint, frame_tags)
        entry = {"trackerID": int(o["trackerID"]), "keyMomentMs": int(o["keyMomentMs"]),
                 "tags": tags}
        obj_type = normalise_object_type(hint.get("objectType") or attrs.get("objectType"))
        if not obj_type and (attrs.get("vehicleType") or {}).get("val"):
            obj_type = "vehicle"
        raw = emb = None
        try:
            t0 = time.monotonic()
            raw = clip_embed.image_embed(o["img"])
            _prof_add("clipemb", t0)
            veto = clip_veto_threshold()
            if obj_type == "animal" and raw and veto > 0:
                t0 = time.monotonic()
                p = not_animal_prob(raw)
                _prof_add("veto", t0)
                if p is not None and p >= veto:
                    animal_words = (SPECIES
                                    | {COCO_TO_RAM.get(lbl, lbl) for lbl in FAMILY["animal"]}
                                    | {"animal"})
                    dropped = [t["tag"] for t in entry["tags"] if t["tag"] in animal_words]
                    entry["tags"] = [t for t in entry["tags"] if t["tag"] not in animal_words]
                    supported = False
                    log.info("tracker %s: CLIP says not an animal (%.2f >= DIYKEY_CLIP_VETO=%.2f); "
                             "dropped %s", entry["trackerID"], p, veto,
                             ", ".join(dropped) or "nothing")
            # Blend before the umbrella tag: DIYKEY_CLIP_TAG_BLEND was tuned on "a photo of car,
            # night", not "car, night, vehicle".
            emb = clip_embed.blend(raw, [t["tag"] for t in entry["tags"]])
        except Exception as e:  # noqa: BLE001 -- a model failure must not lose the tags
            log.warning("tracker %s: CLIP failed (%r); no embedding", entry["trackerID"], e)
        if emb:
            entry["imgEmbed"] = emb
        reid = None
        if obj_type == "person":
            t0 = time.monotonic()
            reid = reid_model.embed(o["img"])
            _prof_add("reid", t0)
        if reid:
            entry["reidEmbed"] = reid
        umbrella = UMBRELLA.get(obj_type)
        if umbrella and not supported:
            log.info("tracker %s: Protect says %s but our models don't back it "
                     "(tags %s); not tagged %s", entry["trackerID"], obj_type,
                     ", ".join(t["tag"] for t in entry["tags"]) or "none", umbrella)
        elif umbrella and all(t["tag"] != umbrella for t in entry["tags"]):
            entry["tags"].append({"tag": umbrella,
                                  "confScore": round((hint.get("confidence") or 50) / 100, 3)})
        out.append(entry)
    return out




def _roi_list(roi_meta, ms):
    """The roi entries of roiMeta items with ts == ms; a roi is one dict or a list of them (the
    firmware's jq `select(.ts == $km) | .roi` passes either through, SW:2737-2760)."""
    out = []
    for item in roi_meta or ():
        if item.get("ts") != ms:
            continue
        roi = item.get("roi")
        out.extend(r for r in (roi if isinstance(roi, list) else [roi]) if isinstance(r, dict))
    return out


def build_result(tagger, camera_id, event_id, frames, pre_ms=0, hints=None, objects=None,
                 roi_meta=None, packages=None):
    """recognizeKeyFrames result (ramInferenceSchema) from {moment_ms: jpeg_path}; hints maps
    moment_ms -> the image entry when the frame is a crop of one object (image tasks).

    With roiMeta each key moment also carries tagObjs, that moment's roi list verbatim
    (SW:2737-2760; not in ramInferenceSchema M/315148:75, so firmware parity only).

    Sends keyMomentsTags[].searchSnapshots only for packages (package_detect, opt-in per
    camera); the real AI Key never does. ubnt_ai_infer_agent 0.0.24.4 (fw 2.2.8)
    RunRecognizeAnything sets tags and tagObjs on each key moment but never that field; its
    only writer is the JSON loader, and /tmp/snapshots crops are face/LPR/pose only, so the
    upload loop at SW:4062-4070 has nothing to send. Protect turns every entry into a NEW
    smartDetectObject, so a tracked walker or parked car would show up several times.
    Tracked objects are therefore tagged through thumbnailTags only; a package is an
    object Protect did not track, so a new detection is what it needs. Each package adds a key
    moment with its searchSnapshots entry and a thumbnailTags entry with its embedding
    (package_detect.key_moment_entry, thumbnail_entry); its JPEG is the caller's to send."""
    t0 = time.monotonic()
    key_moments, merged = [], {}
    for ms in sorted(frames):
        img = cv2.imread(frames[ms])
        if img is None:
            log.warning("could not read frame %s", frames[ms])
            continue
        _prof_add("ramframes", None)
        hint = (hints or {}).get(ms)
        tags = tag_crop(tagger, img, hint) if hint else tagger.tag_frame(img)
        km = {"keyMomentMs": int(ms), "tags": tags}
        rois = _roi_list(roi_meta, ms)
        if rois:
            km["tagObjs"] = rois
        key_moments.append(km)
        for t in tags:
            merged[t["tag"]] = max(merged.get(t["tag"], 0), t["confScore"])
    # Whole-frame tags vouch for a crop's species (agreed_species); image tasks have no whole frame.
    frame_tags = set(merged) if key_moments and not hints else None
    thumbs = thumbnail_tags(tagger, objects or [], frame_tags)
    if packages and key_moments:
        from diykey.ai import package_detect  # imports this module
        for p in packages:
            key_moments.append(package_detect.key_moment_entry(p, camera_id))
            entry = package_detect.thumbnail_entry(p)
            if entry:
                thumbs.append(entry)
            for t in p["tags"]:
                merged[t["tag"]] = max(merged.get(t["tag"], 0), t["confScore"])
    infer_ms = int((time.monotonic() - t0) * 1000)
    all_tags = [{"tag": t, "confScore": s} for t, s in sorted(merged.items(), key=lambda kv: -kv[1])]
    return {
        "cameraId": camera_id,
        "eventId": event_id,
        "status": "success",
        "description": describe(all_tags, thumbs),
        "keyMomentsTags": key_moments,
        **({"thumbnailTags": thumbs} if thumbs else {}),
        "inferBoxMs": infer_ms,
        "inferTagMs": 0,
        "inferTxtMs": 0,
        "preProcessMs": int(pre_ms),
        "timeElapsedMs": int(pre_ms) + infer_ms,
    }
