# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""The settings the local web UI may read and write in diykey.env.

One place lists every editable key, its type and its limits. The UI renders this
catalog; the env writer validates against it, so a browser cannot invent a key or
write a value the target's env parser would read differently.
"""
import math
import re

OFF_VALUES = {"0", "false", "no", "off"}
VLM_BACKENDS = ("off", "mlx", "transformers", "openai")
STT_BACKENDS = ("off", "openai")
_SAFE_TEXT = re.compile(r"^[^\x00-\x1f\x7f#\"'\\]*$")
_TOKEN = re.compile(r"^[A-Za-z0-9_.:/@+=-]*$")
_CSV = re.compile(r"^[A-Za-z0-9_.:,-]*$")


def setting(key, label, kind, default="", help="", choices=None, minimum=None,
            maximum=None, secret=False, advanced=False, placeholder="", unit=""):
    return {
        "key": key, "label": label, "kind": kind, "default": default, "help": help,
        "choices": list(choices or []), "min": minimum, "max": maximum,
        "secret": bool(secret or kind == "secret"), "advanced": advanced,
        "placeholder": placeholder, "unit": unit,
    }


def module(id, name, what, code, runs="", needs="", enable=None, settings=(),
           build_note="", follows=None):
    return {
        "id": id, "name": name, "what": what, "code": code, "runs": runs, "needs": needs,
        "enable": enable or {"control": "none"}, "settings": list(settings),
        "build_note": build_note, "follows": follows,
    }


MODULES = [
    module(
        "tags", "Object tags",
        "Tags and a description on every event, from the detector and optionally RAM++.",
        "ram_tagger.py", "YOLOv9-s 320 ONNX", "Key core only",
        enable={"control": "switch", "key": "DIYKEY_RAM_MODEL", "kind": "path"},
        build_note="RAM++ is a Docker build option (DIYKEY_WITH_RAM_PLUS=1). Elsewhere, "
                   "point DIYKEY_RAM_PLUS_MODEL at an export.",
        settings=[
            setting("DIYKEY_RAM_PLUS_MODEL", "RAM++ model", "path",
                    help="Optional second-stage tagger, ONNX."),
            setting("DIYKEY_RAM_TAGS", "Protect tag list", "path",
                    help="ram_tags.csv copied from your own console; without it RAM++ keeps "
                         "only a small built-in set."),
            setting("DIYKEY_RAM_PLUS_MAX", "Tags per image", "int", 16, minimum=1,
                    maximum=100),
            setting("DIYKEY_CLIP_TAG_BLEND", "Tag text blend", "float", 0.1,
                    minimum=0, maximum=1, unit="0 to 1",
                    help="Share of the object's tag text mixed into stored picture vectors."),
            setting("DIYKEY_CLIP_VETO", "Animal veto", "float", 0.9, minimum=0, maximum=1,
                    help="Drop claimed animal tags when CLIP is this sure it is something "
                         "else. 0 turns it off.", advanced=True),
        ]),
    module(
        "clip", "Find Anything",
        "Picture search and AI Trigger rules, from CLIP image and text vectors.",
        "clip_embed.py", "CLIP ViT-L/14, 768-d", "Key core and the nl-search socket",
        enable={"control": "switch", "key": "DIYKEY_CLIP", "kind": "flag"},
        build_note="CLIP is built into the Docker image (DIYKEY_WITH_CLIP=0 leaves it out). "
                   "Elsewhere open_clip downloads it on first use.",
        settings=[
            setting("DIYKEY_CLIP_MODEL", "Model", "path",
                    help="OpenVINO IR folder or an open_clip model name; empty uses the "
                         "built-in default."),
            setting("DIYKEY_CLIP_DEVICE", "Device", "text",
                    help="OpenVINO device, e.g. CPU or GPU.", placeholder="CPU"),
            setting("DIYKEY_CLIP_FP16", "FP16", "bool", False,
                    help="Half-precision weights on MPS/CUDA; needs a restart after the "
                         "first conversion.", advanced=True),
            setting("DIYKEY_NL_SEARCH", "nl-search socket", "bool", True,
                    help="The :7443 search socket. Off disables Find Anything."),
        ]),
    module(
        "reid", "Person re-ID",
        "Vectors so tap-to-find matches the same person across cameras.",
        "reid_model.py", "OSNet-AIN x1.0, 512-d", "Key core only",
        enable={"control": "switch", "key": "DIYKEY_REID_MODEL", "kind": "path"},
        settings=[
            setting("DIYKEY_REID_DEVICE", "Device", "text",
                    help="GPU, CPU-OV (OpenVINO) or empty for onnxruntime.",
                    placeholder="onnxruntime"),
        ]),
    module(
        "ssv", "Second Stage Verification",
        "Re-checks the camera's person, vehicle and animal detections.",
        "second_verifier.py", "The Object tags detector", "Object tags",
        enable={"control": "follow"},
        follows="tags",
        settings=[
            setting("DIYKEY_VERIFY_OVERRIDE", "Change type at", "float", 0.8,
                    minimum=0, maximum=1, unit="score",
                    help="Score at which another type replaces the camera's."),
            setting("DIYKEY_PERSON_REID", "Offer Person", "bool", True,
                    help="Offer the Person class in Second Stage Verification. It needs no "
                         "re-ID model."),
        ]),
    module(
        "face", "Faces",
        "Finds faces and groups them on the Faces page.",
        "face_recog.py", "YuNet + SFace", "Key core only",
        enable={"control": "switch", "key": "DIYKEY_FACE", "kind": "flag"},
        settings=[
            setting("DIYKEY_FACE_MODELS", "Model folder", "path",
                    help="Folder with the YuNet detector and SFace embedder."),
            setting("DIYKEY_FACE_MIN_PX", "Smallest face", "int", 40, minimum=0,
                    maximum=512, unit="px"),
            setting("DIYKEY_FACE_THRESH", "Detector floor", "float", 0.8, minimum=0,
                    maximum=1),
            setting("DIYKEY_FACE_MAX_ALIGN_RMS", "Alignment limit", "float", 12,
                    minimum=0, unit="px",
                    help="Lower keeps only frontal faces. 0 turns the gate off."),
            setting("DIYKEY_FACE_MIN_SHARPNESS", "Sharpness floor", "float", 20,
                    minimum=0, advanced=True),
            setting("DIYKEY_FACE_MAX_LANDMARK_ERR", "Landmark error", "float", 20,
                    minimum=0, unit="px", advanced=True),
        ]),
    module(
        "enhance", "Face Enhance",
        "Sharpens a face when someone presses Enhance on the Faces page.",
        "face_enhance.py", "GFPGAN v1.3", "Key core only",
        enable={"control": "switch", "key": "DIYKEY_FACE_ENHANCE", "kind": "flag"},
        build_note="GFPGAN is a Docker build option (DIYKEY_WITH_FACE_ENHANCE=1). Elsewhere, "
                   "set a model path.",
        settings=[
            setting("DIYKEY_FACE_ENHANCE_MODEL", "Model", "path",
                    help="GFPGAN ONNX, 512x512 input."),
            setting("DIYKEY_FACE_ENHANCE_SCALE", "Output size", "select", "2",
                    choices=["1", "2", "3", "4"], unit="x",
                    help="How much larger the enhanced face comes back. At most 1024 px a "
                         "side."),
            setting("DIYKEY_FACE_ENHANCE_PROVIDER", "Provider", "text",
                    help="coreml, mlprogram or cpu on macOS; empty picks the default.",
                    advanced=True),
        ]),
    module(
        "lpr", "Licence plates",
        "Plate number, colour and vehicle type on vehicle cards.",
        "lpr.py", "fast-alpr: plate detector + OCR", "Key core only",
        enable={"control": "switch", "key": "DIYKEY_LPR", "kind": "flag"},
        settings=[
            setting("DIYKEY_LPR_THRESH", "Detector floor", "float", 0.5, minimum=0,
                    maximum=1),
            setting("DIYKEY_LPR_MIN_PX", "Smallest plate", "int", 60, minimum=0,
                    unit="px"),
            setting("DIYKEY_LPR_OCR_MIN", "OCR confidence floor", "float", 0.4,
                    minimum=0, maximum=1, unit="score"),
            setting("DIYKEY_LPR_OCR_MODEL", "OCR model", "text",
                    help="A fast-plate-ocr model name or a local folder."),
            setting("DIYKEY_LPR_DETECTOR_MODEL", "Detector model", "text",
                    advanced=True),
        ]),
    module(
        "package", "Package detection",
        "Parcels left at the door, on the cameras you list.",
        "package_detect.py", "OWLv2 B/16", "Key core only",
        enable={"control": "switch", "key": "DIYKEY_PACKAGE_MODEL", "kind": "path"},
        build_note="OWLv2 is a Docker build option (DIYKEY_WITH_PACKAGE=1). Elsewhere, set "
                   "a model path.",
        settings=[
            setting("DIYKEY_PACKAGE_CAMERAS", "Cameras", "csv",
                    help="Protect camera ids. Empty checks no camera."),
            setting("DIYKEY_PACKAGE_MIN", "Detector floor", "float", 0.25, minimum=0,
                    maximum=1),
            setting("DIYKEY_PACKAGE_FRAMES", "Frames per event", "int", 2, minimum=1,
                    maximum=20),
            setting("DIYKEY_PACKAGE_DEVICE", "Device", "text",
                    help="CPU-OV or GPU for OpenVINO; empty uses onnxruntime."),
        ]),
    module(
        "e5", "Session search",
        "Text vectors for Deep Analysis search.",
        "e5_embed.py", "multilingual-e5-small, 384-d", "Key core and PostgreSQL",
        enable={"control": "switch", "key": "DIYKEY_E5_MODEL", "kind": "path"},
        build_note="Docker: compose.session-search.yaml sets this. PostgreSQL needs the "
                   "search extensions from the same file.",
        settings=[
            setting("DIYKEY_E5_DEVICE", "Device", "text",
                    help="ONNX Runtime or OpenVINO device; empty picks the default."),
            setting("DIYKEY_DESC_EMBED", "Embed descriptions", "bool", True,
                    help="Store an e5 vector for each description."),
        ]),
    module(
        "rerank", "Reranker",
        "Puts the best Deep Analysis results first; answers PostgreSQL's rerank() call.",
        "rerank_server.py", "ms-marco-MiniLM-L6-v2", "Key core and PostgreSQL",
        enable={"control": "switch", "key": "DIYKEY_RERANK_MODEL", "kind": "path"},
        build_note="Docker: compose.session-search.yaml sets this.",
        settings=[
            setting("DIYKEY_RERANK_DEVICE", "Device", "text",
                    help="Empty uses onnxruntime on the CPU."),
        ]),
    module(
        "vlm", "AI Summary & describe",
        "Event summaries, and Deep Understanding descriptions when Protect has deep mode on.",
        "vlm_describe.py", "MLX, transformers or an OpenAI-compatible server",
        "A model backend",
        enable={"control": "select", "key": "DIYKEY_VLM", "kind": "backend",
                "choices": list(VLM_BACKENDS)},
        settings=[
            setting("DIYKEY_VLM_MODEL", "Model", "text",
                    help="An MLX repo, a local model folder, or the server's model name."),
            setting("DIYKEY_VLM_URL", "Chat completions URL", "url",
                    help="Full URL, e.g. http://127.0.0.1:8000/v3/chat/completions."),
            setting("DIYKEY_VLM_API_KEY", "API key", "secret",
                    help="Sent as a bearer token when set."),
            setting("DIYKEY_DEEP_MODE", "Deep Understanding", "bool", False,
                    help="Advertise deep mode. While Protect's Deep Understanding is on it "
                         "stops asking this key for tags."),
            setting("DIYKEY_DESCRIBE_ATTRS", "Describe attributes", "bool", False,
                    help="Answer Protect's own describe prompts with the VLM."),
            setting("DIYKEY_VLM_VEHICLE_DETAIL", "Vehicle brand, model, year", "bool", False,
                    help="Off by default: small models guess these wrong."),
            setting("DIYKEY_VLM_TIMEOUT", "Summary timeout", "int", 14, minimum=1,
                    maximum=600, unit="s"),
            setting("DIYKEY_VLM_ATTR_TIMEOUT", "Attribute timeout", "int", 20, minimum=1,
                    maximum=600, unit="s"),
            setting("DIYKEY_DESCRIBE_DEADLINE_S", "Give up after", "int", 170, minimum=10,
                    maximum=1800, unit="s",
                    help="Seconds from Protect's request; keep it under 180."),
            setting("DIYKEY_VLM_QUEUE", "Own summary queue", "bool", True, advanced=True),
            setting("DIYKEY_VLM_EVENT_CONTEXT", "Whole-frame summaries", "bool", True,
                    advanced=True),
        ]),
    module(
        "stt", "Speech to text",
        "Captions for the cameras you allow, from an OpenAI-compatible Whisper server.",
        "speech_to_text.py", "Whisper via an OpenAI-compatible server", "A speech server",
        enable={"control": "select", "key": "DIYKEY_STT", "kind": "backend",
                "choices": list(STT_BACKENDS)},
        build_note="Docker: compose.stt.yaml runs the server. Otherwise point the URL at "
                   "your own Whisper endpoint.",
        settings=[
            setting("DIYKEY_STT_URL", "Transcription URL", "url",
                    help="Full URL, e.g. http://127.0.0.1:8001/v3/audio/transcriptions."),
            setting("DIYKEY_STT_MODEL", "Model name", "text"),
            setting("DIYKEY_STT_API_KEY", "API key", "secret",
                    help="Sent as a bearer token when set."),
            setting("DIYKEY_STT_LANGUAGE", "Language", "text",
                    help="ISO-639-1 code; empty lets the model detect it."),
            setting("DIYKEY_STT_CAMERAS", "Cameras", "csv",
                    help="Protect camera ids. Empty transcribes every camera Protect sends."),
        ]),
]

SYSTEM = [
    setting("DIYKEY_IDLE_UNLOAD_MIN", "Unload idle models after", "int", 60, minimum=0,
            unit="min", help="Frees Face Enhance and the VLM after they sit unused. Empty "
                             "keeps them loaded."),
    setting("DIYKEY_TASK_WORKERS", "Task workers", "int", 1, minimum=1, maximum=32),
    setting("DIYKEY_TASK_QUEUE_MAX", "Queue limit", "int", 200, minimum=1, maximum=100000),
    setting("DIYKEY_TASK_DROP_AGE_S", "Drop a task after", "int", 900, minimum=1,
            unit="s", advanced=True),
    setting("DIYKEY_PREFETCH_WORKERS", "Prefetch workers", "int", 2, minimum=0,
            maximum=32, advanced=True),
    setting("DIYKEY_TORCH_THREADS", "Torch threads", "int", 8, minimum=1, maximum=256,
            advanced=True),
    setting("DIYKEY_PSQL_BUDGET_GB", "Search database budget", "int", 0, minimum=0,
            unit="GB", help="Used space that counts as full. 0 turns the budget off.",
            advanced=True),
]

MODULE_BY_ID = {m["id"]: m for m in MODULES}
SETTINGS = {}
for _module in MODULES:
    for _setting in _module["settings"]:
        SETTINGS[_setting["key"]] = _setting
for _setting in SYSTEM:
    SETTINGS[_setting["key"]] = _setting
# The enable controls are written by the same form, so they must validate too.
for _module in MODULES:
    _enable = _module["enable"]
    _key = _enable.get("key")
    if not _key or _key in SETTINGS:
        continue
    if _enable.get("kind") == "flag":
        SETTINGS[_key] = setting(_key, _module["name"], "bool", True)
    elif _enable.get("kind") == "path":
        SETTINGS[_key] = setting(_key, _module["name"], "path", "")
    elif _enable.get("kind") == "backend":
        SETTINGS[_key] = setting(_key, _module["name"], "select", "off",
                                 choices=_enable.get("choices") or [])

GROUPS = {
    "modules": [m["id"] for m in MODULES],
    "system": [s["key"] for s in SYSTEM],
}


def is_off(value):
    return str(value or "").strip().lower() in OFF_VALUES


def as_bool(value, default=False):
    if value is None or str(value).strip() == "":
        return default
    return not is_off(value)


def _enable(module, values, on_by_id):
    control = module["enable"]
    kind = control.get("kind")
    key = control.get("key")
    if control["control"] == "follow":
        return bool(on_by_id.get(module.get("follows"), False))
    if control["control"] == "none":
        return True
    value = values.get(key)
    if kind == "flag":
        # Flags are on unless explicitly off, matching ucp4_client._enabled.
        return not is_off(value)
    if kind == "path":
        return bool(str(value or "").strip())
    if kind == "backend":
        choices = control.get("choices") or []
        return str(value or "").strip() in choices and not is_off(value)
    return bool(value)


def _ready(module, values):
    mid = module["id"]
    if mid == "tags":
        return bool(str(values.get("DIYKEY_RAM_MODEL") or "").strip())
    if mid == "enhance":
        return bool(str(values.get("DIYKEY_FACE_ENHANCE_MODEL") or "").strip())
    if mid == "vlm":
        backend = str(values.get("DIYKEY_VLM") or "").strip()
        if backend == "openai":
            return bool(str(values.get("DIYKEY_VLM_URL") or "").strip())
        if backend in ("mlx", "transformers"):
            return bool(str(values.get("DIYKEY_VLM_MODEL") or "").strip())
        return False
    if mid == "stt":
        return bool(str(values.get("DIYKEY_STT_URL") or "").strip())
    if mid in ("reid", "package", "e5", "rerank"):
        return bool(str(values.get(module["enable"].get("key")) or "").strip())
    if mid == "ssv":
        return bool(str(values.get("DIYKEY_RAM_MODEL") or "").strip())
    return True


def describe_modules(values, exists=None):
    """Render-ready module rows. `exists` maps a path to a bool, for a model hint."""
    rows = []
    on_by_id = {}
    for module in MODULES:
        on_by_id[module["id"]] = _enable(module, values, on_by_id)
    for module in MODULES:
        settings = []
        for spec in module["settings"]:
            value = values.get(spec["key"], "")
            if spec["kind"] == "bool":
                present = as_bool(value, bool(spec["default"]))
            else:
                present = bool(str(value or "").strip())
            display = "" if value is None else str(value)
            if spec["kind"] == "select" and not display.strip():
                display = str(spec["default"])
            settings.append({
                **spec,
                "value": "" if spec["secret"] else display,
                "set": present,
                "source": "env",
            })
        row = {
            "id": module["id"], "name": module["name"], "what": module["what"],
            "code": module["code"], "runs": module["runs"], "needs": module["needs"],
            "build_note": module["build_note"], "settings": settings,
            "on": bool(on_by_id[module["id"]]),
            "ready": bool(_ready(module, values)),
            "enable": dict(module["enable"]),
        }
        if module.get("follows"):
            row["follows"] = module["follows"]
        if module["enable"].get("key"):
            row["enable"]["value"] = str(values.get(module["enable"]["key"], ""))
        rows.append(row)
    return rows


def validate(key, value):
    """(normalized string or None to clear, error). Values are stored unquoted."""
    spec = SETTINGS.get(key)
    if spec is None:
        return None, f"unknown setting {key}"
    if value is None:
        return "", ""
    if isinstance(value, bool):
        value = "1" if value else "0"
    text = str(value).strip()
    kind = spec["kind"]
    if text == "":
        return "", ""
    if not _SAFE_TEXT.match(text) or len(text) > 4096:
        return None, f"{key} contains a character the env files cannot carry safely"
    if kind == "bool":
        if text.lower() not in ("0", "1", "true", "false", "yes", "no", "on", "off"):
            return None, f"{key} must be on or off"
        return ("1" if text.lower() not in OFF_VALUES else "0"), ""
    if kind == "int":
        try:
            number = int(text, 10)
        except ValueError:
            return None, f"{key} must be a whole number"
        if spec["min"] is not None and number < spec["min"]:
            return None, f"{key} must be at least {spec['min']}"
        if spec["max"] is not None and number > spec["max"]:
            return None, f"{key} must be at most {spec['max']}"
        return str(number), ""
    if kind == "float":
        try:
            number = float(text)
        except ValueError:
            return None, f"{key} must be a number"
        if not math.isfinite(number):
            return None, f"{key} must be a finite number"
        if spec["min"] is not None and number < spec["min"]:
            return None, f"{key} must be at least {spec['min']}"
        if spec["max"] is not None and number > spec["max"]:
            return None, f"{key} must be at most {spec['max']}"
        return ("%g" % number), ""
    if kind == "select":
        if text not in spec["choices"]:
            return None, f"{key} must be one of {', '.join(spec['choices'])}"
        return text, ""
    if kind == "url":
        if not text.lower().startswith(("http://", "https://")):
            return None, f"{key} must be an http(s) URL"
        return text, ""
    if kind == "csv":
        if not _CSV.match(text):
            return None, f"{key} must be comma-separated ids"
        return text, ""
    if kind == "secret":
        if not _TOKEN.match(text):
            return None, f"{key} contains a character a token cannot carry"
        return text, ""
    if kind == "path":
        if not _SAFE_TEXT.match(text):
            return None, f"{key} is not a usable path"
        return text, ""
    # text
    if not _SAFE_TEXT.match(text):
        return None, f"{key} contains a character the env files cannot carry safely"
    return text, ""
