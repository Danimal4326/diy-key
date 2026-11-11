# SPDX-License-Identifier: AGPL-3.0-or-later
"""One-image VLM description, the AI Key's "NeXT AI Summary".

The AI Key's ui-vlm-agent (firmware 2.0.4 vlm-model/model.py, 2.2.8
vlmenv/app.py) runs InternVL2-1B on one still per event and returns a short
sentence. What it does, which this module reproduces:

  pre   crop the top 10% of the frame (Protect burns its timestamp overlay
        there), then shrink so the long side is at most 1280 px (Lanczos), then
        one 448x448 tile (no dynamic tiling) with ImageNet mean/std.
  gen   greedy (do_sample False), max_new_tokens 128, repetition_penalty 1.1,
        a "compliant image summarizer" system message and a prompt asking for
        20 words or fewer about the main subject / unusual actions, ignoring
        text, plates, brands, background and timestamp, and not guessing the
        camera angle or location.
  post  delete "The image shows/depicts/captures/features " anywhere, upper-case
        the first letter, drop repeated ", "-separated phrases (the 1B model
        loops: "a car, a car, a car") and end with a full stop.

Backends (DIYKEY_VLM, default "off" so nothing loads unless asked):
  mlx           mlx_vlm on Apple Silicon. DIYKEY_VLM_MODEL names an mlx-community
                repo, e.g. SmolVLM2 or Qwen3-VL-2B (both Apache-2.0). Avoid
                Qwen2.5-VL-3B: its Qwen Research licence is non-commercial
                (the 2.5 7B/32B/72B and the 3-series small models are Apache).
  transformers  an InternVL2/2.5-1B-style checkpoint at a local path
                (DIYKEY_VLM_MODEL), loaded with trust_remote_code and its own
                .chat(). This is how a user can run the weights from their own
                AI Key firmware (/usr/local/lib/vlm-model); Ubiquiti's fine-tune
                is not redistributable, so DIY-Key never ships or fetches it.
                OpenGVLab/InternVL2_5-1B (MIT) is the public stand-in.
  openai        a VLM in another process, e.g. Qwen3-VL-2B-Instruct served by OpenVINO
                Model Server, behind an OpenAI-compatible chat-completions endpoint.
                DIYKEY_VLM_URL is the full URL (OVMS serves /v3/chat/completions, most
                others /v1/...) and DIYKEY_VLM_MODEL the model name the server expects.
                Same prompt and 448-bounded image as mlx, sent as a JPEG data URL.

attributes() runs Protect's own describe prompt (deep mode, DIYKEY_DESCRIBE_ATTRS) on any of
these backends; an openai call there waits DIYKEY_VLM_ATTR_TIMEOUT seconds instead of the
summary's DIYKEY_VLM_TIMEOUT, or less when the caller's deadline is nearer.
Its vehicleBrand/vehicleModel/vehicleYear labels are dropped unless DIYKEY_VLM_VEHICLE_DETAIL=1.
Placeholder values (unknown, none, n/a, ...) and values off Protect's closed lists (CLOSED_VOCAB)
are always dropped.

Imports are lazy, so the module costs nothing when off; a missing dependency
logs once and every call returns None. One inference at a time under a module
lock: these models are hundreds of MB to GBs and not thread-safe on MPS.
Any error returns None; the caller treats that as "no summary".
"""
import base64
import json
import logging
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request

import cv2
import numpy as np

from diykey.ai.cloud import vision
from diykey.core import urls

log = logging.getLogger("diykey.vlm")

# Firmware values (model.py resize_image / run_inference).
CROP_TOP_FRAC = 0.10
MAX_SIDE = 1280
TILE = 448
MAX_NEW_TOKENS = 128
REPETITION_PENALTY = 1.1
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# Default for DIYKEY_VLM_TIMEOUT: under Protect's 15 s on-demand summary limit, with room for the
# frame fetch and the POST.
OPENAI_TIMEOUT_S = 14

# The firmware prompt's rules, paraphrased, plus two learnt live (2026-11-11, Qwen3-VL-4B on
# real frames): without them the model adds guesses ("suggesting relaxed downtime") and remarks
# on the image itself ("captured in monochrome", "dim lighting"). 20 words, not the firmware's 30:
# the good replies were that short anyway. A rule asking it to say when nothing is there made it
# call a frame with a small cat in it empty, so there is none.
SYSTEM = "You describe images briefly and follow the instructions exactly."
PROMPT = (
    "Summarise this image in one sentence of no more than 20 words. Rules:\n"
    "- Describe only the main subject or any unusual action.\n"
    "- State only what is visible. Do not guess mood, intent or meaning; avoid words like "
    "\"suggesting\", \"appearing\" or \"seems\".\n"
    "- Do not mention lighting, colours, image quality, or that the image is black and white "
    "or taken at night.\n"
    "- Ignore visible text such as licence plates and brand names.\n"
    "- Do not describe the background or the timestamp.\n"
    "- Do not guess the camera angle, the location or the setting."
)

# app.py REDUNDANT_PHRASE: removed with str.replace, i.e. anywhere, case-sensitive.
_REDUNDANT = ("The image shows ", "The image depicts ",
              "The image captures ", "The image features ")

# cloud: no local model, only the service and cameras chosen in the web console (cloud_vision).
RUNNERS = ("mlx", "transformers", "openai", "cloud")
# Kept back from a cloud request so the local model can still answer inside Protect's limit.
LOCAL_RESERVE_S = 5
BACKENDS = RUNNERS + ("off",)

_lock = threading.Lock()        # one inference at a time
_load_lock = threading.Lock()
_loaded = {}                    # (backend, model, mtime) -> inference callable
_failed = set()                 # (backend, model, mtime) that failed to load: logged once
_last_used = 0.0                # monotonic time of the last describe/attributes call


def preprocess(bgr, crop_top=True):
    """BGR frame -> RGB uint8 array, top 10% cropped, long side <= 1280. crop_top=False is for
    a crop that already left the frame's timestamp band out: it would lose its own top."""
    h = bgr.shape[0]
    img = bgr[int(h * CROP_TOP_FRAC):] if crop_top else bgr
    h, w = img.shape[:2]
    if max(w, h) > MAX_SIDE:
        s = MAX_SIDE / float(max(w, h))
        # int() truncation matches the firmware's PIL resize arithmetic.
        img = cv2.resize(img, (int(w * s), int(h * s)),
                         interpolation=cv2.INTER_LANCZOS4)
    return np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def postprocess(text):
    """Firmware clean-up of the model's reply (app.py)."""
    # Replace before stripping, as the firmware does (it never strips): a bare
    # "The image shows " must vanish, not survive as "The image shows".
    text = text or ""
    for p in _REDUNDANT:
        text = text.replace(p, "")
    text = text.strip()
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    # Capitalised first, deduped second (firmware order), so a loop that
    # starts the reply ("A car, a car") keeps one repeat; exact match only.
    seen, parts = set(), []
    for part in text.split(", "):
        if part not in seen:
            seen.add(part)
            parts.append(part)
    text = ", ".join(parts)
    if text and not text.endswith("."):
        text += "."
    return text


def _mlx_backend(model_id):
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config
    from PIL import Image

    model, processor = load(model_id)
    config = load_config(model_id)

    def run(rgb, prompt, system=None, max_tokens=None):
        # Single-tile like the firmware: hand the model a 448 square-bounded
        # image rather than letting a dynamic-resolution model tile 1280 px.
        pil = Image.fromarray(rgb)
        pil.thumbnail((TILE, TILE), Image.LANCZOS)
        formatted = apply_chat_template(processor, config,
                                        (system or SYSTEM) + "\n" + prompt, num_images=1)
        out = generate(model, processor, formatted, [pil],
                       max_tokens=max_tokens or MAX_NEW_TOKENS, temperature=0.0,
                       repetition_penalty=REPETITION_PENALTY, verbose=False)
        return getattr(out, "text", out)
    return run


def _transformers_backend(model_path):
    if os.geteuid() == 0 and os.environ.get("DIYKEY_ALLOW_ROOT_MODEL_CODE") != "1":
        # The launchd daemon runs as root and the model directory is user-writable;
        # trust_remote_code would execute user code as root. Refuse unless explicitly allowed.
        raise RuntimeError("refusing trust_remote_code model code as root; "
                           "set DIYKEY_ALLOW_ROOT_MODEL_CODE=1")
    import torch
    from transformers import AutoModel, AutoTokenizer
    from diykey.core import config
    torch.set_num_threads(config.torch_threads())

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if dev == "mps" else torch.float32
    # Firmware loads bf16 + flash-attn on CUDA; neither exists on MPS.
    model = AutoModel.from_pretrained(
        model_path, torch_dtype=dtype, low_cpu_mem_usage=True,
        use_flash_attn=False, use_safetensors=True,
        trust_remote_code=True).eval().to(dev)
    model.system_message = SYSTEM
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True,
                                        use_fast=False)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    gen = dict(max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
               repetition_penalty=REPETITION_PENALTY)

    def run(rgb, prompt, system=None, max_tokens=None):
        # One 448x448 bicubic tile, squashed (no aspect keep), as T.Resize did.
        tile = cv2.resize(rgb, (TILE, TILE), interpolation=cv2.INTER_CUBIC)
        x = torch.from_numpy(tile).permute(2, 0, 1).float() / 255.0
        x = ((x - mean) / std).unsqueeze(0).to(dev, dtype)
        # Callers hold vlm_describe._lock, so swapping the system message is safe.
        model.system_message = system or SYSTEM
        with torch.no_grad():
            # InternVL's chat() wants "<image>\n" or prepends it itself.
            return model.chat(tok, x, "<image>\n" + prompt,
                              dict(gen, max_new_tokens=max_tokens or MAX_NEW_TOKENS))
    return run


def _openai_backend(model):
    url = os.environ.get("DIYKEY_VLM_URL", "").strip()
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("DIYKEY_VLM_URL must be the server's http(s) chat-completions URL")

    def run(rgb, prompt, system=None, max_tokens=None, timeout=None):
        h, w = rgb.shape[:2]
        if max(w, h) > TILE:
            s = TILE / float(max(w, h))
            rgb = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))),
                             interpolation=cv2.INTER_LANCZOS4)
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError("JPEG encode failed")
        data_url = "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode("ascii")
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system or SYSTEM},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": prompt},
                ]},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens or MAX_NEW_TOKENS,
            # Not an OpenAI field: OVMS and vLLM apply it, a strict server may reject the request.
            # Small models loop without it (Protect's vehicle prompt runs to max_tokens); a
            # per-occurrence frequency_penalty misspells labels that reuse description words.
            "repetition_penalty": REPETITION_PENALTY,
        }
        headers = {"Content-Type": "application/json"}
        api_key = (os.environ.get("DIYKEY_VLM_API_KEY") or "").strip()
        if api_key:
            headers["Authorization"] = "Bearer " + api_key
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers=headers, method="POST")
        try:
            with urls.urlopen_no_redirect(req, timeout=timeout or summary_timeout()) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}")
                reply = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            e.close()  # it holds the open response; unclosed, each failure leaks a socket
            raise
        return reply["choices"][0]["message"]["content"]
    return run


_FACTORIES = {"mlx": _mlx_backend, "transformers": _transformers_backend,
              "openai": _openai_backend}


def _get_backend(name, model):
    try:
        mtime = os.path.getmtime(model)
    except OSError:
        mtime = None
    key = (name, model, mtime)
    if key in _loaded:
        return _loaded[key]
    if key in _failed:
        return None
    with _load_lock:
        if key in _loaded:
            return _loaded[key]
        try:
            if not model:
                raise ValueError("DIYKEY_VLM_MODEL is not set")
            fn = _FACTORIES[name](model)
        except Exception as e:  # ImportError included: missing deps
            _failed.add(key)
            log.warning("VLM %s backend unavailable (%s): %s", name, model, e)
            return None
        log.info("VLM %s backend loaded: %s", name, model)
        _loaded[key] = fn
        return fn


def enabled():
    return os.environ.get("DIYKEY_VLM", "off").strip().lower() in RUNNERS


def _ask_cloud(rgb, system, prompt, camera, name, total):
    """(text or None, seconds left for the local model)."""
    if not vision.ready(camera):
        return None, total
    t0 = time.monotonic()
    text = vision.ask(rgb, system, prompt, camera,
                            total if name == "cloud" else total - LOCAL_RESERVE_S)
    return text, max(1.0, total - (time.monotonic() - t0))


def describe(bgr, backend=None, context=None, crop_top=True, timeout=None, camera=None):
    """Describe one BGR frame; None when off, unavailable or on any error.

    backend: an injected callable(rgb, prompt) -> str (tests), otherwise chosen
    by DIYKEY_VLM with the model from DIYKEY_VLM_MODEL.
    context: extra instructions appended to PROMPT for this call only (what triggered the
    event, what to ignore). crop_top: see preprocess. timeout: seconds an openai request may
    take instead of summary_timeout() (the local backends cannot be cut short).
    camera: Protect's camera id; without one the picture never leaves the key.
    """
    try:
        name = None
        if backend is None:
            name = os.environ.get("DIYKEY_VLM", "off").strip().lower()
            if name not in RUNNERS:
                if name != "off" and ("bad", name) not in _failed:
                    _failed.add(("bad", name))
                    log.warning("DIYKEY_VLM=%r unknown (want %s)", name, BACKENDS)
                return None
        rgb = preprocess(bgr, crop_top=crop_top)
        prompt = f"{PROMPT}\n{context}" if context else PROMPT
        if backend is None and camera:
            total = timeout or summary_timeout()
            text, left = _ask_cloud(rgb, SYSTEM, prompt, camera, name, total)
            if text:
                return postprocess(text) or None
            if left < total:
                timeout = left
        if name == "cloud":
            return None
        with _lock:
            _touch()
            if backend is None:
                # Look up under the lock the idle sweep clears the registry with, or the sweep
                # could drop this backend before the call and the next event load a second copy.
                backend = _get_backend(name, os.environ.get("DIYKEY_VLM_MODEL", ""))
                if backend is None:
                    return None
            if name == "openai" and timeout:
                raw = backend(rgb, prompt, timeout=timeout)
            else:
                raw = backend(rgb, prompt)
        return postprocess(raw) or None
    except Exception as e:
        log.warning("VLM describe failed: %s", e)
        return None


# Deep-mode attributes with Protect's own describe prompt (changeDescribePrompts):
# the prompt asks for {"description": ..., "labels": ["key:value", ...]} JSON, which needs
# more room than the 128-token summary.
ATTR_MAX_NEW_TOKENS = 384
# A full 384-token reply from a 2B model on an iGPU outlasts the summary's 14 s.
ATTR_TIMEOUT_S = 20


def _seconds_setting(env, name, default):
    """env[name] as a positive number of seconds, or default (one warning per bad value)."""
    env = os.environ if env is None else env
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = 0
    if value > 0 and math.isfinite(value):
        return value
    if (name, raw) not in _failed:
        _failed.add((name, raw))
        log.warning("%s=%r is not a positive number; using %s s", name, raw, default)
    return default


def summary_timeout(env=None):
    """Seconds an openai summary request may take (DIYKEY_VLM_TIMEOUT)."""
    return _seconds_setting(env, "DIYKEY_VLM_TIMEOUT", OPENAI_TIMEOUT_S)


def attr_timeout(env=None):
    """Seconds an openai attributes call may take (DIYKEY_VLM_ATTR_TIMEOUT)."""
    return _seconds_setting(env, "DIYKEY_VLM_ATTR_TIMEOUT", ATTR_TIMEOUT_S)


# Values a VLM writes when it can't tell, compared without case or punctuation. Protect's
# sanitizeSessionLabels screens these for vehicleModel only (Protect 7.3.74) and stores the rest,
# e.g. hairColor:unknown, as session labels.
_PLACEHOLDER_VALUES = {"", "unknown", "unspecified", "none", "na", "null", "notvisible",
                       "notapplicable", "unclear", "uncertain", "undetermined", "unsure"}
# The describe schema's closed lists (DESCRIBE_VOCAB, Protect 7.3.74) for namespaces that
# sanitizeSessionLabels passes with any value; a small VLM writes off-list values (vehicleUse:
# pickup). vehicleBrand is left out: the sanitizer accepts brands the schema lacks. The person
# keys (top, carry, ...) are already mapped through fixed lists by the sanitizer.
CLOSED_VOCAB = {
    "gender": ("male", "female"),
    "ageRange": ("child", "teen", "adult", "senior"),
    "facialHair": ("beard", "mustache", "goatee", "stubble", "cleanshaven"),
    "hairColor": ("black", "brown", "blonde", "gray", "white", "red", "dark", "light"),
    "hairLength": ("bald", "short", "medium", "long"),
    "accessory": ("glasses", "sunglasses", "mask", "hat", "cap", "beanie", "hood", "helmet"),
    "vehicleType": ("bike", "motorcycle", "car", "suv", "truck", "van", "bus"),
    "bodyStyle": ("sedan", "hatchback", "coupe", "wagon", "convertible", "pickup", "minivan"),
    "vehicleUse": ("delivery", "taxi", "police", "ambulance", "fire", "schoolbus", "transit",
                   "construction", "tow", "commercial"),
    "species": ("dog", "cat", "bird", "deer", "horse", "cow", "rabbit", "squirrel", "raccoon",
                "fox", "skunk", "bear", "coyote", "rodent", "reptile"),
    "size": ("small", "medium", "large"),
    "collar": ("true",),
}
_CLOSED_KEYS = {k.lower(): k for k in CLOSED_VOCAB}


def _ident(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _attribute_label(key, val):
    """key:val as sent to Protect, or None for a placeholder or a value off a closed list. A
    closed-list value takes Protect's spelling ("School Bus" -> schoolbus)."""
    ident = _ident(val)
    if ident in _PLACEHOLDER_VALUES or ident == _ident(key):
        return None
    closed = _CLOSED_KEYS.get(key.lower())
    if closed:
        return f"{closed}:{ident}" if ident in CLOSED_VOCAB[closed] else None
    return f"{key}:{val}"


def _parse_attribute_reply(text):
    """(labels, problem): problem says why the reply is not the prompt's JSON, else None."""
    if not text or not text.strip():
        return [], "empty reply"
    start, end = text.find("{"), text.rfind("}")
    if start < 0:
        return [], "no JSON object in the reply"
    # A reply cut at the token limit ends mid-object.
    cut = f"JSON cut off after {len(text)} characters (token limit?)"
    if end <= start:
        return [], cut
    try:
        obj = json.loads(text[start:end + 1])
    except ValueError:
        return [], cut if text.count("{") > text.count("}") else "invalid JSON"
    labels = obj.get("labels") if isinstance(obj, dict) else None
    if not isinstance(labels, list):
        return [], "no labels list in the JSON"
    out = []
    for label in labels:
        if isinstance(label, str):
            key, sep, val = label.strip().partition(":")
            label = _attribute_label(key.strip(), val.strip()) if sep and key.strip() else None
            if label and label not in out:
                out.append(label)
    return out, None


# Protect's session-label namespaces (sanitizeSessionLabels, Protect 7.3.74) that a small VLM
# guesses: different brands for one vehicle across runs, wrong models, invented years.
VEHICLE_DETAIL_KEYS = ("vehiclebrand", "vehiclemodel", "vehicleyear")


def vehicle_detail(env=None):
    """True when DIYKEY_VLM_VEHICLE_DETAIL keeps the VLM's brand/model/year labels."""
    env = os.environ if env is None else env
    return (env.get("DIYKEY_VLM_VEHICLE_DETAIL") or "").strip().lower() in (
        "1", "true", "yes", "on")


def drop_vehicle_detail(labels, env=None):
    """labels without vehicleBrand/vehicleModel/vehicleYear, unless vehicle_detail() is on."""
    if vehicle_detail(env):
        return list(labels)
    return [x for x in labels if x.partition(":")[0].strip().lower() not in VEHICLE_DETAIL_KEYS]


def attributes_unavailable(env=None):
    """Why no backend can run attributes(), or None when the settings allow it."""
    env = os.environ if env is None else env
    name = (env.get("DIYKEY_VLM") or "off").strip().lower()
    if name not in RUNNERS:
        return f"DIYKEY_VLM is {name!r} (want one of {', '.join(RUNNERS)})"
    if name == "cloud":
        return None
    if not (env.get("DIYKEY_VLM_MODEL") or "").strip():
        return "DIYKEY_VLM_MODEL is not set"
    if name == "openai" and not (env.get("DIYKEY_VLM_URL") or "").strip().lower().startswith(
            ("http://", "https://")):
        return "DIYKEY_VLM_URL is not an http(s) URL"
    return None


def warn_attributes_unavailable(env=None):
    """Log once at startup when DIYKEY_DESCRIBE_ATTRS is on but attributes() cannot run, and
    return the reason (None when off or fine): otherwise every describe just sends no labels."""
    env = os.environ if env is None else env
    if (env.get("DIYKEY_DESCRIBE_ATTRS") or "").strip().lower() not in ("1", "true", "yes", "on"):
        return None
    reason = attributes_unavailable(env)
    if reason:
        log.warning("DIYKEY_DESCRIBE_ATTRS is on but no VLM can answer describe prompts: %s",
                    reason)
    return reason


def attributes(bgr, system_prompt, user_prompt, backend=None, max_tokens=None, kind=None,
               timeout=None, camera=None):
    """Protect key:value labels for one object crop (BGR) using Protect's describe prompt;
    [] when off, unavailable, unparseable or on any error. backend: callable(rgb, prompt,
    system=..., max_tokens=...), unlike describe's (rgb, prompt). kind (person, vehicle, ...)
    only names the object in log lines. timeout: the caller's time left, which shortens an
    openai request below attr_timeout()."""
    kind = kind or "object"
    try:
        name = None
        if backend is None:
            name = os.environ.get("DIYKEY_VLM", "off").strip().lower()
            if name not in RUNNERS:
                return []
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        kwargs = {"system": system_prompt, "max_tokens": max_tokens or ATTR_MAX_NEW_TOKENS}
        left = min(attr_timeout(), timeout) if timeout else attr_timeout()
        if backend is None and camera:
            text, left = _ask_cloud(rgb, system_prompt, user_prompt, camera, name, left)
            labels, problem = _parse_attribute_reply(text) if text else ([], "no answer")
            if not problem:
                return drop_vehicle_detail(labels)
        if name == "cloud":
            return []
        if name == "openai":
            kwargs["timeout"] = left
        with _lock:
            _touch()
            if backend is None:
                # Under the lock, as in describe().
                backend = _get_backend(name, os.environ.get("DIYKEY_VLM_MODEL", ""))
                if backend is None:
                    return []
            raw = backend(rgb, user_prompt, **kwargs)
        text = getattr(raw, "text", raw)
        labels, problem = _parse_attribute_reply(text if isinstance(text, str) else None)
        if problem:
            log.warning("VLM attributes (%s): %s; no labels", kind, problem)
        elif not labels:
            log.info("VLM attributes (%s): the reply has no labels", kind)
        return drop_vehicle_detail(labels)
    except Exception as e:
        log.warning("VLM attributes (%s) failed: %s", kind, e)
        return []


def _touch():
    global _last_used
    _last_used = time.monotonic()


def loaded():
    return bool(_loaded)


def prewarm():
    """Load the configured backend in the background when it isn't loaded (an event has
    arrived after an idle unload: tagging runs first, so the summary finds it ready)."""
    name = os.environ.get("DIYKEY_VLM", "off").strip().lower()
    if _loaded or not enabled() or name == "cloud":
        return None
    _touch()  # so the idle sweep doesn't drop it again before the summary uses it
    t = threading.Thread(target=_get_backend,
                         args=(name, os.environ.get("DIYKEY_VLM_MODEL", "")),
                         daemon=True, name="diykey-vlm-prewarm")
    t.start()
    return t


def unload_if_idle(idle_s, now=None):
    """Drop the loaded backends when unused for idle_s (idle_unload); True when dropped.
    Skips while an inference or a load holds its lock; the next call loads it again."""
    now = time.monotonic() if now is None else now
    if not _loaded or now - _last_used < idle_s or not _lock.acquire(blocking=False):
        return False
    try:
        if not _load_lock.acquire(blocking=False):
            return False
        try:
            if not _loaded or now - _last_used < idle_s:
                return False
            _loaded.clear()
            return True
        finally:
            _load_lock.release()
    finally:
        _lock.release()
