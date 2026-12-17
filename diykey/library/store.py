# SPDX-License-Identifier: AGPL-3.0-or-later
"""The web console's model library: every model the key can load, where it lives, what uses it.

Three places hold models. Built-in ones come with the image (diykey/models, the plate models
fast-plate-ocr caches) and are never deleted. The library folder (DIYKEY_MODEL_LIBRARY) holds
one folder per model, `<root>/<id>/` with its files and a model.json manifest; uploads and
conversions land there, and anything already in a mounted models folder is listed with a
manifest worked out from its file names. Server models are what each model server's
/v1/models reports.

A model is in use when the saved diykey.env, the running core (the process environment, for
the modules runtime.json reports on) or the caller's unsaved edits name it; such a model is
never deleted. Uploads stream to a temporary folder inside the library, are unpacked (zip files
checked against path tricks and size bombs), checked by model_kinds in a child process, and
only then renamed into place.
"""
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import stat
import threading
import time
import zipfile
from datetime import datetime, timezone
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest

from diykey.core import env_schema
from diykey.targets import envfile
from diykey.library import model_kinds

log = logging.getLogger("diykey.models")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILTIN_DIR = os.path.join(_ROOT, "models")
# Where fast-plate-ocr keeps the plate models the image downloads at build time.
LPR_CACHE = os.path.join("~", ".cache", "fast-plate-ocr")
# Folders a compose file mounts read-only next to the library.
EXTRA_DIRS = ("/models", "/models-extra")
DOCKER_LIBRARY = "/models-lib"
MANIFEST = "model.json"
UPLOAD_MAX_DEFAULT = 4 << 30
ZIP_MAX_ENTRIES = 20000
SERVER_TTL_S = 30
SERVER_TIMEOUT_S = 2
_CHUNK = 1 << 20
_WALK_MAX = 20000

# lpr.OCR_MODEL_DEFAULT: what the loader uses when DIYKEY_LPR_OCR_MODEL is unset.
LPR_OCR_DEFAULT = "cct-s-v2-global-model"
# The modules each model setting feeds. The face folder also holds Face Enhance's detector.
FEATURES = {
    "DIYKEY_RAM_MODEL": ["tags"], "DIYKEY_RAM_PLUS_MODEL": ["tags"],
    "DIYKEY_RAM_TAGS": ["tags"], "DIYKEY_CLIP_MODEL": ["clip"], "DIYKEY_REID_MODEL": ["reid"],
    "DIYKEY_FACE_MODELS": ["face", "enhance"], "DIYKEY_FACE_ENHANCE_MODEL": ["enhance"],
    "DIYKEY_PACKAGE_MODEL": ["package"], "DIYKEY_E5_MODEL": ["e5"],
    "DIYKEY_RERANK_MODEL": ["rerank"], "DIYKEY_LPR_OCR_MODEL": ["lpr"],
    "DIYKEY_VLM_MODEL": ["vlm"], "DIYKEY_STT_MODEL": ["stt"],
}
# The model servers and the settings that reach them.
SERVERS = {"vlm": ("DIYKEY_VLM_URL", "DIYKEY_VLM_API_KEY"),
           "stt": ("DIYKEY_STT_URL", "DIYKEY_STT_API_KEY")}
_ENV_KEYS = set(FEATURES) | {k for pair in SERVERS.values() for k in pair} | {
    "DIYKEY_FACE", "DIYKEY_FACE_ENHANCE", "DIYKEY_LPR"}

_upload_lock = threading.Lock()
_server_lock = threading.Lock()
_server_cache = {}
_recheck_lock = threading.Lock()
_recheck_busy = set()


class ModelError(Exception):
    """A refused request; str() is the reason, status the HTTP status to answer with."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def _now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def library_root(state_dir, environ=None, docker=False):
    environ = os.environ if environ is None else environ
    root = (environ.get("DIYKEY_MODEL_LIBRARY") or "").strip()
    if root:
        return os.path.abspath(os.path.expanduser(root))
    return DOCKER_LIBRARY if docker else os.path.join(os.path.abspath(state_dir), "models")


def upload_max(environ=None):
    """DIYKEY_MODEL_UPLOAD_MAX in bytes; a K, M or G suffix counts in 1024s."""
    environ = os.environ if environ is None else environ
    raw = (environ.get("DIYKEY_MODEL_UPLOAD_MAX") or "").strip().upper().rstrip("B")
    match = re.fullmatch(r"(\d+)\s*([KMG]?)I?", raw)
    if not match:
        return UPLOAD_MAX_DEFAULT
    value = int(match.group(1)) << {"": 0, "K": 10, "M": 20, "G": 30}[match.group(2)]
    return value if value > 0 else UPLOAD_MAX_DEFAULT


def _writable(root, docker):
    if os.path.isdir(root):
        return os.access(root, os.W_OK | os.X_OK)
    # In Docker a missing library is not a mount: writing there would be lost on recreate.
    if docker:
        return False
    parent = os.path.dirname(root)
    while parent and not os.path.isdir(parent):
        parent = os.path.dirname(parent)
    return bool(parent) and os.access(parent, os.W_OK | os.X_OK)


def _slug(text):
    # The converter (run_job.slug) names its outputs the same way, so ids agree.
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48] or "model"


def _short_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def _files(path):
    """[(relative path, bytes)] of a file or a folder, symlinks not followed."""
    if os.path.isfile(path):
        return [(os.path.basename(path), os.path.getsize(path))]
    out = []
    for dirpath, dirnames, filenames in os.walk(path):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            try:
                st = os.lstat(full)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                out.append((os.path.relpath(full, path), st.st_size))
            if len(out) >= _WALK_MAX:
                return out
    return out


def _file_rows(files):
    return [{"path": name, "size_bytes": size} for name, size in files]


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _sha256_folder(path, files):
    """sha256 of "<sha256>  <relative path>" lines in walk order, as sha256sum prints them."""
    lines = "".join(f"{_sha256_file(os.path.join(path, name))}  {name}\n"
                    for name, _ in files if name != MANIFEST)
    return hashlib.sha256(lines.encode()).hexdigest()


def _real(path):
    return os.path.realpath(os.path.expanduser(path))


def _recommended(kind, *names):
    """Whether this is the model the project tests the kind with."""
    want = model_kinds.KINDS.get(kind, {}).get("match")
    if want is None:
        return False
    return any(want in str(n or "").lower() for n in names)


def _item(**fields):
    item = {"id": "", "name": "", "kind": None, "location": "library", "path": "",
            "entry": "", "files": [], "size_bytes": 0, "sha256": "", "source": "",
            "licence": "", "added": "", "converted_from": None, "checked": None}
    item.update(fields)
    kind = item["kind"]
    item["kind_label"] = model_kinds.KINDS[kind]["label"] if kind in model_kinds.KINDS else ""
    item["recommended"] = _recommended(kind, item["name"], os.path.basename(
        str(item["entry"]).rstrip("/")))
    return item


def _computed(path, location, kind=None, entry=None, files=None, name=None, source=""):
    """A manifest worked out from a file or folder that has no model.json."""
    files = _files(path) if files is None else files
    real = _real(path)
    return _item(
        id=f"{'builtin' if location == 'built-in' else 'local'}-"
           f"{_slug(os.path.basename(path))}-{_short_hash(real)}",
        name=name or os.path.basename(path.rstrip("/")), kind=kind, location=location,
        path=path, entry=entry if entry is not None else path, files=_file_rows(files),
        size_bytes=sum(size for _, size in files), source=source, managed=False)


def _folder_model(folder, location, source=""):
    """A computed item for a folder: a folder kind itself, or the one model file it holds."""
    kind = model_kinds.guess(folder)
    if kind:
        return _computed(folder, location, kind, source=source)
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return None
    models = [n for n in names if n.lower().endswith(".onnx")]
    if "ram_plus.onnx" in models:
        models = ["ram_plus.onnx"]
    if len(models) == 1:
        file_kind = model_kinds.guess(os.path.join(folder, models[0]))
        if file_kind:
            return _computed(folder, location, file_kind,
                             entry=os.path.join(folder, models[0]), source=source)
    return None


def _builtin_items():
    items = []
    if os.path.isdir(BUILTIN_DIR):
        names = sorted(os.listdir(BUILTIN_DIR))
        face = [model_kinds.YUNET_FILE, model_kinds.SFACE_FILE]
        if all(n in names for n in face):
            files = [(n, os.path.getsize(os.path.join(BUILTIN_DIR, n))) for n in face]
            items.append(_computed(BUILTIN_DIR, "built-in", "face-pair", files=files,
                                   name="YuNet + SFace", source="OpenCV Zoo"))
        for name in names:
            full = os.path.join(BUILTIN_DIR, name)
            if name.startswith(".") or name in face or os.path.islink(full):
                continue
            if os.path.isdir(full):
                item = _folder_model(full, "built-in", "image build")
            else:
                kind = model_kinds.guess(full)
                item = _computed(full, "built-in", kind, source="image build") if kind else None
            if item:
                items.append(item)
    cache = os.path.expanduser(LPR_CACHE)
    if os.path.isdir(cache):
        for name in sorted(os.listdir(cache)):
            full = os.path.join(cache, name)
            if os.path.isdir(full) and not os.path.islink(full):
                items.append(_computed(full, "built-in", "lpr-ocr", entry=name, name=name,
                                       source="fast-plate-ocr, cached in the image"))
    return items


def _read_manifest(folder):
    """The model.json of a library folder, with its entry made absolute; None when unusable."""
    try:
        with open(os.path.join(folder, MANIFEST), encoding="utf-8") as f:
            m = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(m, dict):
        return None
    entry = os.path.normpath(os.path.join(folder, str(m.get("entry") or ".")))
    if entry != folder and not entry.startswith(folder + os.sep):
        return None
    files = []
    for row in m.get("files") if isinstance(m.get("files"), list) else []:
        rel = row.get("path") if isinstance(row, dict) else row
        if not isinstance(rel, str):
            continue
        try:
            size = os.path.getsize(os.path.join(folder, rel))
        except OSError:
            size = 0
        files.append({"path": rel, "size_bytes": size})
    kind = m.get("kind") if m.get("kind") in model_kinds.KINDS else None
    return _item(
        id=os.path.basename(folder), name=str(m.get("name") or os.path.basename(folder)),
        kind=kind, path=folder, entry=entry, files=files,
        size_bytes=int(m.get("size_bytes") or sum(f["size_bytes"] for f in files)),
        sha256=str(m.get("sha256") or ""), source=str(m.get("source") or ""),
        licence=str(m.get("licence") or ""), added=str(m.get("added") or ""),
        converted_from=m.get("converted_from"),
        checked=m.get("checked") if isinstance(m.get("checked"), dict) else None,
        check_error=str(m.get("check_error") or ""), managed=True)


def _folder_items(root, writable):
    items = []
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return items
    for name in names:
        full = os.path.join(root, name)
        if name.startswith(".") or os.path.islink(full):
            continue
        if os.path.isdir(full):
            item = _read_manifest(full) if os.path.isfile(os.path.join(full, MANIFEST)) \
                else _folder_model(full, "library")
        else:
            kind = model_kinds.guess(full)
            if not kind and not name.lower().endswith(".onnx"):
                continue
            item = _computed(full, "library", kind)
        if item is None:
            continue
        item["root"] = root
        item["root_writable"] = writable
        items.append(item)
    return items


def _configured_items(values):
    """Models a setting names outside the library, as read-only entries.

    Bare-metal installs keep models in places such as /root/models and point the setting
    there; without this the console shows only the path basename and offers nothing to
    pick. The entry is still owned by diykey.env, so it is never deletable here.
    """
    items = []
    for key in FEATURES:
        kind = model_kinds.SETTING_KINDS.get(key)
        spec = model_kinds.KINDS.get(kind)
        if not spec:
            continue
        value = _setting_value(values, key)
        if not value or not _looks_like_path(value):
            continue
        path = os.path.abspath(os.path.expanduser(value))
        if os.path.isdir(path) and spec["entry"] in ("folder", "name"):
            item = _folder_model(path, "library", f"configured by {key}")
        elif os.path.isfile(path) and spec["entry"] in ("file", "name"):
            item = _computed(path, "library", kind, entry=path,
                             source=f"configured by {key}")
        else:
            item = None
        if item is None:
            continue
        item["configured"] = True
        if kind == "face-pair":
            item["name"] = "YuNet + SFace"
        items.append(item)
    return items


# ---- which settings name a model ----

def _values(env_file, environ):
    """(saved, running): diykey.env with the process environment filling keys it omits, and the
    process environment the core started with."""
    file_values, _ = envfile.read(env_file) if env_file else ({}, "")
    saved = {k: file_values[k] if k in file_values else environ.get(k, "") for k in _ENV_KEYS}
    running = {k: environ.get(k, "") for k in _ENV_KEYS}
    return saved, running


def saved_values(env_file, environ=None):
    """The model and server settings diykey.env holds, the environment filling the rest."""
    return _values(env_file, os.environ if environ is None else environ)[0]


def _feature_on(values, feature):
    if feature in ("face", "enhance"):
        return not env_schema.is_off(values.get("DIYKEY_FACE" if feature == "face"
                                             else "DIYKEY_FACE_ENHANCE"))
    return True


def _setting_value(values, key):
    """The model a setting names, with the loader's default where it has one."""
    raw = str(values.get(key) or "").strip()
    if env_schema.is_off(raw) and raw:
        return ""
    if raw:
        return raw
    if key == "DIYKEY_FACE_MODELS" and (_feature_on(values, "face")
                                        or _feature_on(values, "enhance")):
        return BUILTIN_DIR
    if key == "DIYKEY_LPR_OCR_MODEL" and not env_schema.is_off(values.get("DIYKEY_LPR")):
        return LPR_OCR_DEFAULT
    return ""


def _looks_like_path(value):
    return value.startswith(("/", "~", ".")) or os.sep in value


def _names(item, value):
    """Whether a setting value points at this item."""
    if not value:
        return False
    entry = str(item.get("entry") or "")
    if not os.path.isabs(entry):
        # A name: a server's model, or a plate model the loader finds in its cache.
        if value == entry:
            return True
        if item["location"] == "server":
            return False
    if not _looks_like_path(value):
        return False
    real = _real(value)
    if any(real == _real(p) for p in (entry, item.get("path")) if p and os.path.isabs(p)):
        return True
    # A file inside a library folder counts; a built-in folder holds other models too.
    folder = item.get("path")
    return bool(folder) and item["location"] != "built-in" and \
        real.startswith(_real(folder) + os.sep)


def _features(key, values):
    found = [f for f in FEATURES.get(key, []) if key != "DIYKEY_FACE_MODELS"
             or _feature_on(values, f)]
    # A folder diykey.env names explicitly counts even while both face features are off.
    return found or FEATURES.get(key, [])[:1]


def _usage(items, saved, running, pending, core_modules):
    """Fill used_by and used_in on each item."""
    pending = pending or {}
    for item in items:
        rows = {}
        keys = model_kinds.KINDS[item["kind"]]["settings"] if item["kind"] else list(FEATURES)
        for key in keys:
            sources = (("saved", saved), ("running", running))
            for source, values in sources:
                if _names(item, _setting_value(values, key)):
                    for feature in _features(key, values):
                        if source == "running" and core_modules.get(feature) is False:
                            continue
                        rows.setdefault((feature, key), set()).add(source)
            if key in pending:
                after = dict(saved, **{key: pending[key] if pending[key] is not None else ""})
                if _names(item, _setting_value(after, key)):
                    for feature in _features(key, after):
                        rows.setdefault((feature, key), set()).add("pending")
        item["used_in"] = [{"feature": f, "key": k, "saved": "saved" in s,
                            "running": "running" in s, "pending": "pending" in s}
                           for (f, k), s in sorted(rows.items())]
        item["used_by"] = sorted({f for f, _ in rows})
        item["server_may_use"] = _server_may_use(item, saved, running, pending)


def _server_may_use(item, saved, running, pending):
    """The feature whose model server may be loading this folder, or "". A server names its
    models freely and mounts them itself, so the key can't tell which folder it serves."""
    if item["location"] != "library" or item["kind"] not in SERVERS:
        return ""
    url_key = SERVERS[item["kind"]][0]
    urls = (saved.get(url_key), running.get(url_key), pending.get(url_key))
    return item["kind"] if any(str(u or "").strip() for u in urls) else ""


def _why_not(item):
    if item.get("configured"):
        return "Set in diykey.env"
    if item["location"] == "built-in":
        return "Part of the image"
    if item["location"] == "server":
        return f"Remove it on the server ({item.get('host') or 'the model server'})"
    if not item.get("root_writable"):
        return "The library folder is read-only"
    if item["used_in"]:
        names = [env_schema.MODULE_BY_ID[f]["name"] if f in env_schema.MODULE_BY_ID else f
                 for f in item["used_by"]]
        where = []
        for flag, text in (("saved", "diykey.env"), ("pending", "unsaved changes"),
                           ("running", "the running key")):
            if any(row[flag] for row in item["used_in"]):
                where.append(text)
        return f"In use by {', '.join(names)} ({', '.join(where)})"
    if item["server_may_use"]:
        name = env_schema.MODULE_BY_ID[item["server_may_use"]]["name"]
        return (f"The model server for {name} may be loading it, and the key can't see that. "
                f"Delete it on the host once no server uses it")
    return ""


# ---- model servers ----

def models_url(url):
    """<server>/v1/models for a chat or transcription URL: the path up to its version segment
    (OVMS serves /v3), else /v1."""
    parts = urlparse.urlsplit(url)
    segments = [s for s in parts.path.split("/") if s]
    base = "/v1"
    for i, segment in enumerate(segments):
        if re.fullmatch(r"v\d+", segment):
            base = "/" + "/".join(segments[:i + 1])
            break
    return urlparse.urlunsplit((parts.scheme, parts.netloc, base + "/models", "", ""))


class _NoRedirect(urlrequest.HTTPRedirectHandler):
    # A redirect would carry the bearer token to wherever the server points.
    def redirect_request(self, *args, **kwargs):
        return None


def _fetch_models(url, api_key):
    """(model ids, error) from an OpenAI-compatible /v1/models."""
    req = urlrequest.Request(url, headers={"Accept": "application/json"})
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    opener = urlrequest.build_opener(_NoRedirect)
    try:
        with opener.open(req, timeout=SERVER_TIMEOUT_S) as resp:
            raw = resp.read(1 << 20)
    except urlerror.HTTPError as e:
        return [], f"HTTP {e.code}"
    except urlerror.URLError as e:
        return [], str(getattr(e, "reason", e))[:120]
    except (OSError, ValueError) as e:
        return [], str(e)[:120] or type(e).__name__
    try:
        data = json.loads(raw)
    except ValueError:
        return [], "the answer is not JSON"
    rows = data.get("data") if isinstance(data, dict) else None
    if rows is None and isinstance(data, dict):
        rows = data.get("models")
    if not isinstance(rows, list):
        return [], "no model list in the answer"
    ids = []
    for row in rows:
        if isinstance(row, dict):
            name = row.get("id") or row.get("name") or row.get("model")
        else:
            name = row
        if isinstance(name, str) and name and name not in ids:
            ids.append(name)
    return ids, ""


def servers(values, clock=time.monotonic, fetch=None):
    """{"vlm": {"url", "models", "error"}, "stt": {...}} from each server's model list, asked
    at most every SERVER_TTL_S per URL and key, all servers at once."""
    fetch = fetch or _fetch_models
    out, wanted = {}, {}
    now = clock()
    for kind, (url_key, api_key) in SERVERS.items():
        url = str(values.get(url_key) or "").strip()
        if not url.lower().startswith(("http://", "https://")):
            out[kind] = {"url": "", "models": [], "error": f"{url_key} is not set"}
            continue
        target = models_url(url)
        key = (target, hashlib.sha256(str(values.get(api_key) or "").encode()).hexdigest())
        with _server_lock:
            hit = _server_cache.get(key)
        if hit and now - hit[0] < SERVER_TTL_S:
            out[kind] = {"url": target, "models": list(hit[1]), "error": hit[2]}
        else:
            wanted[kind] = (key, target, str(values.get(api_key) or ""))
    results = {}

    def ask(kind, target, token):
        results[kind] = fetch(target, token)

    threads = [threading.Thread(target=ask, args=(kind, target, token), daemon=True)
               for kind, (_, target, token) in wanted.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join(SERVER_TIMEOUT_S + 1)
    for kind, (key, target, _) in wanted.items():
        models, error = results.get(kind, ([], "no answer"))
        with _server_lock:
            _server_cache[key] = (now, list(models), error)
        out[kind] = {"url": target, "models": list(models), "error": error}
    return out


def _server_items(server_rows):
    items = []
    for kind, row in server_rows.items():
        host = urlparse.urlsplit(row["url"]).netloc if row.get("url") else ""
        for name in row.get("models") or []:
            items.append(_item(
                id=f"server-{kind}-{_slug(name)}-{_short_hash(host + '/' + name)}", name=name,
                kind=kind, location="server", path="", entry=name, host=host,
                source=row["url"], managed=False))
    return items


# ---- listing ----

def _scan(root, writable):
    items = _builtin_items()
    seen = {_real(root)}
    items += _folder_items(root, writable)
    for extra in EXTRA_DIRS:
        if os.path.isdir(extra) and _real(extra) not in seen:
            seen.add(_real(extra))
            items += _folder_items(extra, os.access(extra, os.W_OK | os.X_OK))
    return items


def _items(state_dir, env_file, environ, runtime, docker, pending, server_rows):
    """(library root, writable, items with used_by, deletable and why_not)."""
    root = library_root(state_dir, environ, docker)
    writable = _writable(root, docker)
    saved, running = _values(env_file, environ)
    items = _scan(root, writable)
    seen = {(_real(path), item.get("kind")) for item in items
            for path in (item.get("path"), item.get("entry"))
            if path and os.path.isabs(path)}
    folder_entries = {(_real(item["path"]), item.get("kind")) for item in items
                      if item.get("path") and item.get("entry")
                      and _real(item["entry"]) == _real(item["path"])}
    for item in _configured_items(saved):
        paths = {_real(path) for path in (item.get("path"), item.get("entry"))
                 if path and os.path.isabs(path)}
        if any((path, item["kind"]) in seen for path in paths):
            continue
        # A setting may name the entry file inside a folder-entry model that is already listed.
        # A manifest folder whose entry is one of several files does not cover its siblings.
        parent = next((os.path.dirname(path) for path in paths if os.path.isfile(path)), "")
        if parent and (parent, item["kind"]) in folder_entries:
            continue
        seen.update((path, item["kind"]) for path in paths)
        items.append(item)
    items += _server_items(server_rows)
    core_modules = runtime.get("modules") if isinstance(runtime, dict) else None
    _usage(items, saved, running, pending,
           core_modules if isinstance(core_modules, dict) else {})
    for item in items:
        item["why_not"] = _why_not(item)
        item["deletable"] = not item["why_not"]
    return root, writable, items, saved


def listing(state_dir, env_file, environ=None, runtime=None, docker=False, pending=None,
            with_servers=True):
    """The `models` object of /api/status and GET /api/models."""
    environ = os.environ if environ is None else environ
    server_rows = servers(saved_values(env_file, environ)) if with_servers else {}
    root, writable, items, _ = _items(state_dir, env_file, environ, runtime, docker, pending,
                                      server_rows)
    for item in items:
        if item.get("managed") and item["checked"] is None and not item.get("check_error"):
            item["check_state"] = "pending"
            _recheck_later(item)
    try:
        free = shutil.disk_usage(root if os.path.isdir(root) else os.path.dirname(root)).free
    except OSError:
        free = 0
    loaded = runtime.get("models") if isinstance(runtime, dict) else None
    return {
        "library": {"path": root, "exists": os.path.isdir(root), "writable": writable,
                    "free_bytes": free, "upload_max": upload_max(environ),
                    "used_bytes": sum(i["size_bytes"] for i in items
                                      if i.get("root") == root)},
        "items": [_public(i) for i in items],
        "servers": server_rows,
        "settings": dict(model_kinds.SETTING_KINDS),
        "kinds": {k: {"label": v["label"], "settings": v["settings"],
                      "recommended": v["recommended"], "expects": v["expects"],
                      "uploads": v["uploads"]} for k, v in model_kinds.KINDS.items()},
        "loaded": loaded if isinstance(loaded, list) else [],
    }


def _public(item):
    return {k: v for k, v in item.items() if k not in ("root", "root_writable", "managed")}


def status(state_dir, target, environ=None, runtime=None):
    """listing() for /api/status; an error object instead of an exception."""
    try:
        return listing(state_dir, target.get("env_file"), environ, runtime,
                       docker=target.get("kind") == "docker")
    except Exception as e:  # noqa: BLE001 - the rest of the status must still render
        log.exception("model listing failed")
        return {"library": {}, "items": [], "servers": {}, "error": str(e)[:200],
                "settings": dict(model_kinds.SETTING_KINDS), "loaded": []}


def _recheck_later(item):
    """Check a manifest written without a check (a conversion) once, in the background, and
    save the result in its model.json."""
    folder = item["path"]
    with _recheck_lock:
        if folder in _recheck_busy or not item.get("root_writable") or not item["kind"]:
            return
        _recheck_busy.add(folder)

    def run():
        try:
            try:
                result = {"checked": model_kinds.check_isolated(item["kind"], item["entry"])}
            except model_kinds.CheckError as e:
                result = {"check_error": str(e)}
            path = os.path.join(folder, MANIFEST)
            with open(path, encoding="utf-8") as f:
                manifest = json.load(f)
            manifest.update(result)
            _write_json(path, manifest)
        except (OSError, ValueError) as e:
            log.warning("model check for %s not saved: %s", folder, e)
        finally:
            with _recheck_lock:
                _recheck_busy.discard(folder)

    threading.Thread(target=run, daemon=True, name="model-recheck").start()


def _write_json(path, obj):
    tmp = f"{path}.{secrets.token_hex(4)}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


# ---- delete ----

def delete(state_dir, env_file, model_id, environ=None, runtime=None, docker=False,
           pending=None):
    """Remove one library model; {"ok": True, "freed_bytes": N} or ModelError."""
    if not isinstance(model_id, str) or not model_id:
        raise ModelError("id is required")
    if pending is not None and not isinstance(pending, dict):
        raise ModelError("pending must be an object of setting values")
    if model_id.startswith("server-"):
        raise ModelError("Remove it on the server: the key only lists what the server serves",
                         409)
    environ = os.environ if environ is None else environ
    _, _, items, _ = _items(state_dir, env_file, environ, runtime, docker, pending, {})
    item = next((i for i in items if i["id"] == model_id), None)
    if item is None:
        raise ModelError("no such model", 404)
    if item["why_not"]:
        raise ModelError(item["why_not"], 409)
    target = item["path"]
    parent = _real(item.get("root") or "")
    # Only a direct child of a scanned folder, never a path a manifest or request names.
    if os.path.islink(target) or not parent or \
            os.path.dirname(os.path.realpath(target)) != parent:
        raise ModelError("refusing to delete outside the library folder", 409)
    freed = sum(size for _, size in _files(target))
    trash = os.path.join(os.path.dirname(target), f".trash-{secrets.token_hex(6)}")
    try:
        os.rename(target, trash)
    except OSError as e:
        raise ModelError(f"cannot delete: {e.strerror or e}", 409)
    try:
        if os.path.isdir(trash):
            shutil.rmtree(trash)
        else:
            os.remove(trash)
    except OSError as e:
        log.warning("model %s moved aside but not fully removed: %s", model_id, e)
    log.info("model library: deleted %s (%d bytes)", model_id, freed)
    return {"ok": True, "freed_bytes": freed}


# ---- upload ----

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def safe_name(name):
    """A file name from the client, reduced to one harmless path component."""
    base = os.path.basename(str(name or "").replace("\\", "/"))
    base = _SAFE_NAME.sub("_", base).lstrip(".")[:128]
    return base or "model.onnx"


def _zip_member(name):
    """The relative parts of a zip entry, or ModelError for an unsafe name."""
    clean = name.replace("\\", "/")
    if "\x00" in clean or clean.startswith("/") or re.match(r"^[A-Za-z]:", clean):
        raise ModelError(f"the zip holds an absolute path: {name[:80]}")
    parts = [p for p in clean.split("/") if p not in ("", ".")]
    if ".." in parts:
        raise ModelError(f"the zip holds a path outside its folder: {name[:80]}")
    return parts


def unzip(path, dest, limit, free_bytes=None):
    """Unpack a zip into dest, refusing absolute paths, "..", links and special files, more
    than ZIP_MAX_ENTRIES entries and more than `limit` bytes unpacked (counted as written, so a
    lying header doesn't help). macOS's __MACOSX and .DS_Store entries are skipped. With
    `free_bytes`, a zip whose entries declare more than that is refused before anything is
    written; no entry may write past its declared size, so that total bounds the unpacked size."""
    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as e:
        raise ModelError(f"not a usable zip file: {e}")
    with archive:
        infos = archive.infolist()
        if len(infos) > ZIP_MAX_ENTRIES:
            raise ModelError(f"the zip holds {len(infos)} entries; at most {ZIP_MAX_ENTRIES}")
        plan, declared = [], 0
        for info in infos:
            parts = _zip_member(info.filename)
            mode = info.external_attr >> 16
            kind = stat.S_IFMT(mode)
            if kind == stat.S_IFLNK:
                raise ModelError(f"the zip holds a symbolic link: {info.filename[:80]}")
            if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ModelError(f"the zip holds a special file: {info.filename[:80]}")
            if info.flag_bits & 0x1:
                raise ModelError("the zip is encrypted")
            if not parts or parts[0] == "__MACOSX" or parts[-1] == ".DS_Store":
                continue
            declared += info.file_size
            if declared > limit:
                raise ModelError(f"the zip unpacks to more than {limit} bytes")
            plan.append((info, parts))
        if free_bytes is not None and declared > free_bytes:
            raise ModelError("not enough free space to unpack the zip", 507)
        written = 0
        root = os.path.realpath(dest)
        for info, parts in plan:
            target = os.path.join(dest, *parts)
            if not os.path.realpath(target).startswith(root + os.sep):
                raise ModelError(f"the zip holds a path outside its folder: "
                                 f"{info.filename[:80]}")
            if info.is_dir():
                os.makedirs(target, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            try:
                fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                             | getattr(os, "O_NOFOLLOW", 0), 0o644)
            except FileExistsError:
                raise ModelError(f"the zip holds {info.filename[:80]} twice")
            with os.fdopen(fd, "wb") as out, archive.open(info) as src:
                size = 0
                for block in iter(lambda: src.read(_CHUNK), b""):
                    size += len(block)
                    written += len(block)
                    if size > info.file_size or written > limit:
                        raise ModelError(f"the zip unpacks to more than {limit} bytes")
                    out.write(block)


def _single_top(folder):
    """The one folder a zip of a folder unpacks to, else the folder itself."""
    names = [n for n in os.listdir(folder) if not n.startswith(".")]
    if len(names) == 1 and os.path.isdir(os.path.join(folder, names[0])):
        return os.path.join(folder, names[0])
    return folder


def _make_readable(path):
    """Models are not secrets, and a model server may run as another user."""
    for dirpath, dirnames, filenames in os.walk(path):
        os.chmod(dirpath, 0o755)
        for name in filenames:
            full = os.path.join(dirpath, name)
            if not os.path.islink(full):
                os.chmod(full, 0o644)


def upload(stream, length, kind, name, state_dir, environ=None, docker=False):
    """Read `length` bytes of `stream` into the library as one model and return its manifest.

    The body goes to a temporary folder inside the library (so the final rename stays on one
    filesystem), a .zip is unpacked, model_kinds checks it in a child process, and only a
    passing model is renamed into <root>/<id>/ with its model.json."""
    environ = os.environ if environ is None else environ
    limit = upload_max(environ)
    kind = (kind or "").strip()
    if kind in ("", "auto"):
        kind = ""
    elif kind not in model_kinds.KINDS:
        raise ModelError(f"unknown model kind {kind!r}")
    if not isinstance(length, int) or length <= 0:
        raise ModelError("Content-Length is required", 411)
    if length > limit:
        raise ModelError(f"the file is larger than the upload limit ({limit} bytes, "
                         "DIYKEY_MODEL_UPLOAD_MAX)", 413)
    root = library_root(state_dir, environ, docker)
    if not _writable(root, docker):
        raise ModelError("The library folder is read-only" + (
            f": mount a writable volume at {root}" if docker else ""), 409)
    os.makedirs(root, exist_ok=True)
    if shutil.disk_usage(root).free < length:
        raise ModelError("not enough free space in the library folder", 507)
    if not _upload_lock.acquire(blocking=False):
        raise ModelError("another upload is running; try again when it is done", 409)
    staging = None
    try:
        staging = os.path.join(root, f".upload-{secrets.token_hex(8)}")
        os.mkdir(staging, 0o700)
        filename = safe_name(name)
        part = os.path.join(staging, "upload.part")
        digest = hashlib.sha256()
        remaining = length
        with open(part, "wb") as f:
            while remaining:
                block = stream.read(min(_CHUNK, remaining))
                if not block:
                    raise ModelError("the upload ended early")
                digest.update(block)
                f.write(block)
                remaining -= len(block)
        content = os.path.join(staging, "model")
        os.mkdir(content)
        is_zip = filename.lower().endswith(".zip")
        if is_zip:
            unzip(part, content, limit, free_bytes=shutil.disk_usage(root).free)
            os.remove(part)
            content = _single_top(content)
            display = filename[:-4] or "model"
        else:
            os.rename(part, os.path.join(content, filename))
            display = filename
        if not os.listdir(content):
            raise ModelError("the upload holds no files")
        if not kind:
            kind = model_kinds.guess(content) or (
                model_kinds.guess(os.path.join(content, filename)) if not is_zip else None)
            if not kind:
                raise ModelError("pick the model kind: it can't be told from the file names")
        try:
            entry = model_kinds.entry_for(kind, content)
            checked = model_kinds.check_isolated(kind, entry)
        except model_kinds.CheckError as e:
            raise ModelError(str(e), 422)
        files = [(n, size) for n, size in _files(content) if n != MANIFEST]
        # As the converter does: a file model is named and hashed by its entry file, a
        # folder model by its file listing.
        if os.path.isdir(entry):
            sha = _sha256_folder(content, files)
            stem = display
        else:
            display = os.path.basename(entry)
            sha = digest.hexdigest() if not is_zip else _sha256_file(entry)
            stem = os.path.splitext(display)[0]
        model_id = f"{_slug(stem)}-{sha[:8]}"
        dest = os.path.join(root, model_id)
        if os.path.exists(dest):
            existing = _read_manifest(dest)
            if existing and existing["sha256"] == sha:
                return dict(_public(existing), ok=True, existing=True)
            raise ModelError(f"a different model already has the id {model_id}", 409)
        manifest = {
            "id": model_id, "name": display, "kind": kind,
            "files": [name for name, _ in files],
            "entry": os.path.relpath(entry, content),
            "size_bytes": sum(size for _, size in files), "sha256": sha, "source": "upload",
            "licence": "", "added": _now_iso(), "converted_from": None, "checked": checked,
        }
        _make_readable(content)
        _write_json(os.path.join(content, MANIFEST), manifest)
        os.rename(content, dest)
        log.info("model library: added %s (%s, %d bytes)", model_id, kind,
                 manifest["size_bytes"])
        item = _read_manifest(dest)
        return dict(_public(item), ok=True)
    finally:
        _upload_lock.release()
        if staging and os.path.isdir(staging):
            shutil.rmtree(staging, ignore_errors=True)
