# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which AI service may see which cameras: <state>/cloud.json, written by the web console and read
by the key on every request.

Kept out of diykey.env so a change needs no restart and the API keys never reach the container's
environment. Pictures leave the house only for a camera the user allowed for that service:
`cameras` is per service, so switching services never carries a permission over."""
import json
import os
import re
import tempfile
import threading
from urllib import parse as urlparse

from diykey.core import urls

FILE_NAME = "cloud.json"
SERVICES = ("claude", "chatgpt", "other")
COMPANY = {"claude": "Anthropic", "chatgpt": "OpenAI"}
DAILY_MAX = 500
DAILY_LIMIT = 100000
_FIELDS = {"claude": ("model", "api_key", "cameras"), "chatgpt": ("model", "api_key", "cameras"),
           "other": ("model", "api_key", "cameras", "url")}
_CAMERA = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
_lock = threading.Lock()


def write_private(path, data):
    """Replace a JSON file that may hold secrets: owner-only, never half written."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".cloud-")  # created 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def load(state_dir):
    """The whole config with every field present. A damaged file reads as "nothing allowed"."""
    raw = read_json(os.path.join(state_dir, FILE_NAME)) if state_dir else {}
    service = raw.get("service")
    limit = raw.get("daily_max")
    out = {"service": service if service in SERVICES else "",
           "daily_max": limit if type(limit) is int and 0 < limit <= DAILY_LIMIT else DAILY_MAX}
    for name, fields in _FIELDS.items():
        row = raw.get(name) if isinstance(raw.get(name), dict) else {}
        out[name] = {f: row[f] if isinstance(row.get(f), str) else "" for f in fields
                     if f != "cameras"}
        cameras = row.get("cameras") if isinstance(row.get("cameras"), list) else []
        out[name]["cameras"] = [c for c in cameras if isinstance(c, str) and _CAMERA.match(c)]
    return out


def service_for(config, camera):
    """The service that may see this camera, or "". No camera id means no permission."""
    name = config["service"]
    return name if name and camera and camera in config[name]["cameras"] else ""


# Query parameters that carry a credential; such a URL would leak it into the status page and logs.
_SECRET_PARAM = re.compile(r"key|token|secret|passw(or)?d|pwd|auth|sig(nature)?|credential", re.I)


def chat_url(url):
    """The chat-completions URL for an address a person typed. ValueError says what is wrong."""
    parts = urlparse.urlsplit(str(url or "").strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("the address must start with https://")
    if urls.has_userinfo(parts):
        raise ValueError("put the key in the API key field, not in the address")
    if any(_SECRET_PARAM.search(name) for name, _ in urlparse.parse_qsl(parts.query, keep_blank_values=True)):
        raise ValueError("put the key in the API key field, not in the address")
    if parts.scheme == "http" and not urls.home_host(parts.hostname):
        raise ValueError("pictures only go to an internet service over https://")
    path = parts.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path = (path or "/v1") + "/chat/completions"
    return urlparse.urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))


def _without_query(url):
    parts = urlparse.urlsplit(url or "")
    return urlparse.urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _clean(name, field, value):
    if field == "cameras":
        if not isinstance(value, list) or len(value) > 500 or \
                not all(isinstance(c, str) and _CAMERA.match(c) for c in value):
            raise ValueError("cameras must be a list of camera ids")
        return sorted(set(value))
    if not isinstance(value, str) or len(value) > 2000 or not value.isprintable():
        raise ValueError(f"{field} must be text")
    value = value.strip()
    if field == "url" and value:
        chat_url(value)
    if field == "api_key" and not value.isascii():
        raise ValueError("that doesn't look like an API key")
    return value


def update(state_dir, changes):
    """Merge the console's changes; ValueError names a bad one and nothing is written."""
    if not isinstance(changes, dict):
        raise ValueError("settings must be an object")
    with _lock:
        config = load(state_dir)
        for key, value in changes.items():
            if key == "service":
                if value not in ("",) + SERVICES:
                    raise ValueError("unknown service")
                config["service"] = value
            elif key == "daily_max":
                if type(value) is not int or not 0 < value <= DAILY_LIMIT:
                    raise ValueError(f"the daily limit is 1 to {DAILY_LIMIT}")
                config["daily_max"] = value
            elif key in _FIELDS and isinstance(value, dict):
                for field, new in value.items():
                    if field not in _FIELDS[key]:
                        raise ValueError(f"unknown setting {field}")
                    new = _clean(key, field, new)
                    if field == "url" and new and new == _without_query(config[key]["url"]):
                        # The page shows the address without its query (public()); sent back
                        # unchanged, it is the same address.
                        new = config[key]["url"]
                    if key == "other" and field == "url" and new != config[key]["url"]:
                        # A new address is another company: permission and key don't follow.
                        config[key].update(cameras=value.get("cameras") and _clean(
                            key, "cameras", value["cameras"]) or [],
                            api_key=_clean(key, "api_key", value.get("api_key", "")))
                    config[key][field] = new
            else:
                raise ValueError(f"unknown setting {key}")
        write_private(os.path.join(state_dir, FILE_NAME), config)
    return config


def public(config):
    """For the page: everything but the keys."""
    out = {"service": config["service"], "daily_max": config["daily_max"]}
    for name in SERVICES:
        row = dict(config[name])
        row["key_set"] = bool(row.pop("api_key"))
        row["company"] = COMPANY.get(name) or urlparse.urlsplit(row["url"]).hostname or ""
        if "url" in row:
            # The page shows the address; a query string may still hold something private.
            row["url"] = _without_query(row["url"])
        out[name] = row
    return out
