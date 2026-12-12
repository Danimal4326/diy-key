# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cameras for the web console's pickers. Protect sends this key camera ids and never a name, so
the list comes from recent tasks and the names from the user (<state>/cameras.json)."""
import json
import os
import re
import threading

from diykey.host import activity
from diykey.ai.cloud import consent

FILE_NAME = "cameras.json"
SETTINGS = ("DIYKEY_PACKAGE_CAMERAS", "DIYKEY_STT_CAMERAS")
NAME_MAX = 60
_ID = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
_lock = threading.Lock()


def names(state_dir):
    try:
        with open(os.path.join(state_dir, FILE_NAME), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if _ID.match(k) and isinstance(v, str) and v}


def rename(state_dir, camera_id, name):
    """Name a camera; an empty name forgets it. ValueError says what is wrong."""
    if not isinstance(camera_id, str) or not _ID.match(camera_id):
        raise ValueError("not a camera id")
    if not isinstance(name, str):
        raise ValueError("name must be text")
    name = " ".join(name.split())
    if len(name) > NAME_MAX or not name.isprintable():
        raise ValueError(f"a name has at most {NAME_MAX} printable characters")
    with _lock:
        known = names(state_dir)
        known.pop(camera_id, None)
        if name:
            known[camera_id] = name
        path = os.path.join(state_dir, FILE_NAME)
        tmp = f"{path}.{os.getpid()}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(known, f, indent=1, sort_keys=True)
        os.replace(tmp, path)


def listing(state_dir, values):
    """[{"id", "name", "last_seen"}]: named first, then the ones seen last."""
    known = names(state_dir)
    seen = {}
    for event in activity.read_events(state_dir):
        camera = str(event.get("camera") or "")
        if _ID.match(camera):
            seen[camera] = max(seen.get(camera, ""), str(event.get("at") or ""))
    chosen = {c.strip() for key in SETTINGS for c in str(values.get(key) or "").split(",")}
    cloud = consent.load(state_dir)
    chosen |= {c for name in consent.SERVICES for c in cloud[name]["cameras"]}
    ids = set(known) | set(seen) | {c for c in chosen if _ID.match(c)}
    rows = [{"id": i, "name": known.get(i, ""), "last_seen": seen.get(i, "")} for i in ids]
    rows.sort(key=lambda r: r["id"])
    rows.sort(key=lambda r: r["last_seen"], reverse=True)
    rows.sort(key=lambda r: (not r["name"], r["name"].lower()))
    return rows
