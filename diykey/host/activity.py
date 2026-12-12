# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Bounded task activity log shared by the ucp4 stage and the local web UI.

The ucp4 process knows when a Protect task starts and finishes; the web UI is a
different process, so it can only read a file. This module owns that file: one
JSON object per line, newest last, trimmed to a fixed size while the producer
holds a lock. Counters and per-stage averages are computed at read time so a
restart never leaves a stale total behind.
"""
import json
import os
import threading
from datetime import datetime, timezone

FILE_NAME = "activity.jsonl"
MAX_BYTES = 512 * 1024
KEEP_LINES = 600
COUNTER_WINDOW_S = 24 * 3600

# Protect action names and the counter/feed label each one contributes to.
CAPABILITY = {
    "recognizeKeyFrames": "tags",
    "summary": "describe",
    "generateDescription": "describe",
    "describe": "describe",
    "enhanceImage": "faces",
    "enhanceImageGroup": "faces",
    "speechToText": "speech",
    "NL_PARSE": "search",
    "segment-video": "search",
    "generateEmbeddings": "search",
}

_lock = threading.Lock()


def _now():
    return datetime.now(timezone.utc)


def _path(state_dir):
    return os.path.join(state_dir, FILE_NAME)


def capability(kind):
    return CAPABILITY.get(kind, "other")


def record(state_dir, kind, *, ok=True, wait_ms=None, total_ms=None, camera="",
           detail="", stages=None, capability_name=None, at=None):
    """Append one event. Never raises: the AI path must not fail because its log did."""
    if not state_dir:
        return
    event = {
        "at": (at or _now()).astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "kind": str(kind),
        "cap": capability_name or capability(kind),
        "ok": bool(ok),
    }
    for name, value in (("camera", camera), ("detail", detail)):
        if value:
            event[name] = str(value)[:300]
    for name, value in (("wait_ms", wait_ms), ("total_ms", total_ms)):
        if value is not None:
            try:
                event[name] = round(float(value), 1)
            except (TypeError, ValueError):
                pass
    if stages:
        clean = {}
        for name, value in stages.items():
            try:
                clean[str(name)] = round(float(value), 1)
            except (TypeError, ValueError):
                continue
        if clean:
            event["stages"] = clean
    line = json.dumps(event, separators=(",", ":")) + "\n"
    try:
        os.makedirs(state_dir, exist_ok=True)
        with _lock:
            path = _path(state_dir)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(line)
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
            if os.path.getsize(path) > MAX_BYTES:
                _trim(path)
    except OSError:
        return


def _trim(path):
    """Keep the newest KEEP_LINES; caller holds _lock. Atomic replace."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()[-KEEP_LINES:]
        tmp = f"{path}.{os.getpid()}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.writelines(lines)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except OSError:
        pass


def read_events(state_dir):
    events = []
    try:
        with open(_path(state_dir), encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict) and event.get("at"):
                    events.append(event)
    except OSError:
        return []
    return events


def _parse_at(value):
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def read(state_dir, limit=40, now=None):
    """Return (newest-first events, counters, stage averages) for the web UI."""
    now = now or _now()
    events = read_events(state_dir)
    counters = {}
    stages = {}
    for event in events:
        at = _parse_at(event.get("at"))
        if at is None or (now - at).total_seconds() > COUNTER_WINDOW_S:
            continue
        cap = event.get("cap") or "other"
        row = counters.setdefault(cap, {"ok": 0, "failed": 0})
        row["ok" if event.get("ok") else "failed"] += 1
        for name, value in (event.get("stages") or {}).items():
            try:
                bucket = stages.setdefault(name, [0.0, 0])
                bucket[0] += float(value)
                bucket[1] += 1
            except (TypeError, ValueError):
                continue
    averages = {name: round(total / count, 1) for name, (total, count) in stages.items()
                if count}
    try:
        limit = max(1, min(int(limit), 200))
    except (TypeError, ValueError):
        limit = 40
    return events[-limit:][::-1], counters, averages


def find(state_dir, caps=(), kinds=(), failed=False, limit=40):
    """Newest-first events whose cap or kind is listed (any, when neither is), and with
    `failed` only failed ones. The status carries only the newest few, so the console's
    filters ask here to search the whole file."""
    caps, kinds = set(caps or ()), set(kinds or ())
    try:
        limit = max(1, min(int(limit), 200))
    except (TypeError, ValueError):
        limit = 40
    out = []
    for event in reversed(read_events(state_dir)):
        if (caps or kinds) and event.get("cap") not in caps and event.get("kind") not in kinds:
            continue
        if failed and event.get("ok") is not False:
            continue
        out.append(event)
        if len(out) >= limit:
            break
    return out


def clear(state_dir):
    try:
        os.remove(_path(state_dir))
    except FileNotFoundError:
        pass
    except OSError:
        return
