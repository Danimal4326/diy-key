# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Write the cross-process runtime snapshot for the orchestrator reporter and the web UI.

The ucp4 stage owns the task counters and connection state; the reporter and the web UI
are separate processes and can only see files. This module owns the shape all sides
agree on and the atomic 0600 write.
"""
import os
import threading
from collections import deque
from datetime import datetime, timezone

from diykey.core import config

# Optional sections the web UI reads; the reporter ignores them. Left out when None, so an
# older reader sees the same keys as before.
OPTIONAL = ("started_at", "search_socket", "workers", "fast_lane", "process_mb",
            "feature_flags", "protect_settings", "modules", "warmup", "stages", "search_db")


def iso(ts=None):
    """UTC ISO 8601 with a Z, from an epoch timestamp (now when None)."""
    when = datetime.now(timezone.utc) if ts is None else datetime.fromtimestamp(ts, timezone.utc)
    return when.isoformat().replace("+00:00", "Z")


def build(*, connected, console_host, ai_mode, queues, models, now=None, **extra):
    """Build one snapshot. Missing values become neutral, never invented counts."""
    unknown = set(extra) - set(OPTIONAL)
    if unknown:
        raise TypeError(f"unknown snapshot fields: {sorted(unknown)}")
    now = now or datetime.now(timezone.utc)
    snap = {
        "written_at": now.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "connected": bool(connected),
        "console_host": console_host or "",
        "ai_mode": ai_mode or "",
        "queues": queues or {},
        "models": sorted(models or []),
    }
    snap.update({k: v for k, v in extra.items() if v is not None})
    return snap


def write(state_dir, **kwargs):
    """Atomically write runtime.json and return its path."""
    path = os.path.join(state_dir, "runtime.json")
    config.atomic_write_json(path, build(**kwargs))
    return path


class StageWindow:
    """Stage times of the last `size` tasks of one kind: the web UI shows the last task
    next to the window's average. A stage a task skipped is left out of its average."""

    def __init__(self, kind, size=20):
        self.kind = kind
        self._tasks = deque(maxlen=size)
        self._lock = threading.Lock()

    def add(self, stages, wait_ms, total_ms, at=None):
        row = {"stages": {k: float(v) for k, v in (stages or {}).items()},
               "wait": float(wait_ms or 0), "total": float(total_ms or 0),
               "at": at if at is not None else iso()}
        with self._lock:
            self._tasks.append(row)

    def summary(self):
        """{"kind", "window", "count", "at", "rows": [{name, last_ms, avg_ms}], "wait_ms",
        "total_ms"}, or None before the first task."""
        with self._lock:
            tasks = list(self._tasks)
        if not tasks:
            return None
        last = tasks[-1]
        names = list(last["stages"])
        for task in tasks:
            names += [n for n in task["stages"] if n not in names]

        def avg(values):
            return round(sum(values) / len(values)) if values else None

        rows = []
        for name in names:
            seen = [t["stages"][name] for t in tasks if name in t["stages"]]
            value = last["stages"].get(name)
            rows.append({"name": name,
                         "last_ms": None if value is None else round(value),
                         "avg_ms": avg(seen)})
        return {
            "kind": self.kind, "window": self._tasks.maxlen, "count": len(tasks),
            "at": last["at"], "rows": rows,
            "wait_ms": {"last": round(last["wait"]), "avg": avg([t["wait"] for t in tasks])},
            "total_ms": {"last": round(last["total"]), "avg": avg([t["total"] for t in tasks])},
        }


# A snapshot older than this means the key core has stopped writing it.
RUNTIME_MAX_AGE_S = 30


def runtime_age(runtime, now):
    """Age of the snapshot in seconds, or None when it cannot be parsed."""
    if not runtime:
        return None
    raw = runtime.get("written_at")
    if not isinstance(raw, str):
        return None
    try:
        written = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if written.tzinfo is None:
        written = written.replace(tzinfo=timezone.utc)
    age = (now.astimezone(timezone.utc) - written.astimezone(timezone.utc)).total_seconds()
    return max(0.0, age)
