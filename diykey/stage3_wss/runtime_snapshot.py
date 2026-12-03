# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Write the cross-process runtime snapshot for the orchestrator reporter.

The ucp4 stage owns the task counters and connection state; the reporter is a
separate process and can only see files. This module owns the shape both sides
agree on and the atomic 0600 write.
"""
import os
from datetime import datetime, timezone

from core import config


def build(*, connected, console_host, ai_mode, queues, models, now=None):
    """Build one snapshot. Missing values become neutral, never invented counts."""
    now = now or datetime.now(timezone.utc)
    return {
        "written_at": now.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "connected": bool(connected),
        "console_host": console_host or "",
        "ai_mode": ai_mode or "",
        "queues": queues or {},
        "models": sorted(models or []),
    }


def write(state_dir, **kwargs):
    """Atomically write runtime.json and return its path."""
    path = os.path.join(state_dir, "runtime.json")
    config.atomic_write_json(path, build(**kwargs))
    return path
