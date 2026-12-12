# SPDX-License-Identifier: AGPL-3.0-or-later
"""Writes runtime.json, what the web console and the orchestrator read about the running core:
loaded models, queues and the flags Protect was sent."""
import logging
import os
import time
from diykey.host import runtime_snapshot
from diykey.ai import clip_embed
from diykey.ai import e5_embed
from diykey.ai import rerank_server
from diykey.ai import lpr
from diykey.ai import vlm_describe
from diykey.ai import package_detect
from diykey.ai import speech_to_text

from diykey.protocol.ucp4 import flags as feature_flags
from diykey.protocol.ucp4 import nl_search_socket
from diykey.host import pg_usage
from diykey.ai.handlers import recognize
from diykey.protocol.ucp4 import state as ucp4_state
from diykey.protocol.ucp4 import tasks as task_queue
from diykey.ai.handlers import warmup

log = logging.getLogger("diykey.ucp4")


def _module_states(env=None):
    """Which AI modules this process runs, by the same checks the tasks use. The web UI
    shows these instead of guessing from the environment."""
    env = os.environ if env is None else env
    return {
        "tags": warmup._ram_model_set(env),
        "clip": clip_embed.enabled(env),
        "reid": bool((env.get("DIYKEY_REID_MODEL") or "").strip()),
        "face": feature_flags._enabled(env, "DIYKEY_FACE"),
        "enhance": feature_flags._enabled(env, "DIYKEY_FACE_ENHANCE"),
        "lpr": feature_flags._enabled(env, "DIYKEY_LPR") and lpr.lpr_available(),
        "package": package_detect.enabled(env),
        "e5": e5_embed.enabled(env),
        "rerank": rerank_server.enabled(env),
        "vlm": (env.get("DIYKEY_VLM") or "off").strip().lower() in vlm_describe.RUNNERS,
        "stt": speech_to_text.enabled(env),
    }


# Settings the snapshot reads, parsed once: their parsers warn on a bad value, and the
# snapshot is written every 5 s.
_snapshot_static = {}


def _runtime_static():
    if not _snapshot_static:
        _snapshot_static.update(workers=max(1, task_queue._env_number("DIYKEY_TASK_WORKERS", 1)),
                                budget=int(pg_usage._psql_budget_bytes()))
    return _snapshot_static


def _runtime_extra():
    """The snapshot's web UI sections (runtime_snapshot.OPTIONAL)."""
    sent = feature_flags._sent_flags
    static = _runtime_static()
    return {
        "started_at": runtime_snapshot.iso(ucp4_state.PROCESS_START),
        "search_socket": nl_search_socket._nl_ws is not None,
        "workers": static["workers"],
        "fast_lane": task_queue._fast_lane_count(),
        "process_mb": round(warmup._footprint_mb() or 0) or None,
        "feature_flags": dict(sent, flags=dict(sent["flags"])) if sent else None,
        "protect_settings": dict(feature_flags._ai_settings),
        "modules": _module_states(),
        "warmup": {k: dict(v) for k, v in list(warmup._warmup.items())},
        "stages": recognize._recognize_stages.summary(),
        # used_fraction is None until PostgreSQL first answers.
        "search_db": {"used_fraction": pg_usage._psql_usage(), "budget_bytes": static["budget"]},
    }


_extra_failed = False


def _write_runtime_snapshot(state_dir):
    """One runtime.json. The web UI's sections are extra: if building them fails, the
    reporter's fields are still written."""
    global _extra_failed
    try:
        extra = _runtime_extra()
        _extra_failed = False
    except Exception:
        if not _extra_failed:
            log.exception("runtime snapshot: web UI fields failed; writing the rest")
        _extra_failed = True
        extra = {}
    runtime_snapshot.write(
        state_dir,
        connected=bool(ucp4_state._runtime_connected and ucp4_state._runtime_connected.is_set()),
        console_host=ucp4_state._runtime_console_host,
        ai_mode=feature_flags._ai_mode,
        queues=task_queue._queue_snapshot(),
        models=sorted(feature_flags._ai_feature_metrics()),
        **extra,
    )


def _runtime_snapshot_loop(state_dir):
    """Write the cross-process snapshot the orchestrator reporter and the web UI read."""
    while True:
        try:
            _write_runtime_snapshot(state_dir)
        except Exception:
            log.exception("runtime snapshot write failed")
        time.sleep(5)
