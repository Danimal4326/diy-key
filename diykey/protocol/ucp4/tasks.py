# SPDX-License-Identifier: AGPL-3.0-or-later
"""The AI task queue: workers, the on-demand summary queue and fast lane, and the counts the
web console and systemMetrics show."""
import logging
import os
import queue
import threading
import time
from diykey.host import activity
from diykey.ai import clip_fetch

from diykey.protocol.ucp4 import state as ucp4_state

log = logging.getLogger("diykey.ucp4")


# recognizeKeyFrames/RequestAI run on a small worker pool instead of a thread each: a burst
# of events (or a retroactive-processing backfill) would otherwise fetch and tag dozens of
# clips at once. Protect stops dispatching to a processor whose queue is over 200 (Protect
# M/851272:100-106), so a full queue here means something is wrong; drop rather than grow.
# Tasks that waited past DIYKEY_TASK_DROP_AGE_S (default 900 s, the "up to 15 minutes" delay
# of a full queue in Ubiquiti's AI Key FAQ) are discarded when dequeued. Protect has not given
# up yet: it waits 30 min for a tagging task, 3 min for describe/embeddings (M/630689:25
# resolveTaskTimeoutMs), so a dropped tagging task stays in progress there until that timeout.
_task_lock = threading.Lock()


_task_q = None


# queued/running count every task; queued_<group>/running_<group> also count the tasks of a
# group getTaskQueueInfo reports on its own ("ram": recognizeKeyFrames, "enhance": enhanceImage).
# completed/failed are process-lifetime totals, incremented once when the worker finishes a task.
_task_stats = {"queued": 0, "queued_ram": 0, "queued_enhance": 0, "running": 0,
               "running_ram": 0, "running_enhance": 0, "dropped": 0,
               "completed": 0, "failed": 0}


def _task_group(tag):
    """Queue items carry the old `ram` bool, a group name or a tuple of group names (a task
    can belong to several: recognizeKeyFrames is "ram" plus "face"/"lpr"); True means "ram"."""
    if tag is True:
        return ("ram",)
    if isinstance(tag, (tuple, list)):
        return tuple(tag)
    return (tag,) if tag else ()


def _count(state, group, n):
    """Adjust `state` ("queued"/"running") and its group counters; caller holds _task_lock."""
    _task_stats[state] += n
    for g in _task_group(group):
        key = f"{state}_{g}"
        _task_stats[key] = _task_stats.get(key, 0) + n


def _env_number(name, default, cast=int):
    try:
        return cast(os.environ.get(name) or default)
    except ValueError:
        log.warning("%s=%r is not a number; using %s", name, os.environ.get(name), default)
        return cast(default)


_task_ctx = threading.local()  # wait_ms: how long the worker's current task sat in the queue


def _task_context(args):
    """Camera and event for the activity feed, from whichever dict argument carries them."""
    for arg in args:
        if isinstance(arg, dict):
            camera = arg.get("camera") or arg.get("cameraId")
            event = arg.get("event")
            detail = f"event {event}" if event else ""
            if camera:
                return str(camera), detail
    return "", ""


def _record_task(kind, ok, wait_ms, started, args, detail=""):
    camera, extra = _task_context(args)
    activity.record(ucp4_state.STATE_DIR, kind, ok=ok, wait_ms=wait_ms,
                    total_ms=(time.monotonic() - started) * 1000,
                    camera=camera, detail=detail or extra)


def _task_worker(q):
    drop_age = _env_number("DIYKEY_TASK_DROP_AGE_S", 900, float)
    while True:
        queued_at, kind, fn, args, tag = q.get()
        group = _task_group(tag)
        age = time.monotonic() - queued_at
        with _task_lock:
            _count("queued", group, -1)
            stale = age > drop_age
            if stale:
                _task_stats["dropped"] += 1
            else:
                _count("running", group, 1)
        if stale:
            log.warning("%s task waited %.0fs (> DIYKEY_TASK_DROP_AGE_S=%.0f); dropped",
                        kind, age, drop_age)
            if kind == "recognizeKeyFrames" and len(args) > 3 and hasattr(args[3], "cancel"):
                args[3].cancel()
                if ucp4_state.STATE_DIR:
                    clip_fetch.prune(os.path.join(ucp4_state.STATE_DIR, "clips"))
            if ucp4_state.STATE_DIR:
                _record_task(kind, False, age * 1000, time.monotonic(), args,
                             detail=f"dropped after {age:.0f}s in the queue")
            continue
        _task_ctx.wait_ms = age * 1000
        started = time.monotonic()
        ok = True
        try:
            fn(*args)
        except Exception:  # noqa: BLE001 -- one bad task must not kill the worker
            ok = False
            log.exception("%s task failed", kind)
        finally:
            with _task_lock:
                _count("running", group, -1)
                state = "completed" if ok else "failed"
                _task_stats[state] += 1
                for g in group:
                    key = f"{state}_{g}"
                    _task_stats[key] = _task_stats.get(key, 0) + 1
            # recognizeKeyFrames writes its own event with the per-stage timings.
            if ucp4_state.STATE_DIR and kind != "recognizeKeyFrames":
                _record_task(kind, ok, age * 1000, started, args)


def _task_queue():
    """The task queue, with its DIYKEY_TASK_WORKERS workers started on first use."""
    global _task_q
    with _task_lock:
        if _task_q is None:
            _task_q = queue.Queue(maxsize=max(1, _env_number("DIYKEY_TASK_QUEUE_MAX", 200)))
            workers = max(1, _env_number("DIYKEY_TASK_WORKERS", 1))
            for n in range(workers):
                threading.Thread(target=_task_worker, args=(_task_q,), daemon=True,
                                 name=f"diykey-task-{n}").start()
            log.info("task queue: %d worker(s), max %d queued", workers, _task_q.maxsize)
        return _task_q


_summary_q = None


def _summary_queue():
    """The automatic-summary queue and its one worker, started on first use. Live 2026-11-09:
    a summary was about 30 s of each 60 s event on the only task worker, and 7 events waited
    past DIYKEY_TASK_DROP_AGE_S and were dropped."""
    global _summary_q
    with _task_lock:
        if _summary_q is None:
            _summary_q = queue.Queue(maxsize=max(1, _env_number("DIYKEY_TASK_QUEUE_MAX", 200)))
            threading.Thread(target=_task_worker, args=(_summary_q,), daemon=True,
                             name="diykey-summary").start()
        return _summary_q


def _submit_task(kind, fn, args, ram=False, group=None, extra_groups=(), q=None):
    """Queue fn(*args); False (and a warning) when the queue is full. ram=True is
    group="ram"; a group's tasks are also counted under queued_/running_<group>.
    extra_groups are further groups to count the task under (see _task_group). q is the
    queue to use, by default the main task queue."""
    q = _task_queue() if q is None else q
    group = _task_group("ram" if ram else group) + tuple(extra_groups)
    with _task_lock:
        try:
            q.put_nowait((time.monotonic(), kind, fn, args, group))
        except queue.Full:
            _task_stats["dropped"] += 1
            log.warning("task queue full (%d); dropped %s", q.maxsize, kind)
            return False
        _count("queued", group, 1)
    return True


_fast_lane = 0


def _fast_lane_count():
    with _task_lock:
        return _fast_lane


def _fast_lane_run(fn, *args):
    """Run fn(*args) counted in UI_TASK_FAST_LANE (on-demand summary thread body)."""
    global _fast_lane
    with _task_lock:
        _fast_lane += 1
    try:
        fn(*args)
    finally:
        with _task_lock:
            _fast_lane -= 1


def task_queue_stats():
    with _task_lock:
        return dict(_task_stats)


def _queue_snapshot():
    """The queue counters the reporter renders; only non-empty groups are listed. A group
    stays listed after its first task because the completed/failed totals are lifetime."""
    stats = task_queue_stats()
    out = {
        "all": {
            "queued": stats.get("queued", 0),
            "running": stats.get("running", 0),
            "dropped": stats.get("dropped", 0),
            "completed": stats.get("completed", 0),
            "failed": stats.get("failed", 0),
        }
    }
    for group in ("ram", "face", "lpr", "enhance", "stt"):
        queued = stats.get(f"queued_{group}", 0)
        running = stats.get(f"running_{group}", 0)
        completed = stats.get(f"completed_{group}", 0)
        failed = stats.get(f"failed_{group}", 0)
        if queued or running or completed or failed:
            out[group] = {"queued": queued, "running": running, "dropped": 0,
                          "completed": completed, "failed": failed}
    return out
