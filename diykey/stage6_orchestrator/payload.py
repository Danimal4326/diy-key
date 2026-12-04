# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Build diy.info/v1 reports for a diy-key instance.

This is deliberately pure: the reporter feeds it the runtime snapshot, the
host metrics and the adopt state, and the tests can feed it fixtures.
"""
from datetime import datetime, timezone

SCHEMA = "diy.info/v1"
KIND = "diy-key"
MODEL = "UP-AI-KEY"
RUNTIME_MAX_AGE_S = 30


def _num(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def _metric(key, label, unit, value):
    return {"key": key, "label": label, "unit": unit, "value": value}


def _state(key, label, value, severity):
    return {"key": key, "label": label, "value": value, "severity": severity}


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


def runtime_fresh(runtime, now):
    age = runtime_age(runtime, now)
    return age is not None and age <= RUNTIME_MAX_AGE_S


def queue_totals(queues):
    """Return queued/running/dropped totals from the 'all' queue or by summing."""
    totals = {"queued": 0, "running": 0, "dropped": 0}
    if not isinstance(queues, dict):
        return totals
    allq = queues.get("all")
    if isinstance(allq, dict):
        for key in totals:
            value = _num(allq.get(key))
            if value is not None:
                totals[key] = int(value)
        return totals
    for item in queues.values():
        if not isinstance(item, dict):
            continue
        for key in totals:
            value = _num(item.get(key))
            if value is not None:
                totals[key] += int(value)
    return totals


def task_totals(queues):
    """Return completed/failed lifetime totals from the 'all' queue or by summing."""
    totals = {"completed": 0, "failed": 0}
    if not isinstance(queues, dict):
        return totals
    allq = queues.get("all")
    if isinstance(allq, dict):
        for key in totals:
            value = _num(allq.get(key))
            if value is not None:
                totals[key] = int(value)
        return totals
    for item in queues.values():
        if not isinstance(item, dict):
            continue
        for key in totals:
            value = _num(item.get(key))
            if value is not None:
                totals[key] += int(value)
    return totals


TASK_GROUP_LABELS = {
    "ram": "RAM",
    "face": "Face",
    "lpr": "LPR",
    "enhance": "Enhance",
    "stt": "STT",
}


def _metric_list(metrics):
    out = []
    cpu = metrics.get("cpu") if isinstance(metrics.get("cpu"), dict) else {}
    gpu = metrics.get("gpu") if isinstance(metrics.get("gpu"), dict) else {}
    npu = metrics.get("npu") if isinstance(metrics.get("npu"), dict) else {}
    ram = metrics.get("ram") if isinstance(metrics.get("ram"), dict) else {}
    storage = metrics.get("storage") if isinstance(metrics.get("storage"), dict) else {}

    cpu_load = _num(cpu.get("load"))
    if cpu_load is not None:
        out.append(_metric("cpu.percent", "CPU", "percent", round(cpu_load, 1)))
    gpu_load = _num(gpu.get("load"))
    if gpu_load is not None:
        out.append(_metric("gpu.percent", "GPU", "percent", round(gpu_load, 1)))
    npu_load = _num(npu.get("load"))
    if npu_load is not None:
        out.append(_metric("npu.percent", "NPU", "percent", round(npu_load, 1)))

    total_kb = _num(ram.get("totalKilobytes"))
    used_fraction = _num(ram.get("usedFraction"))
    if total_kb is not None:
        total_bytes = total_kb * 1024
        out.append(_metric("mem.total_bytes", "Memory total", "bytes", int(total_bytes)))
        if used_fraction is not None:
            used = max(0.0, min(1.0, used_fraction)) * total_bytes
            out.append(_metric("mem.used_bytes", "Memory used", "bytes", int(used)))

    temps = [v for v in (cpu.get("temperature"), gpu.get("temperature"),
                         npu.get("temperature")) if _num(v) is not None]
    if temps:
        out.append(_metric("temp.celsius", "Temperature", "celsius", round(max(temps), 1)))

    storage_total = _num(storage.get("totalBytes"))
    storage_used = _num(storage.get("usedBytes"))
    if storage_total is not None:
        out.append(_metric("storage.total_bytes", "Storage total", "bytes", int(storage_total)))
    if storage_used is not None:
        out.append(_metric("storage.used_bytes", "Storage used", "bytes", int(storage_used)))
    return out


def _queue_entities(queues):
    out = []
    if not isinstance(queues, dict):
        return out
    for name in sorted(queues):
        item = queues[name]
        if not isinstance(item, dict):
            continue
        queued = int(_num(item.get("queued")) or 0)
        running = int(_num(item.get("running")) or 0)
        dropped = int(_num(item.get("dropped")) or 0)
        out.append({
            "id": f"queue-{name}",
            "kind": "queue",
            "name": name,
            "health": "degraded" if dropped else "ok",
            "metrics": [
                _metric("queued", "Queued", "count", queued),
                _metric("running", "Running", "count", running),
                _metric("dropped", "Dropped", "count", dropped),
            ],
            "states": [],
        })
    return out


def _model_entities(models):
    out = []
    for name in sorted(set(models or [])):
        if not isinstance(name, str) or not name:
            continue
        out.append({
            "id": f"model-{name}",
            "kind": "model",
            "name": name,
            "health": "ok",
            "metrics": [],
            "states": [_state("enabled", "Enabled", "yes", "info")],
        })
    return out


def build_report(*, runtime, metrics, identity, adopted, console_host,
                 capabilities, started_epoch, now=None, outage=None):
    """Build one report. Uptime is the reporter process uptime."""
    now = now or datetime.now(timezone.utc)
    fresh = runtime_fresh(runtime, now)
    connected = bool(runtime.get("connected")) if isinstance(runtime, dict) else False
    queues = runtime.get("queues") if isinstance(runtime, dict) else {}
    totals = queue_totals(queues)
    dropped = totals.get("dropped", 0)
    ai_mode = (runtime.get("ai_mode") if isinstance(runtime, dict) else "") or ""
    console = (runtime.get("console_host") if isinstance(runtime, dict) else "") or console_host or ""

    if not fresh:
        health = "degraded" if adopted else "error"
    elif not adopted or not connected or dropped > 0:
        health = "degraded"
    else:
        health = "ok"

    metrics_out = _metric_list(metrics or {})
    if fresh:
        task_tot = task_totals(queues)
        metrics_out.extend([
            _metric("tasks.completed", "Tasks completed (since start)", "count",
                    task_tot["completed"]),
            _metric("tasks.failed", "Tasks failed (since start)", "count",
                    task_tot["failed"]),
            _metric("tasks.dropped", "Tasks dropped (since start)", "count", dropped),
        ])
        if isinstance(queues, dict):
            for name in sorted(queues):
                if name == "all":
                    continue
                item = queues[name]
                if not isinstance(item, dict):
                    continue
                completed = _num(item.get("completed"))
                failed = _num(item.get("failed"))
                if completed is None and failed is None:
                    continue
                label = TASK_GROUP_LABELS.get(name, name.capitalize())
                metrics_out.append(_metric(
                    f"tasks.{name}.completed", f"{label} tasks completed", "count",
                    int(completed or 0)))
                metrics_out.append(_metric(
                    f"tasks.{name}.failed", f"{label} tasks failed", "count",
                    int(failed or 0)))

    if fresh:
        metrics_out.extend([
            _metric("queue.running", "Running", "count", totals["running"]),
            _metric("queue.queued", "Queued", "count", totals["queued"]),
            _metric("queue.dropped", "Dropped", "count", dropped),
        ])

    if fresh:
        runtime_state = _state("runtime", "Runtime", "fresh", "ok")
    elif runtime:
        runtime_state = _state("runtime", "Runtime", "stale", "warn")
    else:
        runtime_state = _state("runtime", "Runtime", "missing", "warn")

    entities = []
    if fresh:
        entities = _queue_entities(queues) + _model_entities(
            runtime.get("models") if isinstance(runtime, dict) else [])

    uptime = 0
    if started_epoch:
        uptime = max(0, int(now.timestamp() - started_epoch))

    report = {
        "schema": SCHEMA,
        "collected_at": now.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "kind": KIND,
        "instance": {
            "id": identity.get("id") or "diy-key",
            "name": identity.get("name") or identity.get("id") or "diy-key",
            "model": MODEL,
            "version": identity.get("version") or "",
            "address": identity.get("address") or "",
            "uptime_seconds": uptime,
            "health": health,
            "adopted": bool(adopted),
        },
        "metrics": metrics_out,
        "states": [
            _state("adopted", "Adopted", bool(adopted), "ok" if adopted else "warn"),
            _state("console", "Console", console or "unset", "ok" if connected else "warn"),
            _state("firmware", "Firmware", identity.get("version") or "unknown", "info"),
            _state("ai_mode", "AI mode", ai_mode or "unknown", "info"),
            runtime_state,
        ],
        "entities": entities,
        "capabilities": list(capabilities or []),
    }
    if outage:
        report["outage"] = outage
    return report
