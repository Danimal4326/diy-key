# SPDX-License-Identifier: AGPL-3.0-or-later
"""GET /api/status: the key, its features, services, activity and what needs attention, in one
payload the page polls every few seconds."""
import json
import logging
import os
from datetime import datetime, timezone
from diykey.core import config
from diykey.host import activity
from diykey.webui import cameras
from diykey.core import env_schema
from diykey.core import features
from diykey.library import converter
from diykey.targets import envfile
from diykey.library import model_kinds
from diykey.library import store
from diykey.host import runtime_snapshot
from diykey.orchestrator import settings
from diykey.host import system_stats
from diykey import targets

from diykey.webui import cloud_api

log = logging.getLogger("diykey.webui")


# The live feed is a tail, not a log view; counters and stage averages still use
# the whole counter window inside activity.read.
ACTIVITY_FEED_LIMIT = 15


COUNTER_LABELS = [
    ("tags", "Events tagged"),
    ("describe", "Descriptions"),
    ("search", "Searches"),
    ("faces", "Face tasks"),
    ("speech", "Speech"),
]


def read_runtime(state_dir):
    try:
        with open(os.path.join(state_dir, "runtime.json")) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _effective_values(env_file, environ=None):
    """Raw file values, with the process environment filling keys the file omits."""
    environ = os.environ if environ is None else environ
    file_values, error = envfile.read(env_file)
    values = {}
    for key in env_schema.SETTINGS:
        if key in file_values:
            values[key] = file_values[key]
        else:
            values[key] = environ.get(key, "")
    # Read-only inputs the Services view needs; not editable in the console.
    for key in ("DIYKEY_PG", "DIYKEY_PG_SOCKET"):
        values[key] = file_values.get(key, environ.get(key, ""))
    return values, file_values, error


def _setting_rows(specs, values, file_values, environ=None):
    environ = os.environ if environ is None else environ
    rows = []
    for spec in specs:
        raw = values.get(spec["key"], "")
        if spec["kind"] == "bool":
            present = env_schema.as_bool(raw, bool(spec["default"]))
        else:
            present = bool(str(raw or "").strip())
        rows.append({
            **spec,
            "value": "" if spec["secret"] else str(raw or ""),
            "set": present,
            "from_file": spec["key"] in file_values,
            "from_env": spec["key"] not in file_values and bool(
                environ.get(spec["key"], "").strip()),
        })
    return rows


def _protect_drift(sent, now_flags):
    """The first getInfo flag Protect last got that differs from what the running core
    would send now, or None. The core keeps the flags of its last getInfo reply only."""
    if not isinstance(sent, dict) or not isinstance(sent.get("flags"), dict):
        return None
    differ = []
    for flag in env_schema.FLAG_LABELS:
        was = features.flag_value(sent["flags"], flag)
        if was is not None and was != now_flags[flag]:
            differ.append(flag)
    if not differ:
        return None
    flag = differ[0]
    return {"flag": flag, "label": env_schema.FLAG_LABELS[flag],
            "sent": features.flag_value(sent["flags"], flag), "now": now_flags[flag],
            "at": sent.get("at") or "", "flags": differ}


def _recent_jobs(state_dir, environ=None):
    """The last conversion jobs, or [] when the job folder can't be read."""
    if converter is None:
        return []
    try:
        return converter.recent(state_dir, environ=environ) or []
    except Exception as e:  # noqa: BLE001 - a broken job folder must not break the page
        log.warning("conversion jobs unavailable: %s", e)
        return []


def _failed_jobs(state_dir, environ=None):
    """Failed conversion jobs, for Needs attention."""
    failed = []
    for record in _recent_jobs(state_dir, environ):
        if not isinstance(record, dict):
            continue
        status = record.get("status") if isinstance(record.get("status"), dict) else record
        if status.get("state") == "failed":
            failed.append({"id": str(record.get("id") or ""),
                           "exporter": str(record.get("exporter") or ""),
                           "error": features.first_line(status.get("error"))})
    return failed


def attention(reporting, modules, pending, apply, drift, jobs):
    """Overview's Needs attention items, worst first. Ids are stable so the page can link
    to one and keep it dismissed."""
    items = []
    if reporting["state"] != "running":
        age = reporting["age_s"]
        if age is None:
            detail = "It has written no status."
        else:
            ago = f"{int(age)} s" if age < 60 else targets.services.hours_minutes(age)
            detail = f"Its last status is {ago} old."
        items.append({
            "id": "core-silent", "level": "bad", "title": "The key core isn't reporting",
            "detail": detail, "action": {"kind": "restart", "target": "core"}})
    for row in modules:
        if row["fail_reason"]:
            items.append({
                "id": f"model-failed:{row['id']}", "level": "bad",
                "title": f"{row['name']} failed to load", "detail": row["fail_reason"],
                "action": {"kind": "feature", "target": row["id"]}})
    names = {e["id"]: e["name"] for e in converter.exporters()} if converter else {}
    for job in jobs:
        name = names.get(job["exporter"]) or job["exporter"] or "A model"
        items.append({
            "id": f"job-failed:{job['id']}", "level": "bad",
            "title": f"{name} couldn't be added",
            "detail": job["error"], "action": {"kind": "job", "target": job["id"]}})
    if pending:
        count = len(pending)
        items.append({
            "id": "pending-restart", "level": "warn",
            "title": "diykey.env differs from the running core",
            "detail": (f"{count} saved setting{'s wait' if count > 1 else ' waits'} to take "
                       f"effect {apply['takes_effect']}: "
                       + ", ".join(row["label"] for row in pending) + "."),
            "action": {"kind": "restart", "target": "core"}})
    if drift:
        items.append({
            "id": "protect-drift", "level": "warn",
            "title": "Protect hasn't picked up a change",
            "detail": (f"Its last getInfo has {drift['flag']}: "
                       f"{str(drift['sent']).lower()}, but the key now sends "
                       f"{str(drift['now']).lower()}. Protect asks again when the key "
                       "reconnects; a restart does that."),
            "action": {"kind": "protect", "target": drift["flag"]}})
    return items


# Activity kinds whose detail is text a person typed (Find Anything queries).
_TYPED_CAPS = frozenset({"search"})


def redact_events(events):
    """Activity events for a page without the access token: the search text goes."""
    return [{**e, "detail": ""} if isinstance(e, dict) and e.get("cap") in _TYPED_CAPS
            and e.get("detail") else e for e in events]


def redact(status):
    """The status for a page without the access token: the same shape, minus what a user
    typed or signed in with. Camera ids stay; they are Protect's, not the user's."""
    out = dict(status)
    out["cameras"] = [{**c, "name": ""} if isinstance(c, dict) else c
                      for c in status.get("cameras") or []]
    cloud = dict(status.get("cloud") or {})
    for name, row in cloud.items():
        if isinstance(row, dict) and ("url" in row or "email" in row):
            cloud[name] = {**row, **{k: "" for k in ("url", "email") if k in row}}
    out["cloud"] = cloud
    activity_view = dict(status.get("activity") or {})
    activity_view["events"] = redact_events(activity_view.get("events") or [])
    out["activity"] = activity_view
    return out


def build_status(state_dir, hostname, device_id, diykey_cfg, environ=None,
                 platform=None, now=None):
    environ = os.environ if environ is None else environ
    runtime = read_runtime(state_dir)
    now = now or datetime.now(timezone.utc)
    try:
        metrics = system_stats.collect_instant_metrics()
    except Exception as e:  # noqa: BLE001 - the UI must still render
        log.warning("metrics unavailable: %s", e)
        metrics = {}
    adopted = config.is_adopted(state_dir)
    adopt = config.read_adopt_state(state_dir)
    hosts = adopt.get("hosts") or []
    console = ""
    if isinstance(runtime, dict):
        console = runtime.get("console_host") or ""
    if not console and hosts:
        console = str(hosts[0])
    queues = runtime.get("queues") if isinstance(runtime, dict) else {}
    age = runtime_snapshot.runtime_age(runtime, now)
    target = targets.detect(state_dir, environ, platform)
    values, file_values, env_error = _effective_values(target["env_file"], environ)
    if target["kind"] == "docker":
        pending = sorted(envfile.container_changes(environ, target["env_file"]))
    else:
        pending = sorted(key for key, value in file_values.items()
                         if key in env_schema.SETTINGS
                         and str(value) != str(environ.get(key, "")))
    target["pending"] = len(pending)
    target["pending_keys"] = pending[:40]
    pending_rows = env_schema.pending_rows(pending[:40])
    core = {k: runtime[k] for k in runtime_snapshot.OPTIONAL if k in (runtime or {})}
    reporting = targets.services.core_reporting(runtime, now)
    # The web UI shares the core's environment (run_all starts both), so this is what the
    # running core would put in getInfo now.
    now_flags = features.advertised(environ, exact=True)
    sent = core.get("feature_flags") if isinstance(core.get("feature_flags"), dict) else None
    modules = features.describe_modules(values, warmup=core.get("warmup"),
                                       sent_flags=(sent or {}).get("flags"),
                                       now_flags=now_flags)
    models_status = store.status(state_dir, target, environ, runtime)
    for row in modules:
        for slot in row["model_slots"]:
            slot["kind"] = slot.get("kind") or model_kinds.kind_for_setting(slot["key"]) or ""
        unsaved = any(p["feature"] == row["id"] for p in pending_rows)
        row["problem"] = None if unsaved or reporting["state"] != "running" else \
            features.problem(row, core.get("warmup"), models_status["items"],
                            models_status["servers"])
    # Flags from a core that stopped reporting say nothing about the running one.
    drift = _protect_drift(sent, now_flags) if reporting["state"] == "running" else None
    apply = targets.apply_info(state_dir, environ, platform, target)
    system = _setting_rows(env_schema.SYSTEM, values, file_values, environ)
    events, counters, stages = activity.read(state_dir, limit=ACTIVITY_FEED_LIMIT, now=now)
    counter_rows = []
    for key, label in COUNTER_LABELS:
        row = counters.get(key) or {}
        if isinstance(row, dict):
            ok, failed = int(row.get("ok", 0)), int(row.get("failed", 0))
        else:
            ok, failed = int(row or 0), 0
        counter_rows.append({"id": key, "label": label, "count": ok, "failed": failed})
    orchestrator = settings.summary(state_dir)
    services = targets.services.service_rows(state_dir, values, orchestrator=orchestrator,
                                     environ=environ, platform=platform,
                                     runtime=runtime, now=now)
    return {
        "attention": attention(reporting, modules, pending_rows, apply, drift,
                               _failed_jobs(state_dir, environ)),
        "core_reporting": reporting,
        "apply": apply,
        "protect_drift": drift,
        "pending": pending_rows,
        "instance": {
            "hostname": hostname,
            "device_id": device_id,
            "model": "UP-AI-KEY",
            "firmware": config.effective_fw_version(diykey_cfg, state_dir),
            "adopted": adopted,
            "console": console,
            "connected": bool(runtime.get("connected")) if isinstance(runtime, dict) else False,
            "ai_mode": (runtime.get("ai_mode") if isinstance(runtime, dict) else "") or "",
            "runtime_age": age,
        },
        "target": {**target, "error": env_error},
        "metrics": metrics,
        # Empty when the metrics failed: that is not "this host has no reader".
        "unread": system_stats.unread(metrics) if metrics else {},
        "core": core,
        "queues": queues if isinstance(queues, dict) else {},
        "models": models_status,
        "cameras": cameras.listing(state_dir, values),
        "cloud": cloud_api.cloud_view(state_dir),
        "jobs": _recent_jobs(state_dir, environ),
        "modules": modules,
        "hardware": features.hardware(),
        "system": system,
        "activity": {
            "counters": counter_rows,
            "events": events,
            "stages": stages,
            "labels": [{"id": key, "label": label} for key, label in COUNTER_LABELS],
        },
        "services": services,
        "orchestrator": {
            **orchestrator,
            "last": settings.read_status(state_dir),
        },
    }
