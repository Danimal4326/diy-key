# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""File-backed orchestrator settings for diy-key.

The local web UI writes orchestrator.json in the instance state directory
(mode 0600). A saved file takes precedence over DIYKEY_ORCHESTRATOR_* from the
environment, so the UI can change the endpoint and keys without a restart. The
reporter reloads this file every cycle.
"""
import json
import os
import ssl
from datetime import datetime, timezone

from diykey.core import config
from diykey.orchestrator import client

SCHEMA = "diy.key.orchestrator/v1"
SETTINGS_FILE = "orchestrator.json"
STATUS_FILE = "orchestrator-status.json"
DEFAULT_INTERVAL = 30
# The loops sleep with Event.wait(interval), which raises OverflowError past
# threading.TIMEOUT_MAX; one day matches the web form's limit.
MAX_INTERVAL = 86400


def settings_path(state_dir):
    return os.path.join(state_dir, SETTINGS_FILE)


def status_path(state_dir):
    return os.path.join(state_dir, STATUS_FILE)


def _wait_setting(value, has_control_key):
    if value is None:
        try:
            return client.command_wait_seconds(None)
        except ValueError:
            if has_control_key:
                raise
            return client.DEFAULT_COMMAND_WAIT
    if str(value).strip() == "":
        return client.DEFAULT_COMMAND_WAIT
    return client.command_wait_seconds(value)


def _normalize(endpoint, report_key, control_key, interval, ca, commands_url=None,
               command_wait=None):
    endpoint = (endpoint or "").strip()
    if not endpoint:
        raise ValueError("endpoint is required")
    client.validate_url(endpoint)
    report_key = (report_key or "").strip()
    if not report_key:
        raise ValueError("report key is required")
    if not report_key.startswith("diyo_"):
        raise ValueError("report key does not look like a diyo_ key")
    control_key = (control_key or "").strip()
    if control_key and not control_key.startswith("diyo_"):
        raise ValueError("control key does not look like a diyo_ key")
    if interval in (None, ""):
        interval = DEFAULT_INTERVAL
    try:
        interval = int(interval)
    except (TypeError, ValueError) as e:
        raise ValueError("interval must be a positive integer") from e
    if interval <= 0:
        raise ValueError("interval must be positive")
    if interval > MAX_INTERVAL:
        raise ValueError(f"interval must be at most {MAX_INTERVAL} seconds")
    return {
        "endpoint": endpoint,
        "report_key": report_key,
        "control_key": control_key,
        "interval": interval,
        "ca": (ca or "").strip(),
        "commands_url": client.commands_url(endpoint, commands_url),
        "command_wait": _wait_setting(command_wait, bool(control_key)),
    }


def load(state_dir):
    """Return (config, error). config is None when nothing is configured."""
    path = settings_path(state_dir)
    if os.path.exists(path):
        try:
            with open(path) as f:
                raw = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            return None, f"saved configuration is unreadable: {e}"
        if not isinstance(raw, dict):
            return None, "saved configuration is not an object"
        try:
            wait_value = raw.get("command_wait")
            if wait_value is None or str(wait_value).strip() == "":
                wait_value = client.DEFAULT_COMMAND_WAIT
            cfg = _normalize(raw.get("endpoint"), raw.get("report_key"),
                             raw.get("control_key"), raw.get("interval"), raw.get("ca"),
                             command_wait=wait_value)
        except ValueError as e:
            return None, f"saved configuration: {e}"
        cfg["source"] = "file"
        return cfg, ""

    try:
        env = client.report_config_from_env()
        if env is None:
            return None, ""
        control_key = client.control_key_from_env()
        cfg = _normalize(env["endpoint"], env["key"], control_key, env["interval"], env["ca"],
                         client.env_setting("COMMANDS_ENDPOINT"), command_wait=None)
    except ValueError as e:
        return None, f"environment: {e}"
    cfg["source"] = "environment"
    return cfg, ""


def save(state_dir, *, endpoint, report_key=None, control_key=None,
         interval=None, ca=None, clear_control_key=False, command_wait=None):
    """Save the UI form. Empty key fields keep the effective existing key, but only
    while the endpoint stays the same: a new endpoint needs the keys entered again,
    so changing it can never send the stored keys to a different server."""
    current, _ = load(state_dir)
    current = current or {}
    report_key = (report_key or "").strip()
    control_key = (control_key or "").strip()
    endpoint_changed = (endpoint or "").strip() != current.get("endpoint", "")
    if endpoint_changed and current.get("report_key") and not report_key:
        return None, "enter the report key again when changing the endpoint"
    if (endpoint_changed and current.get("control_key") and not control_key
            and not clear_control_key):
        return None, "enter the control key again (or remove it) when changing the endpoint"
    if command_wait is None and current:
        command_wait = current.get("command_wait")
    try:
        cfg = _normalize(
            endpoint,
            report_key or current.get("report_key"),
            "" if clear_control_key else (control_key or current.get("control_key")),
            interval,
            ca,
            command_wait=command_wait,
        )
    except ValueError as e:
        return None, str(e)
    if cfg["ca"]:
        try:
            ssl.create_default_context(cafile=cfg["ca"])
        except (OSError, ssl.SSLError):
            return None, "CA bundle cannot be loaded"
    raw = {
        "schema": SCHEMA,
        "endpoint": cfg["endpoint"],
        "report_key": cfg["report_key"],
        "control_key": cfg["control_key"],
        "interval": cfg["interval"],
        "ca": cfg["ca"],
        "command_wait": cfg["command_wait"],
    }
    path = settings_path(state_dir)
    config.atomic_write_json(path, raw)
    cfg["source"] = "file"
    return cfg, ""


def clear(state_dir):
    try:
        os.remove(settings_path(state_dir))
    except FileNotFoundError:
        pass


def summary(state_dir):
    """UI-safe settings: no key values, only whether each key is set."""
    cfg, err = load(state_dir)
    return {
        "endpoint": (cfg or {}).get("endpoint", ""),
        "interval": (cfg or {}).get("interval", DEFAULT_INTERVAL),
        "ca": (cfg or {}).get("ca", ""),
        "source": (cfg or {}).get("source", ""),
        "report_key_set": bool((cfg or {}).get("report_key")),
        "control_key_set": bool((cfg or {}).get("control_key")),
        "error": err,
    }


def _now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def read_status(state_dir):
    try:
        with open(status_path(state_dir)) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def write_status(state_dir, **fields):
    """Merge non-secret reporter status. Never pass a key here."""
    current = read_status(state_dir)
    current.update(fields)
    current["written_at"] = _now()
    config.atomic_write_json(status_path(state_dir), current)
