# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Deployment-target adapter for the local web UI.

The same page runs under systemd on Linux, launchd on macOS and Docker. Each target
keeps diykey.env somewhere else and applies it differently; this module owns those
differences so the UI never guesses. Restarts are best effort and never escalate:
systemd is asked to restart the unit; launchd is asked by touching the wrapper's
restart file; Docker is told to recreate the container (no socket is mounted).
"""
import logging
import os
import re
import socket
import subprocess
import sys
import threading
import time
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest

from core import config

log = logging.getLogger("webui-targets")
_CACHE_LOCK = threading.Lock()
_CACHE = {}
_CACHE_TTL = 4.0
_SERVICE_UNITS = {"database": "postgresql.service"}


def _env(environ):
    return os.environ if environ is None else environ


def _state_dir(state_dir):
    return os.path.abspath(state_dir or ".")


def _instance_name(state_dir, environ):
    name = (environ.get("DIYKEY_INSTANCE") or "").strip()
    if name:
        return name
    path = _state_dir(state_dir)
    if os.path.basename(path) == "state":
        return os.path.basename(os.path.dirname(path)) or "main"
    return os.path.basename(path) or "main"


def _instance_base(state_dir, environ):
    path = _state_dir(state_dir)
    if os.path.basename(path) == "state":
        return os.path.dirname(path)
    if (environ.get("DIYKEY_INSTANCE") or "").strip():
        return os.path.join(os.path.expanduser("~"), ".diy-key",
                            _instance_name(state_dir, environ))
    return path


def detect(state_dir, environ=None, platform=None):
    """Describe this install: target kind, env file, and how a restart is applied."""
    env = _env(environ)
    platform = platform or sys.platform
    explicit = (env.get("DIYKEY_ENV_FILE") or "").strip()
    forced_docker = (env.get("DIYKEY_CONTAINER") == "1"
                     or (explicit and explicit.startswith("/config/")))
    docker = forced_docker or (platform != "darwin" and os.path.exists("/.dockerenv"))
    if explicit:
        env_file = os.path.expanduser(explicit)
    elif docker:
        env_file = "/config/diykey.env"
        if not os.path.exists(env_file):
            env_file = os.path.join(_state_dir(state_dir), "diykey.env")
    elif platform == "darwin":
        env_file = os.path.join(_instance_base(state_dir, env), "diykey.env")
    else:
        env_file = os.path.join(_state_dir(state_dir), "diykey.env")

    if docker:
        kind, label = "docker", "Docker"
        restart, note = "recreate", ("Saving writes the mounted diykey.env. The container "
                                     "recreates with docker compose up -d.")
    elif platform == "darwin":
        kind, label = "launchd", "macOS launchd"
        restart, note = "launchd", ("Saving writes the instance env file and asks the "
                                    "wrapper to restart.")
    elif _looks_like_diykey(env.get("DIYKEY_UNIT") or _read_cgroup_unit()):
        kind, label = "systemd", "Linux systemd"
        restart, note = "systemd", "Saving writes the unit's EnvironmentFile and restarts it."
    else:
        kind, label = "standalone", "Standalone"
        restart, note = "manual", ("Saving writes the env file. Restart the process to "
                                   "apply it.")
    writable = os.access(env_file, os.W_OK) if os.path.exists(env_file) else \
        os.access(os.path.dirname(env_file) or ".", os.W_OK)
    if docker and not explicit and not os.path.exists("/config/diykey.env"):
        # Without the single-file mount, writing here only changes the container layer.
        writable = False
        note = ("diykey.env is not mounted at /config; use this repository's compose.yaml, "
                "or set DIYKEY_ENV_FILE to a mounted path.")
    return {
        "kind": kind,
        "label": label,
        "env_file": env_file,
        "env_writable": bool(writable),
        "restart": restart,
        "note": note,
        "unit": _unit_name(state_dir, env, kind),
        "instance": _instance_name(state_dir, env),
    }


def _read_cgroup_unit():
    try:
        with open("/proc/self/cgroup", encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return ""
    match = re.search(r"/([^/]+\.service)(?:\n|$)", text)
    return match.group(1) if match else ""


def _looks_like_diykey(unit):
    unit = (unit or "").lower()
    return "diy-key" in unit or "diykey" in unit


def _unit_name(state_dir, environ, kind):
    if kind != "systemd":
        return ""
    explicit = (environ.get("DIYKEY_UNIT") or "").strip()
    if explicit:
        return explicit
    unit = _read_cgroup_unit()
    if _looks_like_diykey(unit):
        return unit
    path = _state_dir(state_dir)
    if os.path.basename(os.path.dirname(path)) == "instances":
        return f"diy-key-instance-{os.path.basename(path)}.service"
    return ""


def _which(name):
    for directory in (os.environ.get("PATH") or "").split(os.pathsep):
        candidate = os.path.join(directory, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return ""


def restart(state_dir, environ=None, platform=None, delay=0.8):
    """Ask the supervisor to restart this instance. Returns {ok, message, scheduled}."""
    env = _env(environ)
    info = detect(state_dir, env, platform)
    kind = info["kind"]
    if kind == "systemd":
        unit = info["unit"]
        if not unit or not _which("systemctl"):
            return {"ok": False, "scheduled": False,
                    "message": "systemd unit not found; restart it manually"}
        def run():
            time.sleep(delay)
            subprocess.run(["systemctl", "restart", unit], capture_output=True,
                           timeout=30)
        threading.Thread(target=run, daemon=True, name="diykey-webui-restart").start()
        return {"ok": True, "scheduled": True,
                "message": f"restarting {unit}"}
    if kind == "launchd":
        trigger = (env.get("DIYKEY_RESTART_FILE") or
                   os.path.join(_instance_base(state_dir, env), "restart"))
        try:
            os.makedirs(os.path.dirname(trigger), exist_ok=True)
        except OSError as e:
            return {"ok": False, "scheduled": False,
                    "message": f"cannot reach {trigger}: {e}"}

        def touch():
            time.sleep(delay)
            try:
                with open(trigger, "a"):
                    os.utime(trigger, None)
            except OSError as e:
                log.warning("cannot touch %s: %s", trigger, e)
        threading.Thread(target=touch, daemon=True, name="diykey-webui-restart").start()
        return {"ok": True, "scheduled": True,
                "message": "asked the launchd wrapper to restart"}
    if kind == "docker":
        return {"ok": True, "scheduled": False,
                "message": "saved; run docker compose up -d to recreate the container"}
    return {"ok": False, "scheduled": False,
            "message": "saved; restart the process to apply"}


def _cached(key, fn):
    now = time.monotonic()
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit and now - hit[0] < _CACHE_TTL:
            return hit[1]
    value = fn()
    with _CACHE_LOCK:
        _CACHE[key] = (now, value)
    return value


def _tcp(host, port, timeout=1.0):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True, ""
    except OSError as e:
        return False, str(e)


def _url_host(url):
    try:
        parsed = urlparse.urlsplit(url or "")
    except ValueError:
        return "", None
    return parsed.hostname or "", parsed.port or (443 if parsed.scheme == "https" else 80)


def endpoint_state(url):
    if not url:
        return "off", "no URL"
    host, port = _url_host(url)
    if not host:
        return "bad", "not an http(s) URL"
    ok, detail = _tcp(host, port)
    return ("reachable" if ok else "unreachable"), (f"{host}:{port}" +
                                                    ("" if ok else f" ({detail})"))


def database_state(values):
    if str(values.get("DIYKEY_PG", "1")).strip().lower() in ("0", "false", "no", "off"):
        return "off", "DIYKEY_PG=0"
    socket_dirs = [(values.get("DIYKEY_PG_SOCKET") or "").strip(),
                   "/var/run/postgresql", "/tmp"]
    for socket_dir in socket_dirs:
        if socket_dir and os.path.exists(os.path.join(socket_dir, ".s.PGSQL.5432")):
            return "reachable", socket_dir
    ok, detail = _tcp("127.0.0.1", 5432, timeout=0.3)
    return ("reachable" if ok else "unreachable"), ("127.0.0.1:5432" if ok else detail)


def _service_unit_state(unit):
    if not unit or not _which("systemctl"):
        return ""
    try:
        out = subprocess.run(["systemctl", "is-active", unit], capture_output=True,
                             text=True, timeout=4)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def process_stats(pid=None):
    """Uptime and RSS for the supervisor. Best effort on Linux and macOS."""
    pid = pid or os.getppid()
    if not pid or pid <= 0:
        return {}
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["ps", "-o", "etime=,rss=", "-p", str(pid)],
                                 capture_output=True, text=True, timeout=3).stdout.split()
            return {"uptime": out[0] if out else "", "rss_bytes": int(out[1]) * 1024
                    if len(out) > 1 and out[1].isdigit() else None}
        except (OSError, subprocess.SubprocessError, ValueError):
            return {}
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            fields = f.read().split()
        start_ticks = int(fields[21])
        with open("/proc/uptime", encoding="utf-8") as f:
            uptime = float(f.read().split()[0])
        hz = os.sysconf("SC_CLK_TCK")
        rss = None
        try:
            with open(f"/proc/{pid}/status", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        rss = int(line.split()[1]) * 1024
                        break
        except OSError:
            pass
        seconds = max(0, uptime - start_tick_to_seconds(start_ticks, hz))
        return {"uptime_s": round(seconds), "rss_bytes": rss}
    except (OSError, ValueError, IndexError):
        return {}


def start_tick_to_seconds(ticks, hz):
    return ticks / float(hz)


def hours_minutes(seconds):
    if seconds is None:
        return ""
    seconds = int(seconds)
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes = rem // 60
    if days:
        return f"{days} d {hours} h"
    if hours:
        return f"{hours} h {minutes} m"
    return f"{minutes} m"


def service_rows(state_dir, values, orchestrator=None, environ=None, platform=None):
    """Rows for the Services tab, from what this host can actually observe."""
    info = detect(state_dir, environ, platform)
    stats = _cached("proc", process_stats)
    rows = [{
        "id": "core", "name": "Key core",
        "note": "Discovery, adoption, ucp4, nl-search and the task queue.",
        "state": "running", "detail": info["label"],
        "uptime": hours_minutes(stats.get("uptime_s")) or stats.get("uptime", ""),
        "memory": stats.get("rss_bytes"),
        "actions": ["restart", "logs"],
    }]
    db_key = ("db", str(values.get("DIYKEY_PG", "1")),
              str(values.get("DIYKEY_PG_SOCKET", "")))
    db_state, db_detail = _cached(db_key, lambda: database_state(values))
    unit_state = _cached("pg-unit", lambda: _service_unit_state(_SERVICE_UNITS["database"]))
    rows.append({
        "id": "database", "name": "Search database",
        "note": "PostgreSQL with pgvector; Protect stores result and search rows here.",
        "state": db_state, "detail": db_detail + (f"; {unit_state}" if unit_state else ""),
        "actions": [],
    })
    vlm = str(values.get("DIYKEY_VLM") or "off").strip()
    if vlm not in ("", "off"):
        state, detail = _cached(("vlm", vlm, str(values.get("DIYKEY_VLM_URL", ""))),
                                lambda: endpoint_state(values.get("DIYKEY_VLM_URL")))
        if vlm != "openai":
            state, detail = "local", vlm
        rows.append({
            "id": "vlm", "name": "Summary model",
            "note": "AI Summary and Deep Understanding.",
            "state": state, "detail": detail, "actions": ["test"],
        })
    stt = str(values.get("DIYKEY_STT") or "off").strip()
    if stt not in ("", "off"):
        state, detail = _cached(("stt", stt, str(values.get("DIYKEY_STT_URL", ""))),
                                lambda: endpoint_state(values.get("DIYKEY_STT_URL")))
        rows.append({
            "id": "stt", "name": "Speech server",
            "note": "Whisper transcription.",
            "state": state, "detail": detail, "actions": ["test"],
        })
    if orchestrator:
        rows.append({
            "id": "orchestrator", "name": "diy-orchestrator",
            "note": "Outbound report and command channel.",
            "state": "configured" if orchestrator.get("endpoint") else "idle",
            "detail": orchestrator.get("endpoint") or "no endpoint",
            "actions": [],
        })
    return rows


def test_endpoint(url, timeout=4):
    if not url:
        return {"ok": False, "error": "no URL"}
    parsed = urlparse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return {"ok": False, "error": "not an http(s) URL"}
    try:
        req = urlrequest.Request(url, method="GET", headers={"User-Agent": "diy-key-webui"})
        with urlrequest.urlopen(req, timeout=timeout) as response:
            return {"ok": True, "status": response.status, "detail": response.reason or ""}
    except urlerror.HTTPError as e:
        # A 401/404/405 still proves the server is there and answering.
        return {"ok": True, "status": e.code, "detail": e.reason or ""}
    except (urlerror.URLError, OSError, ValueError) as e:
        return {"ok": False, "error": str(e)}


def test_path(path):
    path = os.path.expanduser((path or "").strip())
    if not path:
        return {"ok": False, "error": "no path"}
    if not os.path.exists(path):
        return {"ok": False, "error": "not found"}
    try:
        stat = os.stat(path)
    except OSError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "kind": "dir" if os.path.isdir(path) else "file",
            "size": stat.st_size, "readable": os.access(path, os.R_OK)}


def _log_path(state_dir, environ, platform=None):
    explicit = (environ.get("DIYKEY_LOG") or "").strip()
    if explicit:
        return os.path.expanduser(explicit)
    if (platform or sys.platform) == "darwin":
        return os.path.join(_instance_base(state_dir, environ), "logs", "diykey.log")
    return ""


def logs(state_dir, name="core", lines=120, environ=None, platform=None):
    env = _env(environ)
    try:
        lines = max(1, min(int(lines), 500))
    except (TypeError, ValueError):
        lines = 120
    info = detect(state_dir, env, platform)
    if name != "core":
        return {"ok": False, "text": "", "source": "",
                "note": f"{name} is controlled outside this UI"}
    if info["kind"] == "systemd" and info["unit"] and _which("journalctl"):
        try:
            out = subprocess.run(["journalctl", "-u", info["unit"], "-n", str(lines),
                                  "--no-pager", "-o", "cat"],
                                 capture_output=True, text=True, timeout=6)
            text = config.redact(out.stdout[-64000:])
            return {"ok": out.returncode == 0, "text": text,
                    "source": f"journalctl -u {info['unit']}"}
        except (OSError, subprocess.SubprocessError) as e:
            return {"ok": False, "text": "", "source": "",
                    "note": f"journalctl failed: {e}"}
    path = _log_path(state_dir, env, platform)
    if path and os.path.exists(path):
        try:
            with open(path, "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - 64000))
                text = f.read().decode("utf-8", "replace")
            tail = "\n".join(text.splitlines()[-lines:])
            return {"ok": True, "text": config.redact(tail), "source": path}
        except OSError as e:
            return {"ok": False, "text": "", "source": path, "note": str(e)}
    if info["kind"] == "docker":
        return {"ok": False, "text": "", "source": "",
                "note": "container logs: docker compose logs -f diykey"}
    return {"ok": False, "text": "", "source": "",
            "note": "no log file on this target; run the service in the foreground or use "
                    "its supervisor"}
