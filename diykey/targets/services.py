# SPDX-License-Identifier: AGPL-3.0-or-later
"""The System page's Services table and logs: each service's state, where its log is, and
what the key can or can't restart for it."""
import glob
import ipaddress
import os
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest
from diykey.core import config
from diykey.host import runtime_snapshot
from diykey.targets import docker
from diykey import targets
from diykey.targets import launchd
from diykey.targets import systemd


_CACHE_LOCK = threading.Lock()


_CACHE = {}


_CACHE_TTL = 4.0


LOG_NAMES = ("core", "database", "vlm", "stt")


_SERVER_NAMES = {"vlm": "The summary model server", "stt": "The speech server"}


# Debian's postgresql packages log to files here; postgresql.service itself logs nothing.
_PG_LOG_GLOB = "/var/log/postgresql/postgresql-*.log"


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


def _parse_utc(raw):
    if not isinstance(raw, str):
        return None
    try:
        when = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def core_state(runtime, now=None):
    """(state, age_s) of the key core, from its runtime snapshot's age: "running",
    "stale" past runtime_snapshot.RUNTIME_MAX_AGE_S, or "not reporting" with no usable snapshot."""
    now = now or datetime.now(timezone.utc)
    age = runtime_snapshot.runtime_age(runtime, now)
    if age is None:
        return "not reporting", None
    if age > runtime_snapshot.RUNTIME_MAX_AGE_S:
        return "stale", age
    return "running", age


def core_reporting(runtime, now=None):
    state, age = core_state(runtime, now)
    return {"state": state, "age_s": None if age is None else round(age, 1)}


def core_row(runtime, label, now=None):
    """The Key core row, from the core's own runtime snapshot. The web UI is the core's
    sibling under run_all, so no process this UI can see by pid is the core."""
    now = now or datetime.now(timezone.utc)
    state, age = core_state(runtime, now)
    uptime, memory = "", None
    if state == "not reporting":
        detail = f"{label}; no runtime snapshot"
    elif state == "stale":
        ago = f"{int(age)} s" if age < 60 else hours_minutes(age)
        detail = f"{label}; last snapshot {ago} ago"
    else:
        detail = label
        started = _parse_utc(runtime.get("started_at"))
        if started and started <= now:
            uptime = hours_minutes((now - started).total_seconds())
        mb = runtime.get("process_mb")
        if isinstance(mb, (int, float)) and not isinstance(mb, bool) and mb > 0:
            memory = int(mb * 1024 * 1024)
    return {
        "id": "core", "name": "Key core",
        "note": "Discovery, adoption, ucp4, nl-search and the task queue.",
        "state": state, "detail": detail, "uptime": uptime, "memory": memory,
        "actions": ["restart", "logs"],
    }


def service_rows(state_dir, values, orchestrator=None, environ=None, platform=None,
                 runtime=None, now=None):
    """Rows for the Services tab, from what this host can actually observe."""
    env = targets._env(environ)
    info = targets.detect(state_dir, env, platform)

    def actions(row, base, can_restart=True):
        """Add logs/restart where this runtime can do them, else a hint saying how."""
        row["actions"], hints = list(base), {}
        src = _log_source(state_dir, row["id"], env, platform, info, values)
        if "error" in src:
            hints["logs"] = src["hint"]
        else:
            row["actions"].append("logs")
        if row["id"] in targets.RESTART_NAMES:
            if can_restart:
                row["actions"].append("restart")
            else:
                hints["restart"] = _server_unreachable(row["id"], info, values,
                                                       "restart")[1]
        row["hints"] = {k: v for k, v in hints.items() if v}
        return row

    rows = [actions(core_row(runtime, info["label"], now), [])]
    db_key = ("db", str(values.get("DIYKEY_PG", "1")),
              str(values.get("DIYKEY_PG_SOCKET", "")))
    db_state, db_detail = _cached(db_key, lambda: database_state(values))
    unit_state = _cached("pg-unit", lambda: systemd._service_unit_state(systemd._SERVICE_UNITS["database"]))
    rows.append(actions({
        "id": "database", "name": "Search database",
        "note": "PostgreSQL with pgvector; Protect stores result and search rows here.",
        "state": db_state, "detail": db_detail + (f"; {unit_state}" if unit_state else ""),
    }, []))
    vlm = str(values.get("DIYKEY_VLM") or "off").strip()
    if vlm not in ("", "off"):
        state, detail = _cached(("vlm", vlm, str(values.get("DIYKEY_VLM_URL", ""))),
                                lambda: endpoint_state(values.get("DIYKEY_VLM_URL")))
        if vlm != "openai":
            state, detail = "local", vlm
        rows.append(actions({
            # Only an endpoint is a separate server; the other backends run in the core.
            "id": "vlm", "name": "Summary server" if vlm == "openai" else "Summary model",
            "note": "AI Summary and Deep Understanding.",
            "state": state, "detail": detail,
        }, ["test"], can_restart=False))
    stt = str(values.get("DIYKEY_STT") or "off").strip()
    if stt not in ("", "off"):
        state, detail = _cached(("stt", stt, str(values.get("DIYKEY_STT_URL", ""))),
                                lambda: endpoint_state(values.get("DIYKEY_STT_URL")))
        if stt == "mlx":
            state, detail = "local", stt
        rows.append(actions({
            "id": "stt", "name": "Speech model" if stt == "mlx" else "Speech server",
            "note": "Whisper transcription.",
            "state": state, "detail": detail,
        }, ["test"], can_restart=False))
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
        return os.path.join(launchd._instance_base(state_dir, environ), "logs", "diykey.log")
    return ""


def _loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _server_unreachable(name, info, values, action):
    """(error, hint) for a model server's log or restart. No runtime lets the key do
    either: Docker gives it no socket, and launchd and systemd don't run the servers."""
    what = _SERVER_NAMES[name]
    key = "DIYKEY_VLM" if name == "vlm" else "DIYKEY_STT"
    backend = str(values.get(key) or "").strip().lower()
    # speech_to_text treats every other value as off.
    if config.switched_off(backend) or (name == "stt" and backend not in ("mlx", "openai")):
        return f"{what} is off", ""
    if backend != "openai":
        return (f"{what} runs inside the key core ({backend})",
                "Restart the key core" if action == "restart" else "Read the key core's log")
    host, port = _url_host(values.get(f"{key}_URL"))
    if info["kind"] == "docker" and _loopback(host):
        verb = "logs -f" if action == "logs" else "restart"
        return ("The key has no Docker socket", f"docker compose {verb} {docker._COMPOSE[name]}")
    where = f"{host}:{port}" if host else "the host that runs it"
    if action == "logs":
        return f"{what} runs outside diy-key", f"Read its log on {where}"
    return f"{what} runs outside diy-key", f"Restart it on {where}"


def _pg_log_files(state_dir, env, platform):
    """PostgreSQL log files this runtime may have, the likeliest first."""
    paths = []
    explicit = (env.get("DIYKEY_PG_LOG") or "").strip()
    if explicit:
        paths.append(os.path.expanduser(explicit))
    if (platform or sys.platform) == "darwin":
        paths.append(os.path.join(launchd._instance_base(state_dir, env), "logs", "postgres.log"))
    else:
        found = glob.glob(_PG_LOG_GLOB)
        paths += sorted(found, key=lambda p: os.path.getmtime(p) if os.path.exists(p) else 0,
                        reverse=True)
    return paths


def _log_source(state_dir, name, env, platform, info, values):
    """Where this runtime can read a log: {"journal": unit} or {"file": path}, else
    {"error", "hint"} saying how to read it outside the key."""
    if name == "core":
        if info["kind"] == "systemd" and info["unit"] and targets._which("journalctl"):
            return {"journal": info["unit"]}
        path = _log_path(state_dir, env, platform)
        if path and os.path.exists(path):
            return {"file": path}
        if info["kind"] == "docker":
            return {"error": "Docker keeps the container's log; the key can't read it",
                    "hint": f"docker compose logs -f {docker._COMPOSE['core']}"}
        return {"error": "No log file on this target",
                "hint": "Run the key in the foreground, or set DIYKEY_LOG to its log file"}
    if name == "database":
        if config.switched_off(values.get("DIYKEY_PG")):
            return {"error": "The search database is off (DIYKEY_PG)", "hint": ""}
        if info["kind"] == "docker":
            return {"error": "Docker keeps the database's log; the key can't read it",
                    "hint": f"docker compose logs -f {docker._COMPOSE['database']}"}
        for path in _pg_log_files(state_dir, env, platform):
            if not os.path.exists(path):
                continue
            if os.access(path, os.R_OK):
                return {"file": path}
            return {"error": "PostgreSQL's log is not readable by the key's user",
                    "hint": f"sudo tail -n 100 {path}"}
        return {"error": "No PostgreSQL log found",
                "hint": "" if (platform or sys.platform) == "darwin"
                else "journalctl -u 'postgresql*'"}
    if name in _SERVER_NAMES:
        error, hint = _server_unreachable(name, info, values, "logs")
        return {"error": error, "hint": hint}
    return {"error": f"unknown log {name}", "hint": ""}


def logs(state_dir, name="core", lines=120, environ=None, platform=None, values=None):
    """The tail of one service's log, redacted: {ok, text, source}, or {ok: False, error,
    hint} where this runtime can't read it."""
    env = targets._env(environ)
    values = env if values is None else values
    try:
        lines = max(1, min(int(lines), 500))
    except (TypeError, ValueError):
        lines = 120
    info = targets.detect(state_dir, env, platform)
    src = _log_source(state_dir, name, env, platform, info, values)
    if "error" in src:
        return {"ok": False, "text": "", "source": "", **src}
    if "journal" in src:
        unit = src["journal"]
        command = f"journalctl -u {unit}"
        try:
            out = subprocess.run(["journalctl", "-u", unit, "-n", str(lines),
                                  "--no-pager", "-o", "cat"],
                                 capture_output=True, text=True, timeout=6)
        except (OSError, subprocess.SubprocessError) as e:
            return {"ok": False, "text": "", "source": command,
                    "error": f"journalctl failed: {e}", "hint": command}
        if out.returncode != 0:
            reason = (out.stderr or "").strip().splitlines()[:1] or ["journalctl failed"]
            return {"ok": False, "text": "", "source": command, "error": reason[0],
                    "hint": command}
        return {"ok": True, "text": config.redact(out.stdout[-64000:]), "source": command}
    path = src["file"]
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 64000))
            text = f.read().decode("utf-8", "replace")
    except OSError as e:
        return {"ok": False, "text": "", "source": path, "error": str(e),
                "hint": f"tail -n 100 {path}"}
    tail = "\n".join(text.splitlines()[-lines:])
    return {"ok": True, "text": config.redact(tail), "source": path}
