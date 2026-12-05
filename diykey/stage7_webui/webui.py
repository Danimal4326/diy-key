#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Local web console for one diy-key instance.

Five views cover the key's real state: Activity (tasks, queues, resources),
Services (core, database and model endpoints), Modules (every AI feature and its
settings), Models/endpoints and Settings. Settings are written to this target's diykey.env
through catalog.py and envfile.py, so the page behaves the same under systemd,
launchd and Docker.

Writes need the UI access token: DIYKEY_WEBUI_TOKEN, or else
<state-dir>/webui-token (0600, created on first start). Requests whose Host
header is a DNS name outside DIYKEY_WEBUI_HOSTS are refused, so a DNS-rebinding
page cannot reach the UI through the browser of someone on the LAN. Logs also
need the token because they can contain camera and person names.
"""
import argparse
import html
import ipaddress
import json
import logging
import os
import secrets
import signal
import sys
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib import parse as urlparse

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _path in (_ROOT, _HERE, os.path.join(_ROOT, "stage3_wss"),
              os.path.join(_ROOT, "stage6_orchestrator")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from core import config  # noqa: E402
import activity  # noqa: E402
import catalog  # noqa: E402
import envfile  # noqa: E402
import payload  # noqa: E402
import settings  # noqa: E402
import system_stats  # noqa: E402
import targets  # noqa: E402

log = logging.getLogger("orchestrator-webui")
MAX_BODY = 128 << 10
CSRF_MAX = 256
CSRF_TOKENS = OrderedDict()
CSRF_LOCK = threading.Lock()
TOKEN_FILE = "webui-token"
# The live feed is a tail, not a log view; counters and stage averages still use
# the whole counter window inside activity.read.
ACTIVITY_FEED_LIMIT = 15

COUNTER_LABELS = [
    ("tags", "Events tagged"),
    ("describe", "Descriptions"),
    ("verify", "Verifications"),
    ("search", "Searches"),
    ("faces", "Face tasks"),
    ("speech", "Speech"),
]


def _new_token():
    """Issue a page token; the oldest is dropped once CSRF_MAX are live, so page
    loads by someone else cannot flush the operator's token all at once."""
    token = secrets.token_urlsafe(24)
    with CSRF_LOCK:
        CSRF_TOKENS[token] = True
        while len(CSRF_TOKENS) > CSRF_MAX:
            CSRF_TOKENS.popitem(last=False)
    return token


def _check_token(token):
    with CSRF_LOCK:
        return token in CSRF_TOKENS


def load_ui_token(state_dir):
    """DIYKEY_WEBUI_TOKEN, else <state-dir>/webui-token, created (0600) when missing."""
    env = (os.environ.get("DIYKEY_WEBUI_TOKEN") or "").strip()
    if env:
        return env
    path = os.path.join(state_dir, TOKEN_FILE)
    try:
        with open(path) as f:
            token = f.read().strip()
        if token:
            return token
    except FileNotFoundError:
        pass
    token = secrets.token_urlsafe(24)
    os.makedirs(state_dir, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(token + "\n")
    return token


def _host_allowed(host_header, extra_hosts=()):
    """Accept an IP literal, localhost, or a name listed in extra_hosts. A DNS
    rebinding attack always arrives with the attacker's DNS name in Host."""
    host = (host_header or "").strip().lower()
    if not host:
        return False
    if host.startswith("["):
        host = host[1:host.find("]")] if "]" in host else ""
    elif host.count(":") == 1:
        host = host.rsplit(":", 1)[0]
    if host == "localhost" or host in extra_hosts:
        return True
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def _is_loopback(bind):
    if bind in ("localhost", "::1"):
        return True
    try:
        return ipaddress.ip_address(bind).is_loopback
    except ValueError:
        return False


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
    for key in catalog.SETTINGS:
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
            present = catalog.as_bool(raw, bool(spec["default"]))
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
    models = runtime.get("models") if isinstance(runtime, dict) else []
    age = payload.runtime_age(runtime, now)
    target = targets.detect(state_dir, environ, platform)
    values, file_values, env_error = _effective_values(target["env_file"], environ)
    pending = sorted(key for key, value in file_values.items()
                     if key in catalog.SETTINGS
                     and str(value) != str(environ.get(key, "")))
    target["pending"] = len(pending)
    target["pending_keys"] = pending[:40]
    modules = catalog.describe_modules(values)
    system = _setting_rows(catalog.SYSTEM, values, file_values, environ)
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
    services = targets.service_rows(state_dir, values, orchestrator=orchestrator,
                                     environ=environ, platform=platform)
    return {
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
        "queues": queues if isinstance(queues, dict) else {},
        "models": models if isinstance(models, list) else [],
        "modules": modules,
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


def _send(handler, status, body, content_type="application/json"):
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.send_header("X-Frame-Options", "DENY")
    handler.send_header("Referrer-Policy", "no-referrer")
    handler.send_header(
        "Content-Security-Policy",
        "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
        "connect-src 'self'; img-src 'self' data:; base-uri 'none'; "
        "form-action 'self'; frame-ancestors 'none'")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _json(handler, status, obj):
    _send(handler, status, json.dumps(obj).encode())


def _read_body(handler):
    try:
        length = int(handler.headers.get("Content-Length", "0"))
    except ValueError:
        length = 0
    if length < 0 or length > MAX_BODY:
        return None, "request body too large"
    raw = handler.rfile.read(length)
    if not raw:
        return {}, ""
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        return None, "invalid JSON"
    if not isinstance(body, dict):
        return None, "invalid form"
    return body, ""


def _incoming_values(form):
    """Drop blank secrets (keep the stored one); null clears a key."""
    raw = form.get("values")
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise envfile.EnvError("values must be an object")
    incoming = {}
    for key, value in raw.items():
        spec = catalog.SETTINGS.get(key)
        if spec is None:
            raise envfile.EnvError(f"unknown setting {key}")
        if spec["secret"]:
            if value is None:
                incoming[key] = ""
            elif str(value) == "":
                continue
            else:
                incoming[key] = value
        else:
            incoming[key] = value
    return incoming


def make_handler(state_dir, hostname, device_id, diykey_cfg, page, *, ui_token,
                 extra_hosts=(), environ=None, platform=None):
    if not ui_token:
        raise ValueError("ui_token is required")
    extra_hosts = tuple(h.strip().lower() for h in extra_hosts if h.strip())
    environ = os.environ if environ is None else environ

    class Handler(BaseHTTPRequestHandler):
        server_version = "diykey-webui/2"

        def log_message(self, fmt, *args):
            log.info("%s - %s", self.address_string(), fmt % args)

        def _host_ok(self):
            if _host_allowed(self.headers.get("Host"), extra_hosts):
                return True
            _json(self, 421, {"error": "unexpected Host header"})
            return False

        def _ui_token_ok(self):
            supplied = self.headers.get("X-UI-Token", "")
            return secrets.compare_digest(supplied.encode(), ui_token.encode())

        def _require_write_auth(self):
            if not self._check_token(self.headers.get("X-CSRF-Token", "")):
                _json(self, 403, {"error": "invalid CSRF token"})
                return False
            if not self._ui_token_ok():
                _json(self, 401, {"error": "access token required"})
                return False
            return True

        def _check_token(self, token):
            return _check_token(token)

        def do_GET(self):
            if not self._host_ok():
                return
            parsed = urlparse.urlsplit(self.path)
            if parsed.path == "/api/status":
                try:
                    body = build_status(state_dir, hostname, device_id, diykey_cfg,
                                        environ, platform)
                except Exception:  # noqa: BLE001 - one broken probe must not kill the page
                    log.exception("status build failed")
                    _json(self, 500, {"error": "status unavailable; see the service log"})
                    return
                _json(self, 200, body)
                return
            if parsed.path == "/api/logs":
                if not self._ui_token_ok():
                    _json(self, 401, {"error": "access token required"})
                    return
                query = urlparse.parse_qs(parsed.query)
                name = (query.get("name") or ["core"])[0]
                try:
                    lines = int((query.get("lines") or ["120"])[0])
                except ValueError:
                    lines = 120
                _json(self, 200, targets.logs(state_dir, name, lines, environ, platform))
                return
            if parsed.path in ("/", "/index.html"):
                token = _new_token()
                body = (page.replace("{{CSRF}}", token)
                            .replace("{{HOSTNAME}}", html.escape(hostname))).encode()
                _send(self, 200, body, "text/html; charset=utf-8")
                return
            if parsed.path == "/favicon.ico":
                _send(self, 204, b"", "image/x-icon")
                return
            _json(self, 404, {"error": "not found"})

        def do_POST(self):
            if not self._host_ok():
                return
            if not self._require_write_auth():
                return
            body, error = _read_body(self)
            if error:
                _json(self, 413 if "large" in error else 400, {"error": error})
                return
            path = urlparse.urlsplit(self.path).path
            if path == "/api/config/clear":
                settings.clear(state_dir)
                _json(self, 200, {"ok": True, "summary": settings.summary(state_dir)})
                return
            if path == "/api/config":
                _, err = settings.save(
                    state_dir,
                    endpoint=body.get("endpoint", ""),
                    report_key=body.get("report_key", ""),
                    control_key=body.get("control_key", ""),
                    interval=body.get("interval", settings.DEFAULT_INTERVAL),
                    ca=body.get("ca", ""),
                    clear_control_key=bool(body.get("clear_control_key")),
                )
                if err:
                    _json(self, 400, {"error": err, "summary": settings.summary(state_dir)})
                    return
                _json(self, 200, {"ok": True, "summary": settings.summary(state_dir)})
                return
            if path == "/api/env":
                try:
                    incoming = _incoming_values(body)
                    target = targets.detect(state_dir, environ, platform)
                    if not target["env_writable"]:
                        _json(self, 409, {"error": target["note"]})
                        return
                    changed, backup = envfile.write(target["env_file"], incoming)
                except envfile.EnvError as e:
                    _json(self, 400, {"error": str(e)})
                    return
                except OSError as e:
                    _json(self, 500, {"error": f"cannot write the settings file: {e}"})
                    return
                out = {"ok": True, "changed": changed, "backup": backup}
                if body.get("restart") and changed:
                    out["restart"] = targets.restart(state_dir, environ, platform)
                _json(self, 200, out)
                return
            if path == "/api/restart":
                _json(self, 200, {"ok": True,
                                  "restart": targets.restart(state_dir, environ, platform)})
                return
            if path == "/api/test":
                kind = str(body.get("kind") or "").strip()
                value = str(body.get("value") or "").strip()
                if kind in ("vlm", "stt"):
                    _json(self, 200, targets.test_endpoint(value))
                elif kind == "path":
                    _json(self, 200, targets.test_path(value))
                elif kind == "database":
                    state, detail = targets.database_state(
                        _effective_values(targets.detect(
                            state_dir, environ, platform)["env_file"], environ)[0])
                    _json(self, 200, {"ok": state == "reachable",
                                      "detail": detail, "state": state})
                else:
                    _json(self, 400, {"error": "unknown test"})
                return
            if path == "/api/activity/clear":
                activity.clear(state_dir)
                _json(self, 200, {"ok": True})
                return
            _json(self, 404, {"error": "not found"})
    return Handler


def main():
    cfg = config.load_config_and_logging(sys.argv[1:])
    ap = argparse.ArgumentParser(description=__doc__)
    config.add_common_flags(ap)
    ap.add_argument("--state-dir", default=None)
    ap.add_argument("--hostname", default=cfg["hostname"])
    ap.add_argument("--device-id", default=cfg["device_id"])
    ap.add_argument("--env-file", default=os.environ.get("DIYKEY_ENV_FILE"))
    ap.add_argument("--bind", default=os.environ.get("DIYKEY_WEBUI_BIND", "127.0.0.1"))
    try:
        default_port = int(os.environ.get("DIYKEY_WEBUI_PORT", "8091"))
    except ValueError:
        log.error("DIYKEY_WEBUI_PORT must be an integer")
        return 2
    ap.add_argument("--port", type=int, default=default_port)
    args = ap.parse_args()

    if not _is_loopback(args.bind) and os.environ.get("DIYKEY_WEBUI_ALLOW_REMOTE") != "1":
        log.error("refusing non-loopback bind %s; set DIYKEY_WEBUI_ALLOW_REMOTE=1 "
                  "on a trusted network", args.bind)
        return 2

    state_dir = config.resolve_state_dir(args.state_dir)
    if args.env_file:
        os.environ["DIYKEY_ENV_FILE"] = args.env_file
    page_path = os.path.join(_HERE, "webui.html")
    with open(page_path, encoding="utf-8") as f:
        page = f.read()

    try:
        ui_token = load_ui_token(state_dir)
    except OSError as e:
        log.error("web UI cannot read or create its access token: %s", e)
        return 1
    if not os.environ.get("DIYKEY_WEBUI_TOKEN"):
        log.info("web UI: the access code for saving settings is in %s",
                 os.path.join(state_dir, TOKEN_FILE))
    extra_hosts = (os.environ.get("DIYKEY_WEBUI_HOSTS") or "").split(",")
    handler = make_handler(state_dir, args.hostname, args.device_id, cfg, page,
                           ui_token=ui_token, extra_hosts=extra_hosts)
    try:
        server = ThreadingHTTPServer((args.bind, args.port), handler)
    except OSError as e:
        log.error("web UI cannot bind %s:%d: %s", args.bind, args.port, e)
        return 1
    server.daemon_threads = True
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(
        target=server.shutdown, daemon=True).start())
    log.info("web UI on http://%s:%d", args.bind, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
