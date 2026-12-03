#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Small local web UI for a diy-key instance.

Shows resource usage, adoption and runtime queues, and lets the operator save
the diy-orchestrator endpoint and keys. The form writes
<state-dir>/orchestrator.json (0600); the reporter reloads it on its next
cycle. Keys are never sent back to the browser.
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
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _path in (_ROOT, _HERE, os.path.join(_ROOT, "stage3_wss"),
              os.path.join(_ROOT, "stage6_orchestrator")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from core import config  # noqa: E402
import payload  # noqa: E402
import settings  # noqa: E402
import system_stats  # noqa: E402

log = logging.getLogger("orchestrator-webui")
MAX_BODY = 64 << 10
CSRF_TOKENS = set()
CSRF_LOCK = threading.Lock()


def _new_token():
    token = secrets.token_urlsafe(24)
    with CSRF_LOCK:
        if len(CSRF_TOKENS) >= 64:
            CSRF_TOKENS.clear()
        CSRF_TOKENS.add(token)
    return token


def _check_token(token):
    with CSRF_LOCK:
        return token in CSRF_TOKENS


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


def build_status(state_dir, hostname, device_id, diykey_cfg):
    runtime = read_runtime(state_dir)
    now = datetime.now(timezone.utc)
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
        "metrics": metrics,
        "queues": queues if isinstance(queues, dict) else {},
        "models": models if isinstance(models, list) else [],
        "orchestrator": {
            **settings.summary(state_dir),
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


def make_handler(state_dir, hostname, device_id, diykey_cfg, page):
    class Handler(BaseHTTPRequestHandler):
        server_version = "diykey-webui/1"

        def log_message(self, fmt, *args):
            log.info("%s - %s", self.address_string(), fmt % args)

        def do_GET(self):
            if self.path == "/api/status":
                _json(self, 200, build_status(state_dir, hostname, device_id, diykey_cfg))
                return
            if self.path in ("/", "/index.html"):
                token = _new_token()
                body = (page.replace("{{CSRF}}", token)
                            .replace("{{HOSTNAME}}", html.escape(hostname))).encode()
                _send(self, 200, body, "text/html; charset=utf-8")
                return
            if self.path == "/favicon.ico":
                _send(self, 204, b"", "image/x-icon")
                return
            _json(self, 404, {"error": "not found"})

        def do_POST(self):
            if not _check_token(self.headers.get("X-CSRF-Token", "")):
                _json(self, 403, {"error": "invalid CSRF token"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length < 0 or length > MAX_BODY:
                _json(self, 413, {"error": "request body too large"})
                return
            raw = self.rfile.read(length)
            if self.path == "/api/config/clear":
                settings.clear(state_dir)
                _json(self, 200, {"ok": True, "summary": settings.summary(state_dir)})
                return
            if self.path != "/api/config":
                _json(self, 404, {"error": "not found"})
                return
            try:
                form = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                _json(self, 400, {"error": "invalid JSON"})
                return
            if not isinstance(form, dict):
                _json(self, 400, {"error": "invalid form"})
                return
            _, err = settings.save(
                state_dir,
                endpoint=form.get("endpoint", ""),
                report_key=form.get("report_key", ""),
                control_key=form.get("control_key", ""),
                interval=form.get("interval", settings.DEFAULT_INTERVAL),
                ca=form.get("ca", ""),
                clear_control_key=bool(form.get("clear_control_key")),
            )
            if err:
                _json(self, 400, {"error": err, "summary": settings.summary(state_dir)})
                return
            _json(self, 200, {"ok": True, "summary": settings.summary(state_dir)})
    return Handler


def main():
    cfg = config.load_config_and_logging(sys.argv[1:])
    ap = argparse.ArgumentParser(description=__doc__)
    config.add_common_flags(ap)
    ap.add_argument("--state-dir", default=None)
    ap.add_argument("--hostname", default=cfg["hostname"])
    ap.add_argument("--device-id", default=cfg["device_id"])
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
    page_path = os.path.join(_HERE, "webui.html")
    with open(page_path, encoding="utf-8") as f:
        page = f.read()

    handler = make_handler(state_dir, args.hostname, args.device_id, cfg, page)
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
