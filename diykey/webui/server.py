#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Local web console for one diy-key instance.

Five views cover the key's real state: Activity (tasks, queues, resources),
Services (core, database and model endpoints), Modules (every AI feature and its
settings), Models/endpoints and Settings. Settings are written to this target's diykey.env
through core/env_schema.py and targets/envfile.py, so the page behaves the same under systemd,
launchd and Docker.

Writes need the UI access token: DIYKEY_WEBUI_TOKEN, or else
<state-dir>/webui-token (0600, created on first start). Requests whose Host
header is a DNS name outside DIYKEY_WEBUI_HOSTS are refused, so a DNS-rebinding
page cannot reach the UI through the browser of someone on the LAN. Logs also
need the token because they can contain camera and person names, and without it the status and
activity leave out what a user typed or signed in with (camera names, search text, the ChatGPT
account, service addresses).
"""
import argparse
import html
import os
import secrets
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib import parse as urlparse
from diykey.webui import access  # noqa: E402
from diykey.webui import cloud_api  # noqa: E402
from diykey.webui import convert_api  # noqa: E402
from diykey.webui import responses  # noqa: E402
from diykey.webui import status_api  # noqa: E402
import logging
from diykey.core import config
from diykey.host import activity
from diykey.webui import cameras
from diykey.core import features
from diykey.targets import envfile
from diykey.library import store
from diykey.orchestrator import settings
from diykey import targets

log = logging.getLogger("diykey.webui")


_HERE = os.path.dirname(os.path.abspath(__file__))


def make_handler(state_dir, hostname, device_id, diykey_cfg, page, *, ui_token,
                 extra_hosts=(), environ=None, platform=None, assets=None):
    if not ui_token:
        raise ValueError("ui_token is required")
    assets = responses.load_assets() if assets is None else assets
    extra_hosts = tuple(h.strip().lower() for h in extra_hosts if h.strip())
    environ = os.environ if environ is None else environ

    class Handler(BaseHTTPRequestHandler):
        server_version = "diykey-webui/2"

        def log_message(self, fmt, *args):
            log.info("%s - %s", self.address_string(), fmt % args)

        def _host_ok(self):
            if access._host_allowed(self.headers.get("Host"), extra_hosts):
                return True
            responses._json(self, 421, {"error": "unexpected Host header"})
            return False

        def _ui_token_ok(self):
            supplied = self.headers.get("X-UI-Token", "")
            return secrets.compare_digest(supplied.encode(), ui_token.encode())

        def _require_write_auth(self):
            if not self._check_token(self.headers.get("X-CSRF-Token", "")):
                responses._json(self, 403, {"error": "invalid CSRF token"})
                return False
            if not self._ui_token_ok():
                responses._json(self, 401, {"error": "access token required"})
                return False
            return True

        def _check_token(self, token):
            return access._check_token(token)

        def do_GET(self):
            if not self._host_ok():
                return
            parsed = urlparse.urlsplit(self.path)
            if parsed.path.startswith("/api/models"):  # model library block below
                self._models_get(parsed)
                return
            if parsed.path == "/api/status":
                try:
                    body = status_api.build_status(state_dir, hostname, device_id, diykey_cfg,
                                        environ, platform)
                except Exception:  # noqa: BLE001 - one broken probe must not kill the page
                    log.exception("status build failed")
                    responses._json(self, 500, {"error": "status unavailable; see the service log"})
                    return
                full = self._ui_token_ok()
                responses._json(self, 200, {**(body if full else status_api.redact(body)),
                                            "redacted": not full})
                return
            if parsed.path == "/api/activity":
                query = urlparse.parse_qs(parsed.query)
                words = lambda name: [w for w in (query.get(name) or [""])[0].split(",") if w]
                events = activity.find(state_dir, caps=words("caps"), kinds=words("kinds"),
                                       failed=(query.get("failed") or [""])[0] == "1",
                                       limit=(query.get("limit") or ["40"])[0])
                full = self._ui_token_ok()
                responses._json(self, 200, {"events": events if full else status_api.redact_events(events),
                                            "redacted": not full})
                return
            if parsed.path == "/api/logs":
                if not self._ui_token_ok():
                    responses._json(self, 401, {"error": "access token required"})
                    return
                query = urlparse.parse_qs(parsed.query)
                name = (query.get("name") or ["core"])[0]
                if name not in targets.services.LOG_NAMES:
                    responses._json(self, 400, {"ok": False, "error": "unknown log"})
                    return
                try:
                    lines = int((query.get("lines") or ["120"])[0])
                except ValueError:
                    lines = 120
                values = status_api._effective_values(targets.detect(
                    state_dir, environ, platform)["env_file"], environ)[0]
                out = targets.services.logs(state_dir, name, lines, environ, platform, values)
                responses._json(self, 200 if out["ok"] else 409, out)
                return
            if parsed.path in ("/", "/index.html"):
                token = access._new_token()
                body = (page.replace("{{CSRF}}", token)
                            .replace("{{HOSTNAME}}", html.escape(hostname))).encode()
                responses._send(self, 200, body, "text/html; charset=utf-8")
                return
            if parsed.path.lstrip("/") in assets:
                body, content_type = assets[parsed.path.lstrip("/")]
                responses._send(self, 200, body, content_type)
                return
            if parsed.path.startswith("/fonts/"):
                responses._send_font(self, parsed.path[len("/fonts/"):])
                return
            if parsed.path == "/favicon.ico":
                responses._send(self, 204, b"", "image/x-icon")
                return
            if convert_api.convert_get(self, parsed.path, state_dir, environ, platform):
                return
            responses._json(self, 404, {"error": "not found"})

        def do_POST(self):
            if not self._host_ok():
                return
            path = urlparse.urlsplit(self.path).path
            if path.startswith("/api/models/"):  # model library block below
                self._models_post(path)
                return
            if path == "/api/env/preview":
                # Writes nothing, so it needs only the page token: someone without the
                # access token can still copy the lines into a read-only diykey.env.
                if not self._check_token(self.headers.get("X-CSRF-Token", "")):
                    responses._json(self, 403, {"error": "invalid CSRF token"})
                    return
            elif not self._require_write_auth():
                return
            if path == "/api/unlock":
                # Auth above is the whole check: the page asks before it stores a token.
                responses._json(self, 200, {"ok": True})
                return
            if convert_api.convert_post(self, path, state_dir, environ, platform):
                return
            body, error = responses._read_body(self)
            if error:
                responses._json(self, 413 if "large" in error else 400, {"error": error})
                return
            if path == "/api/env/preview":
                try:
                    incoming = responses._incoming_values(body)
                except envfile.EnvError as e:
                    responses._json(self, 400, {"error": str(e)})
                    return
                target = targets.detect(state_dir, environ, platform)
                values = status_api._effective_values(target["env_file"], environ)[0]
                responses._json(self, 200, features.preview(values, incoming))
                return
            if path == "/api/config/clear":
                settings.clear(state_dir)
                responses._json(self, 200, {"ok": True, "summary": settings.summary(state_dir)})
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
                    responses._json(self, 400, {"error": err, "summary": settings.summary(state_dir)})
                    return
                responses._json(self, 200, {"ok": True, "summary": settings.summary(state_dir)})
                return
            if path == "/api/env":
                try:
                    incoming = responses._incoming_values(body)
                    target = targets.detect(state_dir, environ, platform)
                    if not target["env_writable"]:
                        responses._json(self, 409, {"error": target["note"]})
                        return
                    changed, backup = envfile.write(
                        target["env_file"], incoming, mark_cleared=target["kind"] == "docker")
                except envfile.EnvError as e:
                    responses._json(self, 400, {"error": str(e)})
                    return
                except OSError as e:
                    responses._json(self, 500, {"error": f"cannot write the settings file: {e}"})
                    return
                out = {"ok": True, "changed": changed, "backup": backup}
                if body.get("restart") and changed:
                    out["restart"] = targets.restart(state_dir, environ, platform)
                responses._json(self, 200, out)
                return
            if path == "/api/cloud" or path.startswith("/api/cloud/"):
                responses._json(self, *cloud_api.cloud_post(path, body, state_dir))
                return
            if path == "/api/cameras":
                try:
                    cameras.rename(state_dir, body.get("id"), body.get("name", ""))
                except ValueError as e:
                    responses._json(self, 400, {"ok": False, "error": str(e)})
                    return
                except OSError as e:
                    responses._json(self, 500, {"ok": False, "error": f"cannot save the name: {e}"})
                    return
                responses._json(self, 200, {"ok": True})
                return
            if path == "/api/restart":
                service = str(body.get("service") or "core")
                if service not in targets.RESTART_NAMES:
                    responses._json(self, 400, {"ok": False, "error": "unknown service"})
                    return
                values = status_api._effective_values(targets.detect(
                    state_dir, environ, platform)["env_file"], environ)[0]
                out = targets.restart(state_dir, environ, platform, service=service,
                                      values=values)
                if "error" in out:
                    responses._json(self, 409, {"ok": False, "error": out["error"],
                                      "hint": out["hint"]})
                    return
                responses._json(self, 200, {"ok": True, "restart": out})
                return
            if path == "/api/test":
                kind = str(body.get("kind") or "").strip()
                value = str(body.get("value") or "").strip()
                if kind in ("vlm", "stt"):
                    responses._json(self, 200, targets.services.test_endpoint(value))
                elif kind == "path":
                    responses._json(self, 200, targets.services.test_path(value))
                elif kind == "database":
                    state, detail = targets.services.database_state(
                        status_api._effective_values(targets.detect(
                            state_dir, environ, platform)["env_file"], environ)[0])
                    responses._json(self, 200, {"ok": state == "reachable",
                                      "detail": detail, "state": state})
                else:
                    responses._json(self, 400, {"error": "unknown test"})
                return
            if path == "/api/activity/clear":
                activity.clear(state_dir)
                responses._json(self, 200, {"ok": True})
                return
            responses._json(self, 404, {"error": "not found"})

        # ---- model library (library/store.py, library/model_kinds.py) ----

        def _models_args(self):
            target = targets.detect(state_dir, environ, platform)
            return {"environ": environ, "runtime": status_api.read_runtime(state_dir),
                    "docker": target["kind"] == "docker"}, target["env_file"]

        def _models_get(self, parsed):
            args, env_file = self._models_args()
            if parsed.path == "/api/models":
                responses._json(self, 200, store.listing(state_dir, env_file, **args))
            elif parsed.path == "/api/models/servers":
                responses._json(self, 200, store.servers(store.saved_values(env_file,
                                                                            environ)))
            else:
                responses._json(self, 404, {"ok": False, "error": "not found"})

        def _models_post(self, path):
            if path not in ("/api/models/upload", "/api/models/delete"):
                responses._json(self, 404, {"ok": False, "error": "not found"})
                return
            if not self._require_write_auth():
                self.close_connection = True
                return
            args, env_file = self._models_args()
            try:
                if path == "/api/models/upload":
                    query = urlparse.parse_qs(urlparse.urlsplit(self.path).query)
                    try:
                        length = int(self.headers.get("Content-Length") or 0)
                    except ValueError:
                        length = 0
                    # The body streams to disk; MAX_BODY applies to JSON routes only.
                    result = store.upload(
                        self.rfile, length, (query.get("kind") or [""])[0],
                        (query.get("name") or [""])[0], state_dir,
                        environ=environ, docker=args["docker"])
                    if not result.get("existing"):
                        activity.record(state_dir, "importModel",
                                        detail=result.get("name") or result.get("id") or "",
                                        capability_name="model")
                    responses._json(self, 200, result)
                    return
                body, error = responses._read_body(self)
                if error:
                    responses._json(self, 413 if "large" in error else 400, {"ok": False, "error": error})
                    return
                model_id = body.get("id")
                result = store.delete(state_dir, env_file, model_id,
                                      pending=body.get("pending"), **args)
                activity.record(state_dir, "deleteModel", detail=str(model_id or ""),
                                capability_name="model")
                responses._json(self, 200, result)
            except store.ModelError as e:
                # An upload refused before its body was read leaves the body on the socket.
                self.close_connection = True
                responses._json(self, e.status, {"ok": False, "error": str(e)})
            except OSError as e:
                self.close_connection = True
                log.warning("model library: %s failed: %s", path, e)
                responses._json(self, 500, {"ok": False, "error": f"the library folder failed: {e}"})

        # ---- end of the model library block ----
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

    if not access._is_loopback(args.bind) and os.environ.get("DIYKEY_WEBUI_ALLOW_REMOTE") != "1":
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
        ui_token = access.load_ui_token(state_dir)
    except OSError as e:
        log.error("web UI cannot read or create its access token: %s", e)
        return 1
    if not os.environ.get("DIYKEY_WEBUI_TOKEN"):
        log.info("web UI: the access code for saving settings is in %s",
                 os.path.join(state_dir, access.TOKEN_FILE))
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
