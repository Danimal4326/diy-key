# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sending the page, its files and JSON, and reading request bodies, with the security headers
every response carries."""
import json
import os
from diykey.core import env_schema
from diykey.targets import envfile

# The page, its files and fonts sit next to this module.
_HERE = os.path.dirname(os.path.abspath(__file__))


MAX_BODY = 128 << 10


def _send(handler, status, body, content_type="application/json"):
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.send_header("X-Frame-Options", "DENY")
    handler.send_header("Referrer-Policy", "no-referrer")
    handler.send_header(
        "Content-Security-Policy",
        "default-src 'none'; style-src 'self' 'unsafe-inline'; script-src 'self'; "
        "connect-src 'self'; img-src 'self' data:; font-src 'self'; base-uri 'none'; "
        "form-action 'self'; frame-ancestors 'none'")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


# The page's stylesheet and scripts: separate files, so the CSP allows no inline script. Read once
# at start, like the page itself.
ASSETS = {"webui.css": "text/css; charset=utf-8", "webui-mode.js": "text/javascript; charset=utf-8"}
# The page script is ES modules in js/ (js/main.js is the entry point); each is served by its
# exact name, so nothing else in the folder tree can be read this way.
JS_DIR = os.path.join(_HERE, "js")


def load_assets():
    """{url path without the leading slash: (body, content type)}, read once at start."""
    out = {}
    for name, content_type in ASSETS.items():
        with open(os.path.join(_HERE, name), "rb") as f:
            out[name] = (f.read(), content_type)
    for name in sorted(os.listdir(JS_DIR)):
        if name.endswith(".js"):
            with open(os.path.join(JS_DIR, name), "rb") as f:
                out["js/" + name] = (f.read(), "text/javascript; charset=utf-8")
    return out


# The page's fonts ship with it (SIL OFL, see fonts/OFL-*.txt): the key runs on the LAN and
# must not fetch anything from outside to draw its page.
FONT_DIR = os.path.join(_HERE, "fonts")


FONTS = frozenset({"Geist.woff2", "GeistMono.woff2", "IBMPlexSans.woff2",
                   "IBMPlexMono-400.woff2", "IBMPlexMono-500.woff2", "IBMPlexMono-600.woff2"})


def _send_font(handler, name):
    """One of FONTS; anything else is 404, so no other file can be read this way."""
    body = None
    if name in FONTS:
        try:
            with open(os.path.join(FONT_DIR, name), "rb") as f:
                body = f.read()
        except OSError:
            pass
    if body is None:
        _json(handler, 404, {"error": "not found"})
        return
    handler.send_response(200)
    handler.send_header("Content-Type", "font/woff2")
    handler.send_header("Cache-Control", "max-age=604800")
    handler.send_header("X-Content-Type-Options", "nosniff")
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
        spec = env_schema.SETTINGS.get(key)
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
