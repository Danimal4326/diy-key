# SPDX-License-Identifier: AGPL-3.0-or-later
"""A local detector service for the key and diy-port.

The key owns the loaded detector. It serves RGB frames over a Unix socket so diy-port can
share the same model and NPU context instead of loading its own copy. The key still calls its
own RamTagger directly; the socket is for other local daemons.

Wire format:
  request:  u32 header length | JSON header | width * height * 3 RGB bytes
  response: u32 body length | JSON {"detections": [{"label", "score", "box": [x1,y1,x2,y2]}]}

The service is deliberately small. It does not load RAM++, run face or LPR models, or expose
model management; it shares the object detector only.
"""
import atexit
import json
import logging
import os
import socket
import socketserver
import struct
import threading
import time
from http.client import HTTPException
from urllib import error, request as urlrequest

import cv2
import numpy as np

from diykey.core import urls

log = logging.getLogger("diykey.modeld")

MAX_HEADER = 4096
MAX_FRAME = 64 << 20
DEFAULT_SOCKET = "/run/diy-modeld.sock"
_server = None
_thread = None
_path = None
_lock = threading.Lock()


def mode():
    """auto (discover), local (start here), remote (configured URL), off (no sharing)."""
    raw = (os.environ.get("DIYKEY_MODELD_MODE") or "auto").strip().lower()
    if raw not in ("auto", "local", "remote", "off"):
        log.warning("unknown DIYKEY_MODELD_MODE %r; using auto", raw)
        return "auto"
    if raw == "auto" and os.environ.get("DIYKEY_MODELD") == "0":
        return "off"
    return raw


def http_url():
    return (os.environ.get("DIYKEY_MODELD_URL") or "").strip()


def fallback_local():
    return (os.environ.get("DIYKEY_MODELD_FALLBACK") or "").strip().lower() == "local"


def remote_token():
    return (os.environ.get("DIYKEY_MODELD_TOKEN")
            or os.environ.get("DIY_MODELD_TOKEN") or "").strip()


def _http_headers(image_rgb):
    return {
        "Content-Type": "application/octet-stream",
        "X-Frame-Width": str(image_rgb.shape[1]),
        "X-Frame-Height": str(image_rgb.shape[0]),
        "X-Frame-Format": "rgb24",
    }


def http_healthy(url, timeout=1.5):
    """True when /health answers with this service's JSON, not just any HTTP server."""
    if not url:
        return False
    try:
        with urls.urlopen_no_redirect(url.rstrip("/") + "/health", timeout) as resp:
            body = json.loads(resp.read())
    except (OSError, ValueError, HTTPException):
        return False  # nothing there, or something that isn't this service
    if not isinstance(body, dict) or body.get("ok") is not True:
        return False
    service = body.get("service")
    api = body.get("api")
    if service is None and api is None:
        return True  # legacy key-bundled modeld
    if service != "diy-inference" or type(api) is not int or api != 1:
        return False
    return True


def _socket_healthy(path, timeout=0.3):
    if not path or not os.path.exists(path):
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(timeout)
            conn.connect(path)
        return True
    except OSError:
        return False


def discover(wait=None):
    """Find an existing daemon for auto mode. Returns (kind, value) or None.

    In Docker, retry briefly so a separate inference stack can finish starting. On bare
    metal, check once; the local daemon starts immediately when none is found.
    """
    if wait is None:
        wait = 10.0 if os.path.exists("/.dockerenv") else 0.0
    deadline = time.monotonic() + wait
    while True:
        configured = http_url()
        if configured and http_healthy(configured, timeout=0.5):
            return "url", configured
        for candidate in ("http://inference:8090", "http://inference:8091", "http://inference:8092",
                          "http://host.docker.internal:8090",
                          "http://127.0.0.1:8090", "http://127.0.0.1:8091", "http://127.0.0.1:8092",
                          "http://diy-inference:8090", "http://diy-inference:8091", "http://diy-inference:8092"):
            if http_healthy(candidate, timeout=0.5):
                return "url", candidate
        path = (os.environ.get("DIYKEY_MODELD_SOCKET") or DEFAULT_SOCKET).strip()
        # Never our own socket: the served detector would forward to itself.
        if path != _path and _socket_healthy(path):
            return "socket", path
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(0.5, remaining))


def finder(mode_name):
    """How RamTagger looks for a daemon in this mode, or None when it never uses one."""
    if mode_name == "auto":
        return lambda: discover(wait=0)
    if mode_name == "remote":
        url = http_url()
        if url:
            return lambda: ("url", url) if http_healthy(url) else None
    return None


def http_request(url, image_rgb, *, token=None, timeout=30.0):
    """POST RGB bytes to /infer and return the detections list."""
    image_rgb = np.ascontiguousarray(image_rgb, dtype=np.uint8)
    headers = _http_headers(image_rgb)
    if token is None:
        configured = http_url().rstrip("/")
        token = remote_token() if configured and url.rstrip("/") == configured else ""
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urlrequest.Request(url.rstrip("/") + "/infer", data=image_rgb.tobytes(),
                             headers=headers, method="POST")
    try:
        with urls.urlopen_no_redirect(req, timeout) as resp:
            body = json.loads(resp.read())
    except error.HTTPError as e:
        raise OSError(e.read().decode("utf-8", "replace") or str(e)) from e
    if not isinstance(body, dict):
        raise OSError("modeld: unexpected answer")
    if "error" in body:
        raise OSError(body["error"])
    return body.get("detections") or []


def _recv_exact(conn, size):
    chunks = []
    while size:
        block = conn.recv(min(size, 1 << 20))
        if not block:
            raise ConnectionError("modeld: connection closed")
        chunks.append(block)
        size -= len(block)
    return b"".join(chunks)


def _send_all(conn, data):
    conn.sendall(struct.pack(">I", len(data)) + data)


def request(socket_path, image_rgb, *, timeout=10.0):
    """Ask the running service for detections. Raises OSError on failure."""
    image_rgb = np.ascontiguousarray(image_rgb, dtype=np.uint8)
    h, w = image_rgb.shape[:2]
    header = json.dumps({"width": w, "height": h, "format": "rgb24"}).encode()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout)
        conn.connect(socket_path)
        conn.sendall(struct.pack(">I", len(header)) + header + image_rgb.tobytes())
        size = struct.unpack(">I", _recv_exact(conn, 4))[0]
        body = _recv_exact(conn, size)
    data = json.loads(body)
    if "error" in data:
        raise OSError(data["error"])
    return data.get("detections") or []


class _Handler(socketserver.StreamRequestHandler):
    timeout = 15

    def handle(self):
        try:
            prefix = self.rfile.read(4)
            if not prefix:
                return  # a discovery probe: connected and left
            header_len = struct.unpack(">I", prefix)[0]
            if not 0 < header_len <= MAX_HEADER:
                raise ValueError("invalid header length")
            header = json.loads(self.rfile.read(header_len))
            width = int(header["width"])
            height = int(header["height"])
            if header.get("format") != "rgb24":
                raise ValueError("only rgb24 frames are supported")
            size = width * height * 3
            if not 0 < size <= MAX_FRAME:
                raise ValueError("invalid frame size")
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError("short frame")
            image = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            with self.server.model_lock:
                found = self.server.tagger.detect(bgr)
            detections = [{"label": label, "score": float(score),
                           "box": [float(x), float(y), float(x + w), float(y + h)]}
                          for label, score, (x, y, w, h) in found]
            _send_all(self.connection, json.dumps({"detections": detections}).encode())
        except Exception as e:  # noqa: BLE001 - one bad request must not stop the service
            try:
                _send_all(self.connection, json.dumps({"error": str(e)}).encode())
            except OSError:
                pass
            log.warning("modeld request failed: %s", e)


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


def start(tagger, socket_path=None):
    """Start serving `tagger`; return the socket path, or None when disabled."""
    global _server, _thread, _path
    path = (socket_path or os.environ.get("DIYKEY_MODELD_SOCKET") or "").strip()
    if not path:
        return None
    with _lock:
        if _server is not None:
            return _path
        folder = os.path.dirname(path)
        try:
            # Inside the try: macOS has no /run and its root is read-only.
            if folder:
                os.makedirs(folder, exist_ok=True)
            if os.path.exists(path):
                os.unlink(path)
            server = _Server(path, _Handler)
            os.chmod(path, 0o660)
        except OSError as e:
            log.warning("modeld: cannot serve %s (%s); diy-port will use its local detector",
                        path, e)
            return None
        server.tagger = tagger
        server.model_lock = threading.Lock()
        thread = threading.Thread(target=server.serve_forever, daemon=True,
                                  name="diykey-modeld")
        thread.start()
        _server, _thread, _path = server, thread, path
        log.info("modeld: serving the detector on %s", path)
        return path


def stop():
    global _server, _thread, _path
    with _lock:
        server, thread, path = _server, _thread, _path
        _server = _thread = _path = None
    if server is not None:
        server.shutdown()
        server.server_close()
    if thread is not None:
        thread.join(2)
    if path and os.path.exists(path):
        try:
            os.unlink(path)
        except OSError:
            pass


atexit.register(stop)
