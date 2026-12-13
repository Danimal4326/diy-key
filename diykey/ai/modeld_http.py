# SPDX-License-Identifier: AGPL-3.0-or-later
"""HTTP detector service for the Docker inference container.

This is the network sibling of diykey.ai.modeld. It loads one detector and serves /health and
/infer so diy-key and diy-port containers can share it, including from another host.

Request:
  POST /infer, body = width * height * 3 RGB bytes
  X-Frame-Width, X-Frame-Height, X-Frame-Format: rgb24
  Authorization: Bearer <token> when DIY_MODELD_TOKEN is set
Response:
  {"detections": [{"label", "score", "box": [x1,y1,x2,y2]}]}
"""
import argparse
import hmac
import json
import logging
import os
import signal
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from diykey.ai.ram_tagger import RamTagger

log = logging.getLogger("diykey.modeld.http")
MAX_FRAME = 64 << 20


class _Handler(BaseHTTPRequestHandler):
    server_version = "diy-modeld/1"

    def log_message(self, fmt, *args):
        log.debug("%s - %s", self.client_address[0], fmt % args)

    def _json(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self):
        token = self.server.token
        if not token:
            return True
        header = self.headers.get("Authorization", "")
        prefix = "Bearer "
        return header.startswith(prefix) and hmac.compare_digest(header[len(prefix):], token)

    def do_GET(self):
        if self.path.split("?", 1)[0] not in ("/health", "/"):
            self._json(404, {"error": "not found"})
            return
        self._json(200, {"ok": True, "model": self.server.model,
                         "device": self.server.device})

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/infer":
            self._json(404, {"error": "not found"})
            return
        if not self._authorized():
            self._json(401, {"error": "unauthorized"})
            return
        try:
            width = int(self.headers["X-Frame-Width"])
            height = int(self.headers["X-Frame-Height"])
            if self.headers.get("X-Frame-Format") != "rgb24":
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
            self._json(200, {"detections": detections})
        except Exception as e:  # noqa: BLE001 - one bad request must not stop the service
            log.warning("inference request failed: %s", e)
            self._json(400, {"error": str(e)})


class _Server(ThreadingHTTPServer):
    daemon_threads = True


def main():
    parser = argparse.ArgumentParser(prog="diy-modeld")
    parser.add_argument("--model", default=os.environ.get("DIY_MODELD_MODEL")
                        or os.environ.get("DIYKEY_RAM_MODEL", ""))
    parser.add_argument("--bind", default=os.environ.get("DIY_MODELD_BIND", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("DIY_MODELD_PORT", "8090")))
    parser.add_argument("--token", default=os.environ.get("DIY_MODELD_TOKEN", ""))
    args = parser.parse_args()
    if not args.model:
        parser.error("--model or DIY_MODELD_MODEL/DIYKEY_RAM_MODEL is required")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tagger = RamTagger(args.model, plus_path="")
    server = _Server((args.bind, args.port), _Handler)
    server.tagger = tagger
    server.model_lock = threading.Lock()
    server.model = args.model
    server.device = tagger.session.get_providers()[0]  # what really loaded
    server.token = args.token

    def _stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    log.info("inference service on %s:%d model=%s device=%s", args.bind, args.port,
             args.model, server.device)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
