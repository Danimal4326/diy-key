# SPDX-License-Identifier: AGPL-3.0-or-later
"""The cross-encoder behind Protect's rerank() SQL function, on 127.0.0.1:8123.

Protect 7.3.74's rerank() (plpython3u, ensureHybridSearchObjects) POSTs {query, documents} to
this address as PostgreSQL sees it, gives up after 5 s, and reads each score as a logit where
-1.05 is 50 % (rerankScoreToConfidence). With no answer, session search returns nothing. Models
differ in logit scale, so scores are mapped through DIYKEY_RERANK_MIDPOINT and _TEMPERATURE.
"""
import http.server
import json
import logging
import math
import os
import sys
import threading
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_THIS_DIR)
for _p in (_PROJECT_DIR, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import text_onnx  # noqa: E402

log = logging.getLogger("diykey.rerank")

HOST, PORT, PATH = "127.0.0.1", 8123, "/rerank"
# Protect sends at most 30 documents; anything far larger is not Protect and is refused.
MAX_DOCUMENTS = 256
MAX_BODY = 4 * 1024 * 1024

# Protect's mapping (rerankScoreToConfidence).
PROTECT_MIDPOINT, PROTECT_TEMPERATURE = -1.05, 0.32
# Model folder name -> (midpoint, temperature), fitted on hand-written camera descriptions and
# queries: clear matches land above 90 %, unrelated descriptions mostly under 10 %.
CALIBRATION = {
    "ms-marco-MiniLM-L6-v2": (-5.0, 1.3),
}

_lock = threading.Lock()
_model = None  # TextModel once loaded, False after a failed load
_model_key = None


def model_path(env=None):
    env = os.environ if env is None else env
    return os.path.expanduser((env.get("DIYKEY_RERANK_MODEL") or "").strip())


def enabled(env=None):
    """On exactly when DIYKEY_RERANK_MODEL is set."""
    return bool(model_path(env))


def _load():
    global _model, _model_key
    path = model_path()
    device = (os.environ.get("DIYKEY_RERANK_DEVICE") or "").strip().upper()
    with _lock:
        if _model:
            return _model
        # The files are in the key so that fetching the model after a failed load (an empty
        # folder) is picked up without a restart.
        key = (path, device, text_onnx.files_stamp(path))
        if _model is False and key == _model_key:
            return None
        _model_key = key
        try:
            _model = text_onnx.TextModel(path, device, pairs=True)
            log.info("rerank model loaded from %s on %s", _model.path, _model.description)
        except Exception as e:  # noqa: BLE001 -- rerank() then returns NULL scores
            log.warning("rerank model unavailable (%s): %r", path, e)
            _model = False
        return _model or None


def _float_env(env, key):
    raw = (env.get(key) or "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        log.warning("%s=%r is not a number; ignored", key, raw)
        return None


def calibration(env=None):
    """(midpoint, temperature) for the configured model: the settings, else CALIBRATION by the
    model folder's name, else Protect's own, which sends the model's logits unchanged."""
    env = os.environ if env is None else env
    known = CALIBRATION.get(os.path.basename(model_path(env).rstrip("/")),
                            (PROTECT_MIDPOINT, PROTECT_TEMPERATURE))
    midpoint = _float_env(env, "DIYKEY_RERANK_MIDPOINT")
    temperature = _float_env(env, "DIYKEY_RERANK_TEMPERATURE")
    if temperature is not None and temperature <= 0:
        log.warning("DIYKEY_RERANK_TEMPERATURE must be above 0; ignored")
        temperature = None
    return (known[0] if midpoint is None else midpoint,
            known[1] if temperature is None else temperature)


def to_protect(logit, midpoint, temperature):
    """A model logit on Protect's scale (see the module docstring)."""
    return PROTECT_MIDPOINT + PROTECT_TEMPERATURE * (logit - midpoint) / temperature


def score(query, documents):
    """One score per document for (query, document), on Protect's scale; RuntimeError without
    a model."""
    if not documents:
        return []
    model = _load()
    if not model:
        raise RuntimeError("no rerank model")
    logits, _ = model.run([(query, d) for d in documents])
    logits = logits.reshape(len(documents), -1)
    if logits.shape[1] != 1:
        raise RuntimeError(f"model gives {logits.shape[1]} outputs per pair, not one logit")
    midpoint, temperature = calibration()
    # JSON has no NaN; None becomes a NULL score, which Protect drops.
    return [to_protect(float(x), midpoint, temperature) if math.isfinite(x) else None
            for x in logits[:, 0]]


def parse_request(raw):
    """(query, documents) from a request body; ValueError says what is wrong."""
    try:
        body = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as e:
        raise ValueError(f"not JSON: {e}") from None
    if not isinstance(body, dict):
        raise ValueError("body is not an object")
    query, docs = body.get("query"), body.get("documents")
    if not isinstance(query, str) or not isinstance(docs, list) \
            or not all(isinstance(d, str) for d in docs):
        raise ValueError("needs query (string) and documents (strings)")
    if len(docs) > MAX_DOCUMENTS:
        raise ValueError(f"{len(docs)} documents, at most {MAX_DOCUMENTS}")
    return query, docs


class Handler(http.server.BaseHTTPRequestHandler):
    scorer = staticmethod(score)
    server_version = "diykey-rerank"

    def _reply(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):  # noqa: N802 -- http.server's name
        if self.path.split("?")[0] != PATH:
            return self._reply(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length") or -1)
        except ValueError:
            length = -1
        if not 0 <= length <= MAX_BODY:
            return self._reply(411 if length < 0 else 413, {"error": "bad length"})
        try:
            query, docs = parse_request(self.rfile.read(length))
        except ValueError as e:
            return self._reply(400, {"error": str(e)})
        t0 = time.monotonic()
        try:
            scores = self.scorer(query, docs)
        except Exception as e:  # noqa: BLE001 -- Protect reads any failure as NULL scores
            log.warning("rerank of %d documents failed: %r", len(docs), e)
            return self._reply(500, {"error": "rerank failed"})
        log.info("rerank: %d documents in %.0f ms", len(docs), 1000 * (time.monotonic() - t0))
        return self._reply(200, {"scores": scores})

    def log_message(self, fmt, *args):
        log.debug("rerank http: " + fmt, *args)


def make_server(host=HOST, port=PORT, scorer=None):
    """A threading server on host:port; scorer(query, documents) replaces the model in tests."""
    handler = Handler
    if scorer is not None:
        handler = type("StubHandler", (Handler,), {"scorer": staticmethod(scorer)})
    server = http.server.ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def start():
    """Serve in a daemon thread when DIYKEY_RERANK_MODEL is set; the server, or None."""
    if not enabled():
        return None
    try:
        server = make_server()
    except OSError as e:
        log.warning("rerank: cannot listen on %s:%d (%r); another instance on this host "
                    "may already serve it", HOST, PORT, e)
        return None
    threading.Thread(target=server.serve_forever, daemon=True, name="diykey-rerank").start()
    log.info("rerank: serving http://%s:%d%s", HOST, PORT, PATH)
    return server


def warm_up():
    score("warm up", ["a car parks in the driveway"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if not enabled():
        sys.exit("set DIYKEY_RERANK_MODEL to the reranker's folder")
    warm_up()
    make_server().serve_forever()
