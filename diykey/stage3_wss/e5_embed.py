# SPDX-License-Identifier: AGPL-3.0-or-later
"""multilingual-e5-small text vectors for Deep Analysis session search.

Protect 7.3.74 searches sessions in a 384-d e5 space, separate from Find Anything's CLIP: it sends
NL_PARSE with model "multilingual-e5-small", treats a reply naming another model or size as no
results (encodeSessionSearchQuery), and ranks sessions by the describe result's descEmbedding.
Queries get "query: " and descriptions "passage: ", the setup the model was trained for.
"""
import logging
import os
import threading

import text_onnx

log = logging.getLogger("diykey.e5")

MODEL_NAME = "multilingual-e5-small"
DIM = 384
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

_lock = threading.Lock()
_model = None  # TextModel once loaded, False after a failed load
_model_key = None


def model_path(env=None):
    env = os.environ if env is None else env
    return os.path.expanduser((env.get("DIYKEY_E5_MODEL") or "").strip())


def enabled(env=None):
    """On exactly when DIYKEY_E5_MODEL is set."""
    return bool(model_path(env))


def requested(model):
    """True when an NL_PARSE asks for this encoder: Protect compares the name before "@"."""
    return str(model or "").split("@")[0].strip() == MODEL_NAME


def _load():
    global _model, _model_key
    path = model_path()
    key = (path, (os.environ.get("DIYKEY_E5_DEVICE") or "").strip().upper())
    with _lock:
        if _model is False and key != _model_key:
            _model = None
        if _model is None:
            _model_key = key
            try:
                _model = text_onnx.TextModel(path, key[1])
                log.info("%s loaded from %s on %s", MODEL_NAME, _model.path, _model.description)
            except Exception as e:  # noqa: BLE001 -- session search just finds nothing
                log.warning("%s unavailable (%s): %r", MODEL_NAME, path, e)
                _model = False
        return _model or None


def _embed(prefix, text):
    text = " ".join(str(text or "").split())
    if not enabled() or not text:
        return None
    model = _load()
    if not model:
        return None
    hidden, mask = model.run([prefix + text])
    if hidden.ndim == 2:  # an export that already pools
        vec = hidden
    else:
        vec = text_onnx.mean_pool(hidden, mask)
    vec = text_onnx.unit_rows(vec)[0]
    if vec.shape[-1] != DIM:
        log.warning("%s: model gives %d-d vectors, Protect stores %d", MODEL_NAME,
                    vec.shape[-1], DIM)
        return None
    return [float(x) for x in vec]


def query_embed(text):
    """384 floats for a search sentence, or None."""
    return _embed(QUERY_PREFIX, text)


def passage_embed(text):
    """384 floats for a session description, or None."""
    return _embed(PASSAGE_PREFIX, text)
