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

from diykey.ai import text_onnx

log = logging.getLogger("diykey.e5")

MODEL_NAME = "multilingual-e5-small"
DIM = 384
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

_lock = threading.Lock()
_model = None  # TextModel once loaded, False after a failed load
_model_key = None


def model_path(env=None):
    from diykey.core import config
    return config.model_path("DIYKEY_E5_MODEL", env, what="Deep Analysis search (e5)")


def enabled(env=None):
    """On exactly when DIYKEY_E5_MODEL is set (and not 0/off)."""
    return bool(model_path(env))


def warn_legacy_switch(env=None):
    """Warn when DIYKEY_E5=1 is set without a usable DIYKEY_E5_MODEL folder, and return that
    text (None when the settings are fine): this module only runs a local ONNX folder, so
    without one session search would quietly find nothing."""
    env = os.environ if env is None else env
    if (env.get("DIYKEY_E5") or "").strip().lower() not in ("1", "true", "yes", "on"):
        return None
    path = model_path(env)
    if not path:
        found = "DIYKEY_E5_MODEL is not set"
    else:
        try:
            text_onnx.find_files(path)
            return None
        except ValueError as e:
            found = f"DIYKEY_E5_MODEL is not a usable model folder ({e})"
    problem = (f"DIYKEY_E5=1 is set but {found}: Deep Analysis session search now needs "
               f"DIYKEY_E5_MODEL set to a {MODEL_NAME} folder (ONNX model and tokenizer.json). "
               f"Fetch one with tools/fetch/fetch-session-search.sh {MODEL_NAME} <folder>, which "
               f"also runs outside Docker.")
    log.warning("%s", problem)
    return problem


def requested(model):
    """True when an NL_PARSE asks for this encoder: Protect compares the name before "@"."""
    return str(model or "").split("@")[0].strip() == MODEL_NAME


def _load():
    global _model, _model_key
    path = model_path()
    device = (os.environ.get("DIYKEY_E5_DEVICE") or "").strip().upper()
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
            _model = text_onnx.TextModel(path, device)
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
