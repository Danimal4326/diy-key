# SPDX-License-Identifier: AGPL-3.0-or-later
"""Loading the models at start, and the shared object tagger every handler uses."""
import logging
import os
import struct
import sys
import threading
import time
from diykey.core import config
from diykey.ai import ram_tagger
from diykey.ai import clip_embed
from diykey.ai import e5_embed
from diykey.ai import rerank_server
from diykey.ai import reid_model
from diykey.ai import face_recog
from diykey.ai import lpr
from diykey.ai import face_enhance
from diykey.ai import vlm_describe
from diykey.ai import package_detect
from diykey.ai import speech_to_text

from diykey.protocol.ucp4 import flags as feature_flags

log = logging.getLogger("diykey.ucp4")


_tagger = None


_tagger_lock = threading.Lock()


_tagger_warned = False


def _footprint_mb():
    """This process's memory in MB as Activity Monitor counts it (macOS phys_footprint, which
    includes compressed and swapped pages), or None. RSS hides a process that has been
    swapped out."""
    try:
        if sys.platform == "darwin":
            import ctypes
            buf = ctypes.create_string_buffer(512)
            libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
            if libproc.proc_pid_rusage(os.getpid(), 2, buf) != 0:  # RUSAGE_INFO_V2
                return None
            # rusage_info_v2: 16-byte uuid, then uint64s; ri_phys_footprint is the 8th.
            return struct.unpack_from("<Q", buf.raw, 16 + 7 * 8)[0] / 2 ** 20
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except Exception:  # noqa: BLE001 -- only for the log line
        return None
    return None


def _mem_note(before):
    """", +1700 MB (process 5200 MB)" for a warm-up log line; "" when unknown. Other threads
    (tasks, the other warm-ups' caches) can add to the delta."""
    after = _footprint_mb()
    if before is None or after is None:
        return ""
    return f", {after - before:+.0f} MB (process {after:.0f} MB)"


# Startup load of each model, for the web UI: {name: {"state": loading|ok|failed, ...}}.
_warmup = {}


def _runs_on(name):
    """Where a loaded model runs, or "": a device that can't take a model falls back to the CPU
    with only a log line, so the setting doesn't say."""
    tagger = _tagger or None
    session = {"detector": getattr(tagger, "session", None),
               "RAM++": getattr(getattr(tagger, "plus", None), "_session", None)}.get(name)
    if session is not None:
        return getattr(session, "description", None) or "onnxruntime " + \
            str(session.get_providers()[0]).replace("ExecutionProvider", "")
    if name == "re-ID":
        return reid_model.where
    if name == "package":
        return getattr(package_detect._detector, "where", None) or ""
    owner = {"CLIP": clip_embed, "e5": e5_embed, "rerank": rerank_server}.get(name)
    return getattr(getattr(owner, "_model", None), "description", "")


def _warm_result(name, state, seconds=None, error=None):
    entry = {"state": state}
    if state == "ok":
        where = _runs_on(name)
        if isinstance(where, str) and where:
            entry["where"] = where[:120]
    if seconds is not None:
        entry["seconds"] = round(seconds, 1)
    if error:
        entry["error"] = config.redact(error)[:300]
    _warmup[name] = entry


def _warm_one(name, fn):
    _warm_result(name, "loading")
    try:
        t0, m0 = time.monotonic(), _footprint_mb()
        fn()
        log.info("%s warm-up took %.1f s%s", name, time.monotonic() - t0, _mem_note(m0))
        _warm_result(name, "ok", time.monotonic() - t0)
    except Exception as e:  # noqa: BLE001 -- the first task will load it or report it
        log.warning("%s warm-up failed: %r", name, e)
        _warm_result(name, "failed", error=repr(e))


def _warm_models():
    """Load every enabled model at startup, one at a time, RAM++ (the slowest) last. Live
    2026-11-09 15:45: an on-demand summary loaded SmolVLM first, took 18 s against Protect's
    15 s limit and got "Invalid upload token"."""
    import numpy as np
    blank = np.zeros((256, 256, 3), np.uint8)
    log.info("warm-up start: process %s MB", f"{_footprint_mb() or 0:.0f}")
    if clip_embed.enabled():
        _warm_one("CLIP", lambda: clip_embed.text_embed("warm up"))
        # The not-an-animal labels: ~90 text encodings, otherwise paid by the first animal crop.
        _warm_one("CLIP labels", lambda: clip_embed.label_matrix(
            ram_tagger.ANIMAL_LABELS + ram_tagger.NOT_ANIMAL))
    if e5_embed.enabled():
        _warm_one("e5", lambda: e5_embed.query_embed("warm up"))
    if rerank_server.enabled():
        _warm_one("rerank", rerank_server.warm_up)
    if vlm_describe.enabled() and os.environ.get("DIYKEY_VLM", "").strip().lower() != "cloud":
        _warm_one("VLM", lambda: vlm_describe.describe(blank))
    if speech_to_text.enabled():
        _warm_one("STT", speech_to_text.warm_up)
    if reid_model.enabled():
        _warm_one("re-ID", lambda: reid_model.embed(blank))
    if feature_flags._enabled(os.environ, "DIYKEY_FACE"):
        _warm_one("face", lambda: _warm_face(blank))
    if feature_flags._enabled(os.environ, "DIYKEY_FACE_ENHANCE"):
        _warm_one("face enhance", face_enhance.warm_up)
    if feature_flags._enabled(os.environ, "DIYKEY_LPR") and lpr.lpr_available():
        _warm_one("LPR", lambda: lpr._alpr_reader(blank))
    if package_detect.enabled():
        _warm_one("package", package_detect.warm_up)
    _warm_ram_plus()


def _warm_face(blank):
    """Raises when the face models are missing; infer_fn() returns None then instead."""
    infer = face_recog._infer_fn()
    if infer is None:
        raise RuntimeError("face models did not load")
    infer(blank)


def _warm_ram_plus():
    """Load RAM++ at startup with one blank frame, so the first event doesn't pay for it. Live
    2026-11-09: 1 min 41 s from CoreML's cache, inside the first tagged event after a restart."""
    try:
        m0 = _footprint_mb()  # with the tagger: YOLO's session is small next to RAM++
        t0 = time.monotonic()
        tagger = _get_tagger()
        if tagger:
            _warm_result("detector", "ok", time.monotonic() - t0)
        elif _ram_model_set(os.environ):
            # _get_tagger logs why; the web UI only needs that it failed.
            _warm_result("detector", "failed", error="did not load (see the key's log)")
        if tagger and tagger.plus:
            import numpy as np
            _warm_result("RAM++", "loading")
            t0 = time.monotonic()
            tagger.plus.tags(np.zeros((tagger.plus.SIZE, tagger.plus.SIZE, 3), np.uint8))
            log.info("RAM++ warm-up took %.0f s%s", time.monotonic() - t0, _mem_note(m0))
            _warm_result("RAM++", "ok", time.monotonic() - t0)
    except Exception as e:  # noqa: BLE001 -- the first event will load it or report it
        log.warning("RAM++ warm-up failed: %r", e)
        _warm_result("RAM++", "failed", error=repr(e))


def _ram_model_set(env):
    """DIYKEY_RAM_MODEL names a model; 0/off is the switch that hides tagging (_enabled)."""
    return not config.switched_off(env.get("DIYKEY_RAM_MODEL") or "")


def _get_tagger():
    """The RAM tagger for DIYKEY_RAM_MODEL, loaded once; None when unset, off or broken."""
    global _tagger, _tagger_warned
    path = config.model_path("DIYKEY_RAM_MODEL", what="RAM tagging")
    if not path:
        if (os.environ.get("DIYKEY_RAM_MODEL") or "").strip():
            return None  # set to 0/off on purpose; model_path logged it
        # A remote-only deployment has no local model. Use the daemon if it is
        # configured and healthy, rather than disabling tagging.
        try:
            from diykey.ai import modeld
            mode = modeld.mode()
            find = modeld.finder(mode)
            remote = find() if (mode == "remote" and find) else None
            if remote:
                with _tagger_lock:
                    if _tagger is None:
                        _tagger = ram_tagger.RamTagger("", remote=remote, find=find)
                return _tagger or None
        except Exception as e:  # noqa: BLE001
            log.warning("remote RAM tagger failed to load: %r", e)
        # Say it once: without a model recognizeFrame has no RAM result to send,
        # which otherwise looks like successful processing in the log.
        with _tagger_lock:
            if not _tagger_warned:
                _tagger_warned = True
                log.warning("RAM tagging disabled: DIYKEY_RAM_MODEL is unset -- "
                            "recognizeKeyFrames will send no RAM result")
        return None
    with _tagger_lock:
        if _tagger is None:
            try:
                from diykey.ai import modeld
                mode = modeld.mode()
                find = modeld.finder(mode)
                remote = None
                if mode == "auto":
                    remote = modeld.discover()  # waits for a daemon that is still starting
                elif find:
                    remote = find()
                if mode == "remote" and not remote and not modeld.fallback_local():
                    log.warning("remote inference %s is not healthy; RAM tagging waits for it",
                                modeld.http_url() or "(DIYKEY_MODELD_URL unset)")
                    return None
                if mode == "remote" and not remote:
                    log.warning("remote inference %s is not healthy; "
                                "DIYKEY_MODELD_FALLBACK=local loads the local detector",
                                modeld.http_url() or "(DIYKEY_MODELD_URL unset)")
                _tagger = ram_tagger.RamTagger(
                    path, remote=remote, find=find,
                    fallback_local=modeld.fallback_local())
                if mode in ("auto", "local") and not remote:
                    modeld.start(_tagger)
            except Exception as e:  # noqa: BLE001 -- a bad model must not stop results
                log.warning("RAM tagger for %s failed to load: %r", path, e)
                _tagger = False
        return _tagger or None
