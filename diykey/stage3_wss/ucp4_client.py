#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Outbound mTLS WebSocket ("ucp4") client -- the ongoing connection a real AI
Key opens to the console after ``POST /api/adopt`` (see
``stage1_http/adopt_http.py``, which writes ``adopt_state.json`` for this
script to pick up).

The envelope is two concatenated records, each with an 8-byte header:
``type u8, format u8, compressed u8, reserved u8, length u32 BE``. The length
is 32-bit: a 16-bit read silently truncates any payload over 64 KiB (the
controller reads it at offset 4 as a u32). ``format=3`` means the body is raw
bytes rather than JSON.

AI-Key RPC handlers are the live-confirmed ones from ``../../protocol.md`` §3;
unknown actions are acked with ``{}`` and logged so the console's own
``errors.log`` can teach us new shapes.
"""
import argparse
import base64
import concurrent.futures
import io
import json
import logging
import os
import queue
import re
import shutil
import ssl
import struct
import subprocess
import sys
import tarfile
import threading
import time
import uuid
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import requests
import urllib3
from websockets.sync.client import connect

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_THIS_DIR)
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)

from core import config  # noqa: E402
from system_stats import collect_system_metrics, start_system_metrics_sampler  # noqa: E402
import runtime_snapshot  # noqa: E402
import activity  # noqa: E402
import clip_fetch  # noqa: E402
import firmware  # noqa: E402
import ram_tagger  # noqa: E402
import nl_search  # noqa: E402
import clip_embed  # noqa: E402
import e5_embed  # noqa: E402
import rerank_server  # noqa: E402
import reid_model  # noqa: E402
import second_verifier  # noqa: E402
import face_recog  # noqa: E402
import idle_unload  # noqa: E402
import lpr  # noqa: E402
import face_enhance  # noqa: E402
import vlm_describe  # noqa: E402
import scene_memory  # noqa: E402
import package_detect  # noqa: E402
import speech_to_text  # noqa: E402
import pg_access  # noqa: E402
from ucp4_wire import (  # noqa: E402,F401 -- re-exported for callers and tests
    RECORD_FORMAT_JSON, RECORD_FORMAT_RAW, RECORD_TYPE_BODY, RECORD_TYPE_HEAD,
    pack_message, pack_record, unpack_all_records)
from task_meta import (  # noqa: E402,F401
    EPOCH_MS_MIN, _event_vehicles, _flatten_meta, _meta_start_ms, _meta_wall_ms,
    _roi_derived_metas)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

CONSOLE_INTERNAL_API_PORT = 7444

log = logging.getLogger("ucp4-client")

# --state-dir (or None for the historical stage1_http/ path). Resolved in
# main(); kept as plain paths here so importing this module has no side effects.
STATE_DIR = None
PROCESS_START = time.time()  # getInfo "uptime" counts from here

# Read by the runtime snapshot thread; assigned around the connection loop.
_runtime_connected = None
_runtime_console_host = ""

# What a real AI Key advertises in getInfo featureFlags (Protect's aiprocessor model lists
# them); the UI enables features, e.g. person second-stage verification, from these. Built
# from the environment at each getInfo so they say what this instance can actually do.
# Leaving a flag out is not "off": for an AI Key Protect fills an absent
# supportFaceRecognition/LicensePlateRecognition/AiSummary/RecognizeAnything/FaceEnhancement
# (and RetroactiveProcessing from fw 1.3.9) with enabled=true (Protect M/643837:52-67), so an
# unsupported feature is sent explicitly as {"enabled": false}.
_OFF_VALUES = ("", "0", "off", "false", "no")


def _truthy(value):
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


def _feature(enabled):
    return {"enabled": bool(enabled), "version": "v1"}


def _enabled(env, key):
    """Capability switch: on unless the env var explicitly says otherwise.

    A real AI Key advertises its whole AI feature set and lets Protect's enable* settings
    decide what is dispatched. Missing models fail the individual task, not the device, so
    the default matches the hardware; set the key to 0/off to hide a capability instead.
    """
    value = env.get(key)
    return value is None or value.strip().lower() not in _OFF_VALUES


def _deep_flags(env, vlm):
    on = vlm and _truthy(env.get("DIYKEY_DEEP_MODE"))
    return {"supportDeepMode": on, "supportVlm": on}


def _feature_flags(env=None):
    """featureFlags for getInfo (aiMode added by the caller). Capabilities default to on;
    each DIYKEY_* key below is an explicit off switch."""
    env = os.environ if env is None else env
    ram = _enabled(env, "DIYKEY_RAM_MODEL")
    # Only the backends vlm_describe implements can answer a summary. With DIYKEY_VLM
    # unset we still advertise it, like the firmware; setting it to an unsupported backend
    # is an explicit override and hides the flag.
    vlm = (env.get("DIYKEY_VLM") or "").strip().lower() in vlm_describe.RUNNERS
    return {
        "supportPoseEstimation": _feature(True),
        # Gates the Person class in Second Stage Verification: Protect builds the NVR's in-memory
        # aiFeatureFlag.supportPersonReId from adopted AI Keys' getInfo; the UI needs a browser
        # reload after it changes. No ReID model is needed for SSV itself;
        # DIYKEY_PERSON_REID=0 turns it off.
        "supportPersonReId": _feature(_enabled(env, "DIYKEY_PERSON_REID")),
        "supportFaceEnhancement": _feature(_enabled(env, "DIYKEY_FACE_ENHANCE")),
        "supportRetroactiveProcessing": _feature(ram),
        "supportImageSearch": _feature(_enabled(env, "DIYKEY_CLIP")),
        "supportRecognizeAnything": _feature(ram),
        "supportFaceRecognition": _feature(_enabled(env, "DIYKEY_FACE")),
        "supportLicensePlateRecognition": _feature(_enabled(env, "DIYKEY_LPR")),
        "supportAiSummary": _feature("DIYKEY_VLM" not in env or vlm),
        # Speech to text, despite the name: FEATURE_TYPE_CONFIG maps it to supportTts, and
        # without it the UI hides the Speech to Text policy (IS-STT). Off unless DIYKEY_STT is set.
        "supportTts": _feature(speech_to_text.enabled(env)),
        # Deep Understanding (Protect M/59223:106-117, M/643837:69-72: plain booleans, absent
        # reads false; supportVlm is the legacy alias, kept in sync). isDeepModeCapable
        # (M/387031:24) is what lets Protect send modelMode "deep" and, once the NVR's deepUnderstandingSettings
        # are on, RAM is switched off on this key (M/288811:12-14, M/851272:119) and the
        # work arrives as RequestAI :7968/describe instead. So it is opt-in
        # (DIYKEY_DEEP_MODE=1) and needs a working VLM: advertising it without one would trade
        # working recognizeKeyFrames for descriptions that never come.
        **_deep_flags(env, vlm),
        # fastReverification (Second Stage Verification from per-thumbnail JPEGs instead of a
        # clip) runs second_verifier, which needs the detector DIYKEY_RAM_MODEL loads. The
        # firmware advertises it (aikey-fw 2.2.8 ai-key-base-file featureflags.json); Protect
        # 7.3.70 has no such attribute (M/59223) so this only matters on a newer Protect.
        "supportReverification": _feature(ram),
        # The firmware's own description: "AI Key presents its TLS client certificate on
        # outbound Protect internal aiprocessors API requests". Protect only uses it to refuse
        # an internal request that presents no matching certificate (M/761379:83-104), while
        # the peer-address fallback still serves a device with no stored fingerprint. Every
        # DIY-Key call to :7444 (clip/image fetches, callbacks) passes cert=(CERT_PATH,
        # KEY_PATH), so enabling it changes nothing about how Protect connects.
        "supportAiProcessorInternalMtls": _feature(True),
        # Absent reads false (attr defaultValue false, M/59223): sent explicitly so it is
        # visibly off. A real key blinks its LED on `locate`, which DIY-Key can't do.
        "supportLocate": False,
    }


# Set by changeAiInferAgentSettings {modelMode}; Protect reads it back as featureFlags.aiMode.
_ai_mode = "basic"
# The rest of changeAiInferAgentSettings: updateAiSettings sends enableFaceRecognize,
# enableLprRecognize, enableRAM, enableSTT, enableFaceEnhance, deepModeSupported and region
# (no modelMode) on every connect and whenever the NVR's AI settings change (Protect
# M/288811:15-26, M/738405:27-42). Read with ai_setting_enabled().
_ai_settings = {}
# latestFirmwareVersion from the console's last firmwareState: the update target when the
# updateFirmware uri doesn't name one.
_latest_fw = None
# How long a simulated firmware update "installs" before the fake reboot.
FAKE_UPDATE_S = float(os.environ.get("DIYKEY_FAKE_UPDATE_S") or 15)


def _fw_version(device_info):
    """Reported firmware: the version a simulated update pinned, else the configured one."""
    return config.pinned_fw_version(STATE_DIR) or device_info["version"]


def _version_from_update_uri(uri):
    """Target version out of the console's update URL, or None: service.js builds
    /internal/update/<platform>/<product>/<firmware|software>/<version>/<mac>, or the
    same fields as a query string (getUpdateUrl)."""
    if not uri:
        return None
    try:
        parts = urlsplit(uri)
    except ValueError:
        return None
    segments = [seg for seg in parts.path.split("/") if seg]
    if len(segments) >= 3 and segments[-3] in ("firmware", "software"):
        return segments[-2]
    return dict(parse_qsl(parts.query)).get("version") or None


RESTART_EXIT_CODE = 75


def _request_restart(reason, ws=None):
    """Exit non-zero so the supervisor restarts every stage, like a real reboot.

    run_all returns 1 when a component exits, systemd restarts on failure, and the macOS
    wrapper loops, so this resets PROCESS_START (uptime) and reloads every model.
    """
    log.warning("device restart requested: %s", reason)
    if ws is not None:
        try:
            ws.close()
        except Exception:  # noqa: BLE001 -- already closed is fine
            pass
    threading.Thread(target=lambda: (time.sleep(0.5), os._exit(RESTART_EXIT_CODE)),
                     daemon=True, name="diykey-restart").start()


def _simulate_update(ws, target, body, mac_nosep):
    """Keep a copy of the firmware (unless DIYKEY_FW_DOWNLOAD=0), pretend to flash, pin the
    new version, then restart the service as the reboot. The reconnect reports the pinned
    version with a fresh uptime, which ends Protect's update. Nothing is ever installed."""
    t0 = time.monotonic()
    if os.environ.get("DIYKEY_FW_DOWNLOAD", "1") != "0" and body.get("uri"):
        log.info("updateFirmware: downloading %s to %s", target, firmware.firmware_dir())
        firmware.download(body["uri"], target, body.get("md5"), _callback_headers(mac_nosep),
                          (CERT_PATH, KEY_PATH))
    wait = max(0.0, FAKE_UPDATE_S - (time.monotonic() - t0))
    log.info("updateFirmware: simulating install of %s for %.0fs", target, wait)
    time.sleep(wait)
    config.pin_fw_version(STATE_DIR, target)
    log.info("updateFirmware: now on %s; restarting the service", target)
    _request_restart(f"firmware update to {target}", ws)


def _pg_password_plan(new_password):
    """(argv, stdin) that gives role ``unifi-protect`` the password Protect rotated to, or
    (None, reason) when this host has no reachable PostgreSQL (see pg_access.psql_cmd)."""
    cmd, reason = pg_access.psql_cmd()
    if cmd is None:
        return None, reason
    # The password never goes in argv (it would show in ps): quoted as a SQL literal instead,
    # doubling embedded quotes, with backslash escapes off so it is stored verbatim.
    literal = "'" + new_password.replace("'", "''") + "'"
    sql = ("SET standard_conforming_strings = on;\n"
           f'ALTER ROLE "unifi-protect" PASSWORD {literal};\n')
    return cmd, sql


# Protect reads systemMetrics every 5 minutes, so sampling more often only adds load. The
# timeout bounds the sampler thread, never an RPC.
PSQL_USAGE_INTERVAL = 300.0
PSQL_USAGE_TIMEOUT = 30
# Setup creates the extension (docker/init, diykey_pg_init.sh); the sampler also creates it
# once, for a database set up without it.
PSQL_EXTENSION_SQL = "CREATE EXTENSION IF NOT EXISTS pg_freespacemap;\n"
# Not pg_database_size alone: VACUUM keeps freed pages, so it would never drop after Protect's
# clean-up at 0.8 and Protect would keep deleting.
PSQL_USED_BYTES_SQL = (
    "SELECT pg_database_size(current_database()) - COALESCE((SELECT sum(f.avail) FROM pg_class c "
    "CROSS JOIN LATERAL pg_freespace(c.oid) f WHERE c.relkind IN ('r', 't', 'm', 'i') "
    "AND c.relpersistence <> 't'), 0);\n")
_psql_usage_lock = threading.Lock()
_psql_usage_state = {"value": None, "extension": False, "thread": None}


PSQL_BUDGET_MAX = 32e9


def _psql_budget_bytes():
    """Protect already trims to recording retention and 1.2M rows; this only has to stop a
    small disk from filling first."""
    raw = os.environ.get("DIYKEY_PSQL_BUDGET_GB", "").strip()
    if raw:
        try:
            return float(raw) * 1e9
        except ValueError:
            log.warning("DIYKEY_PSQL_BUDGET_GB=%r is not a number; using the default", raw)
    try:
        st = os.statvfs(STATE_DIR or config.DEFAULT_STATE_DIR)
        return min(PSQL_BUDGET_MAX, st.f_frsize * st.f_blocks / 4)
    except OSError:
        return PSQL_BUDGET_MAX


def _sample_psql_usage():
    """Used fraction of the budget from one psql query, or None when PostgreSQL can't say."""
    budget = _psql_budget_bytes()
    cmd, _ = pg_access.psql_cmd("unifi-protect")
    if cmd is None or budget <= 0:
        return None
    sql = ("" if _psql_usage_state["extension"] else PSQL_EXTENSION_SQL) + PSQL_USED_BYTES_SQL
    try:
        r = subprocess.run(cmd + ["-At"], input=sql, capture_output=True, text=True,
                           timeout=PSQL_USAGE_TIMEOUT)
        if r.returncode != 0:
            log.debug("PsqlUsage: psql exited %d: %s", r.returncode, r.stderr.strip())
            return None
        used = int(r.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:
        log.debug("PsqlUsage: %r", e)
        return None
    _psql_usage_state["extension"] = True
    return round(max(0.0, min(1.0, used / budget)), 4)


def _psql_usage_loop(stop, interval=PSQL_USAGE_INTERVAL):
    while True:
        value = _sample_psql_usage()
        with _psql_usage_lock:
            _psql_usage_state["value"] = value
        if stop.wait(interval):
            return


def start_psql_usage_sampler(stop=None, interval=PSQL_USAGE_INTERVAL):
    """Sample PsqlUsage in the background: psql can hang on a slow or missing PostgreSQL,
    and systemMetrics is answered on the ucp4 reader thread, which also carries keepalives."""
    with _psql_usage_lock:
        thread = _psql_usage_state["thread"]
        if thread is not None and thread.is_alive():
            return thread
        thread = threading.Thread(target=_psql_usage_loop,
                                  args=(stop or threading.Event(), interval),
                                  daemon=True, name="diykey-psql-usage")
        _psql_usage_state["thread"] = thread
        thread.start()
        return thread


def _psql_usage():
    """The last sample: None before the first one and while PostgreSQL can't answer."""
    with _psql_usage_lock:
        return _psql_usage_state["value"]


def _apply_pg_password(new_password):
    """Give the instance's PostgreSQL role the password Protect just rotated to, so its
    first candidate works."""
    if not new_password:
        return
    cmd, payload = _pg_password_plan(new_password)
    if cmd is None:
        log.info("changeUserPassword: %s; PostgreSQL password left as is", payload)
        return
    try:
        r = subprocess.run(cmd, input=payload, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("changeUserPassword: psql failed: %r", e)
        return
    if r.returncode:
        # psql's stderr can echo the failing SQL, which contains the new password.
        log.warning("changeUserPassword: psql exited %d; PostgreSQL password left as is",
                    r.returncode)
    else:
        log.info("changeUserPassword: applied the rotated password to PostgreSQL")
ADOPT_STATE_FILE = os.path.join(config.DEFAULT_STATE_DIR, "adopt_state.json")
CERT_PATH = os.path.join(config.DEFAULT_STATE_DIR, "server.crt")
KEY_PATH = os.path.join(config.DEFAULT_STATE_DIR, "server.key")


def _console_host(fallback_host_port):
    """The adopted console's host: adopt_state hosts[0], else the configured fallback."""
    try:
        with open(ADOPT_STATE_FILE) as f:
            hosts = json.load(f).get("hosts") or []
        if hosts:
            return _split_host_port(hosts[0])[0]
    except (OSError, ValueError, TypeError):
        pass
    return _split_host_port(fallback_host_port)[0] if fallback_host_port else None


def _record_search(action, query, ok, detail=""):
    if STATE_DIR:
        activity.record(STATE_DIR, action or "NL_PARSE", capability_name="search", ok=ok,
                        detail=(detail or str(query or ""))[:200])


def _nl_search_reply(head, body, device_info):
    """Reply body for an nl-search request; empty fields on failure, like the AI Key."""
    action = head.get("action")
    body = body or {}
    try:
        if action == "NL_PARSE" and e5_embed.enabled() and e5_embed.requested(body.get("model")):
            reply = nl_search.parse_e5(body.get("querySentence") or "")
            log.info("NL_PARSE %r (model %s) -> e5 embed %d", body.get("querySentence"),
                     body.get("model"), len(reply["txtEmbed"]))
            _record_search(action, body.get("querySentence"), True,
                           f'"{body.get("querySentence")}" -> e5 {len(reply["txtEmbed"])}d')
            return reply
        if action == "NL_PARSE":
            reply = nl_search.parse(body.get("querySentence") or "")
            log.info("NL_PARSE %r (model %s) -> tags %s types %s time %s embed %d",
                     body.get("querySentence"), body.get("model"),
                     {t["matchedWord"]: t["tags"] for t in reply["keyTags"]}, reply["objectTypes"],
                     reply.get("timeTag"), len(reply["txtEmbed"]))
            _record_search(action, body.get("querySentence"), True,
                           f'"{body.get("querySentence")}" -> {len(reply["keyTags"])} tags')
            return reply
        if action == "IMAGE_SEARCH":
            import cv2
            import numpy as np
            url = _abs_url(device_info["console_host"], body.get("imgUri") or "")
            resp = requests.get(url, headers=_callback_headers(
                device_info["mac_nosep"]), cert=(CERT_PATH, KEY_PATH), verify=False, timeout=30)
            img = cv2.imdecode(np.frombuffer(resp.content, np.uint8), cv2.IMREAD_COLOR) \
                if resp.status_code == 200 else None
            reply = nl_search.image_search(img)
            log.info("IMAGE_SEARCH %s -> embed %d", resp.status_code, len(reply["imgEmbed"]))
            _record_search(action, "", True, f"image search -> embed {len(reply['imgEmbed'])}")
            return reply
    except Exception as e:  # noqa: BLE001 -- Protect waits for a reply either way
        log.warning("nl-search %s failed: %r", action, e)
        _record_search(action, body.get("querySentence"), False, f"failed: {e}")
        return {"imgEmbed": []} if action == "IMAGE_SEARCH" else nl_search.empty_parse_reply(body.get("querySentence") or "")
    log.warning("nl-search: unhandled action %r", action)
    return {}


# websockets' default 20 s ping timeout closed this socket twice in 4 minutes (live 2026-11-11,
# 03:06/03:10) while the console (a swapping UDM-Pro under retroactive processing) was slow to
# answer; each drop cost 6-16 s of Find Anything. 60 s rides those stalls out.
NL_PING_TIMEOUT_S = 60


def _nl_search_loop(fallback_host_port, device_info):
    """Hold the AI Key's second WebSocket (wss://<console>:7443/wss/nl-search/v1) open while
    adopted, so Protect routes Find Anything here (see nl_search.py)."""
    backoff = 5
    while True:
        host = _console_host(fallback_host_port) if config.is_adopted(STATE_DIR) else None
        if not host:
            time.sleep(10)
            continue
        url = f"wss://{host}:{nl_search.PORT}{nl_search.PATH}"
        extra = {}
        if device_info.get("bind_ip") not in (None, "", "0.0.0.0"):
            extra["source_address"] = (device_info["bind_ip"], 0)
        try:
            with connect(url, subprotocols=["ucp4"],
                         additional_headers={"x-ident": device_info["mac_nosep"]},
                         ssl=build_ssl_context(), open_timeout=15,
                         ping_timeout=NL_PING_TIMEOUT_S, **extra) as ws:
                log.info("nl-search connected to %s", url)
                global _nl_ws
                _nl_ws = ws
                backoff = 5
                for raw in ws:
                    if isinstance(raw, str):
                        continue
                    records = unpack_all_records(raw)
                    if len(records) < 2:
                        continue
                    head, body = records[0][2], records[1][2]
                    if head.get("type") != "request" or not head.get("id"):
                        continue
                    # IMAGE_SEARCH fetches the query image from this console.
                    reply = _nl_search_reply(head, body, {**device_info, "console_host": host})
                    ws.send(pack_message(
                        {"id": head["id"], "type": "response", "action": head.get("action"),
                         "timestamp": int(time.time() * 1000), "error": None, "errorCode": 0},
                        reply))
        except Exception as e:  # noqa: BLE001 -- reconnect on anything
            log.warning("nl-search connection to %s ended: %r -- retrying in %ds", url, e, backoff)
        finally:
            _nl_ws = None
        time.sleep(backoff)
        backoff = min(backoff * 2, 60)


def wait_for_adopt_state(fallback_host_port, poll_interval=1.0, fallback_after=10.0):
    """Wait for stage1_http to write adopt_state.json from a fresh adopt POST.

    If the device is already adopted server-side (restart with no fresh POST),
    the controller may never re-POST; after the grace period fall back to a
    tokenless reconnect to the configured console host (the controller's
    record has our pinned fingerprint and accepts that).
    """
    log.info("waiting for %s to appear (written by stage1_http on a successful adopt POST)...",
             ADOPT_STATE_FILE)
    waited = 0.0
    if not config.is_adopted(STATE_DIR):
        # Empty/absent state (never adopted, or factory-reset by Protect): only a fresh adopt
        # POST may start a session. Live 2026-11-07: tokenless reconnects after a removal kept an
        # unadopted key showing lastSeen and receiving recognizeKeyFrames.
        fallback_host_port = None
        log.info("not adopted (adopt_state empty) -- waiting for a fresh adopt POST; "
                 "tokenless reconnect disabled")
    while True:
        if os.path.exists(ADOPT_STATE_FILE):
            state = config.read_adopt_state(STATE_DIR)
            if state.get("hosts"):
                return state
        if fallback_host_port and waited >= fallback_after:
            log.info("no adopt POST seen after %.0fs -- falling back to tokenless reconnect "
                     "to %s (device may already be adopted server-side)",
                     waited, fallback_host_port)
            return {"hosts": [fallback_host_port], "token": None}
        time.sleep(poll_interval)
        waited += poll_interval


def build_ssl_context():
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE  # per spec: device does not validate the console cert
    ctx.load_cert_chain(CERT_PATH, KEY_PATH)  # our mTLS client identity
    return ctx


def ai_setting_enabled(name, default=False):
    """Whether Protect's last changeAiInferAgentSettings turned `name` on, e.g.
    "enableFaceRecognize" or "enableLprRecognize" (Protect M/288811:15-26). `default` until
    Protect has sent it; it does so on every connect (M/738405:27-42)."""
    value = _ai_settings.get(name)
    return default if value is None else bool(value)


# Fixed TOPS per feature, as the real AIKeyG1 reports in systemMetrics.aiFeatureMetrics
# (protocol.md §3, aikey_monitor.py calculate_ai_feature_metrics). ai-summary is always on;
# the others follow changeAiInferAgentSettings.
AI_FEATURE_TOPS = {
    "person-reverification": (1.1, "enableRAM"),
    "vehicle-reverification": (1.1, "enableRAM"),
    "animal-reverification": (1.1, "enableRAM"),
    "object-indexing": (7.5, "enableRAM"),
    "ai-summary": (12.5, None),
    "speech-to-text": (2.5, "enableSTT"),
    "lpr-legacy": (1.2, "enableLprRecognize"),
    "face-id-legacy": (1.5, "enableFaceRecognize"),
}


def _ai_feature_metrics():
    """Record<string, number> of TOPS per enabled feature, or {} when none applies."""
    return {name: tops for name, (tops, flag) in AI_FEATURE_TOPS.items()
            if flag is None or ai_setting_enabled(flag)}


# recognizeKeyFrames/RequestAI run on a small worker pool instead of a thread each: a burst
# of events (or a retroactive-processing backfill) would otherwise fetch and tag dozens of
# clips at once. Protect stops dispatching to a processor whose queue is over 200 (Protect
# M/851272:100-106), so a full queue here means something is wrong; drop rather than grow.
# Tasks that waited past DIYKEY_TASK_DROP_AGE_S (default 900 s, the "up to 15 minutes" delay
# of a full queue in Ubiquiti's AI Key FAQ) are discarded when dequeued. Protect has not given
# up yet: it waits 30 min for a tagging task, 3 min for describe/embeddings (M/630689:25
# resolveTaskTimeoutMs), so a dropped tagging task stays in progress there until that timeout.
_task_lock = threading.Lock()
_task_q = None
# queued/running count every task; queued_<group>/running_<group> also count the tasks of a
# group getTaskQueueInfo reports on its own ("ram": recognizeKeyFrames, "enhance": enhanceImage).
# completed/failed are process-lifetime totals, incremented once when the worker finishes a task.
_task_stats = {"queued": 0, "queued_ram": 0, "queued_enhance": 0, "running": 0,
               "running_ram": 0, "running_enhance": 0, "dropped": 0,
               "completed": 0, "failed": 0}
# A recognizeKeyFrames task also counts under "face"/"lpr" when it will run that model
# (UI_AUTO_FACE_RECOGNITION / UI_AUTO_LPR_RECOGNITION in getTaskQueueInfo).


def _task_group(tag):
    """Queue items carry the old `ram` bool, a group name or a tuple of group names (a task
    can belong to several: recognizeKeyFrames is "ram" plus "face"/"lpr"); True means "ram"."""
    if tag is True:
        return ("ram",)
    if isinstance(tag, (tuple, list)):
        return tuple(tag)
    return (tag,) if tag else ()


def _count(state, group, n):
    """Adjust `state` ("queued"/"running") and its group counters; caller holds _task_lock."""
    _task_stats[state] += n
    for g in _task_group(group):
        key = f"{state}_{g}"
        _task_stats[key] = _task_stats.get(key, 0) + n


def _env_number(name, default, cast=int):
    try:
        return cast(os.environ.get(name) or default)
    except ValueError:
        log.warning("%s=%r is not a number; using %s", name, os.environ.get(name), default)
        return cast(default)


_task_ctx = threading.local()  # wait_ms: how long the worker's current task sat in the queue


def _task_context(args):
    """Camera and event for the activity feed, from whichever dict argument carries them."""
    for arg in args:
        if isinstance(arg, dict):
            camera = arg.get("camera") or arg.get("cameraId")
            event = arg.get("event")
            detail = f"event {event}" if event else ""
            if camera:
                return str(camera), detail
    return "", ""


def _record_task(kind, ok, wait_ms, started, args, detail=""):
    camera, extra = _task_context(args)
    activity.record(STATE_DIR, kind, ok=ok, wait_ms=wait_ms,
                    total_ms=(time.monotonic() - started) * 1000,
                    camera=camera, detail=detail or extra)


def _task_worker(q):
    drop_age = _env_number("DIYKEY_TASK_DROP_AGE_S", 900, float)
    while True:
        queued_at, kind, fn, args, tag = q.get()
        group = _task_group(tag)
        age = time.monotonic() - queued_at
        with _task_lock:
            _count("queued", group, -1)
            stale = age > drop_age
            if stale:
                _task_stats["dropped"] += 1
            else:
                _count("running", group, 1)
        if stale:
            log.warning("%s task waited %.0fs (> DIYKEY_TASK_DROP_AGE_S=%.0f); dropped",
                        kind, age, drop_age)
            if kind == "recognizeKeyFrames" and len(args) > 3 and hasattr(args[3], "cancel"):
                args[3].cancel()
                if STATE_DIR:
                    clip_fetch.prune(os.path.join(STATE_DIR, "clips"))
            if STATE_DIR:
                _record_task(kind, False, age * 1000, time.monotonic(), args,
                             detail=f"dropped after {age:.0f}s in the queue")
            continue
        _task_ctx.wait_ms = age * 1000
        started = time.monotonic()
        ok = True
        try:
            fn(*args)
        except Exception:  # noqa: BLE001 -- one bad task must not kill the worker
            ok = False
            log.exception("%s task failed", kind)
        finally:
            with _task_lock:
                _count("running", group, -1)
                state = "completed" if ok else "failed"
                _task_stats[state] += 1
                for g in group:
                    key = f"{state}_{g}"
                    _task_stats[key] = _task_stats.get(key, 0) + 1
            # recognizeKeyFrames writes its own event with the per-stage timings.
            if STATE_DIR and kind != "recognizeKeyFrames":
                _record_task(kind, ok, age * 1000, started, args)


def _task_queue():
    """The task queue, with its DIYKEY_TASK_WORKERS workers started on first use."""
    global _task_q
    with _task_lock:
        if _task_q is None:
            _task_q = queue.Queue(maxsize=max(1, _env_number("DIYKEY_TASK_QUEUE_MAX", 200)))
            workers = max(1, _env_number("DIYKEY_TASK_WORKERS", 1))
            for n in range(workers):
                threading.Thread(target=_task_worker, args=(_task_q,), daemon=True,
                                 name=f"diykey-task-{n}").start()
            log.info("task queue: %d worker(s), max %d queued", workers, _task_q.maxsize)
        return _task_q


_summary_q = None


def _summary_queue():
    """The automatic-summary queue and its one worker, started on first use. Live 2026-11-09:
    a summary was about 30 s of each 60 s event on the only task worker, and 7 events waited
    past DIYKEY_TASK_DROP_AGE_S and were dropped."""
    global _summary_q
    with _task_lock:
        if _summary_q is None:
            _summary_q = queue.Queue(maxsize=max(1, _env_number("DIYKEY_TASK_QUEUE_MAX", 200)))
            threading.Thread(target=_task_worker, args=(_summary_q,), daemon=True,
                             name="diykey-summary").start()
        return _summary_q


def _submit_task(kind, fn, args, ram=False, group=None, extra_groups=(), q=None):
    """Queue fn(*args); False (and a warning) when the queue is full. ram=True is
    group="ram"; a group's tasks are also counted under queued_/running_<group>.
    extra_groups are further groups to count the task under (see _task_group). q is the
    queue to use, by default the main task queue."""
    q = _task_queue() if q is None else q
    group = _task_group("ram" if ram else group) + tuple(extra_groups)
    with _task_lock:
        try:
            q.put_nowait((time.monotonic(), kind, fn, args, group))
        except queue.Full:
            _task_stats["dropped"] += 1
            log.warning("task queue full (%d); dropped %s", q.maxsize, kind)
            return False
        _count("queued", group, 1)
    return True


_fast_lane = 0


def _fast_lane_count():
    with _task_lock:
        return _fast_lane


def _fast_lane_run(fn, *args):
    """Run fn(*args) counted in UI_TASK_FAST_LANE (on-demand summary thread body)."""
    global _fast_lane
    with _task_lock:
        _fast_lane += 1
    try:
        fn(*args)
    finally:
        with _task_lock:
            _fast_lane -= 1


def task_queue_stats():
    with _task_lock:
        return dict(_task_stats)


def _queue_snapshot():
    """The queue counters the reporter renders; only non-empty groups are listed. A group
    stays listed after its first task because the completed/failed totals are lifetime."""
    stats = task_queue_stats()
    out = {
        "all": {
            "queued": stats.get("queued", 0),
            "running": stats.get("running", 0),
            "dropped": stats.get("dropped", 0),
            "completed": stats.get("completed", 0),
            "failed": stats.get("failed", 0),
        }
    }
    for group in ("ram", "face", "lpr", "enhance", "stt"):
        queued = stats.get(f"queued_{group}", 0)
        running = stats.get(f"running_{group}", 0)
        completed = stats.get(f"completed_{group}", 0)
        failed = stats.get(f"failed_{group}", 0)
        if queued or running or completed or failed:
            out[group] = {"queued": queued, "running": running, "dropped": 0,
                          "completed": completed, "failed": failed}
    return out


def _runtime_snapshot_loop(state_dir):
    """Write the cross-process snapshot the orchestrator reporter reads."""
    while True:
        try:
            runtime_snapshot.write(
                state_dir,
                connected=bool(_runtime_connected and _runtime_connected.is_set()),
                console_host=_runtime_console_host,
                ai_mode=_ai_mode,
                queues=_queue_snapshot(),
                models=sorted(_ai_feature_metrics()),
            )
        except Exception:
            log.exception("runtime snapshot write failed")
        time.sleep(5)


class ActionError(Exception):
    """handle_action's way to fail a request: _consume sends it as the response head's
    errorCode/error (ucpv4_send_response's {"errorCode":%d,"error":"%m"} shape)."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


UNKNOWN_ACTION_CODE = -95
# Admin actions the firmware routes (ui-websocketd + syswrapper) that DIY-Key has nothing to do
# for; Protect expects them to succeed. locate stays an ack although supportLocate is false.
ACK_ONLY_ACTIONS = frozenset({
    "setInfo", "updateTimezone", "sshService", "locate",
    "updateLcmSettings", "setConsoleInfo", "RequestTts"})
# Actions handled by the if/elif chains in handle_action (the ones above are acks too).
HANDLED_ACTIONS = frozenset({
    "getInfo", "firmwareState", "updateFirmware", "networkStatus", "changeUserPassword",
    "changeAiInferAgentSettings", "diskInfo", "systemMetrics", "getTaskQueueInfo",
    "recognizeKeyFrames", "fastReverification", "enhanceImage", "enhanceImageGroup",
    "RequestAI", "factoryReset", "restoreDefault", "reboot", "changeDescribePrompts",
    "getSupportInfo", "speechToText"})
# EPERM: a speechToText for a camera outside DIYKEY_STT_CAMERAS.
STT_REFUSED_CODE = -1
_stt_refused_logged = set()
_ack_only_logged = set()
# Tokens are single-use: send X-Token only the first time a value is seen. Module-level so a
# factory reset can forget them (a re-adopt may legitimately reuse nothing, but stale entries
# would also suppress a repeated token).
_used_tokens = set()
# The live nl-search socket, so a factory reset can drop it (the loop only re-checks adoption
# between connections).
_nl_ws = None
# Set by a factoryReset/restoreDefault; _consume closes the ucp4 socket after the reply is sent.
_reset_pending = threading.Event()


def _factory_reset(action):
    """Un-adopt locally, like the firmware's restore_default (aikey-fw 2.2.8 syswrapper.sh
    restore_default ~L4334: `rm -rf /etc/persistent/cfg/*` drops controller.cfg, i.e. the
    adoption; resets the ui/ubnt credentials and the Protect PostgreSQL credential; then the
    unit reboots and comes back unadopted, X-Adopted false). Live 2026-11-07 22:32:47 (Protect
    7.3.74): removing the AI Key sent factoryReset {} then changeAiInferAgentSettings; an ack-only
    DIY-Key kept adopt_state.json, fell back to a tokenless reconnect and stayed 'connected' to an
    console that had forgotten it. We keep server.crt/server.key and the fw_version pin: the
    firmware's wipe covers cfg/httpd/ulcmd/db, not its identity or installed firmware version,
    and a fresh adopt POST pins our existing fingerprint."""
    log.info("action %r: factory reset -- clearing adoption state, dropping used tokens, closing "
             "ucp4 and nl-search; waiting for a fresh adopt POST (no tokenless reconnect)", action)
    config.clear_adopt_state(STATE_DIR)
    _used_tokens.clear()
    _clear_describe_prompts()  # a new console must send its own (its hash would otherwise match)
    _reset_pending.set()
    ws = _nl_ws
    if ws is not None:
        try:
            ws.close()
        except Exception:  # noqa: BLE001
            pass


DESCRIBE_PROMPTS_MAX_BYTES = 64000  # Protect's own limit
# Protect does not read the reply, so the code for a refused body only has to be non-zero.
INVALID_ARGUMENT_CODE = -22
IO_ERROR_CODE = -5  # EIO, errno-style like the codes above


def _decode_b64_strings(value):
    """Protect sends the prompt texts and schema base64-encoded; decoding keeps them readable."""
    if isinstance(value, dict):
        return {k: _decode_b64_strings(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_b64_strings(v) for v in value]
    if isinstance(value, str) and value:
        try:
            text = base64.b64decode(value, validate=True).decode("utf-8")
        except ValueError:  # binascii.Error and UnicodeDecodeError are ValueErrors
            return value
        if text and all(ch.isprintable() or ch in "\n\r\t" for ch in text):
            return text
    return value


def _change_describe_prompts(body):
    """Echoes Protect's own configHash: Protect resends the prompts until getInfo reports the same
    value."""
    body = body if isinstance(body, dict) else {}
    prompts, config_hash = body.get("describePrompts"), body.get("configHash")
    if prompts is None or not isinstance(config_hash, str) or not config_hash:
        log.warning("changeDescribePrompts without describePrompts/configHash: %s",
                    sorted(body))
        raise ActionError(INVALID_ARGUMENT_CODE, "changeDescribePrompts: missing fields")
    size = len(json.dumps(prompts, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    if size > DESCRIBE_PROMPTS_MAX_BYTES:
        log.warning("changeDescribePrompts: describePrompts is %d bytes (limit %d); not stored",
                    size, DESCRIBE_PROMPTS_MAX_BYTES)
        raise ActionError(INVALID_ARGUMENT_CODE,
                          f"describePrompts exceeds {DESCRIBE_PROMPTS_MAX_BYTES} bytes")
    try:
        config.write_describe_prompts(STATE_DIR, {
            "configHash": config_hash, "describePrompts": prompts,
            "decoded": _decode_b64_strings(prompts), "receivedAt": int(time.time() * 1000)})
    except OSError as e:
        # _consume only turns ActionError into an error reply; anything else would end the
        # connection. The stored hash stays the old one, so Protect sends the prompts again.
        log.warning("changeDescribePrompts: could not store the prompts: %s", e)
        raise ActionError(IO_ERROR_CODE, "changeDescribePrompts: could not store the prompts")
    log.info("changeDescribePrompts: stored %d bytes, configHash %s", size, config_hash)
    return {}


def _support_file(device_info):
    """Raw bytes: Protect accepts only a Buffer or a string here (ensureSupportFileReply)."""
    info = {
        "diykey": "DIY-Key support file",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "type": device_info.get("type"),
        "sysid": device_info.get("sysid") or "0xa5f0",
        "version": _fw_version(device_info),
        "uptime": int(time.time() - PROCESS_START),
        "adopted": config.is_adopted(STATE_DIR),
        "featureFlags": _feature_flags(),
        "aiMode": _ai_mode,
        "taskQueue": task_queue_stats(),
        "python": sys.version.split()[0],
        "platform": sys.platform,
    }
    try:
        info["systemMetrics"] = collect_system_metrics()
    except Exception as e:  # noqa: BLE001 -- a support file must not fail on one probe
        info["systemMetrics"] = repr(e)
    text = config.redact(json.dumps(info, indent=2, default=str)).encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        member = tarfile.TarInfo("diy-key-support.json")
        member.size, member.mtime = len(text), int(time.time())
        tar.addfile(member, io.BytesIO(text))
    return buf.getvalue()


def handle_action(head, body, device_info):
    global _ai_mode, _latest_fw
    action = head.get("action")
    log.info("<<< controller action=%r head=%s body=%s", action, head, body)

    if action == "getInfo":
        desc_hash = config.read_describe_prompts(STATE_DIR).get("configHash")
        return {
            "mac": device_info["mac_nosep"],
            "type": device_info["type"],
            # Firmware getInfo format (ui-websocketd strings): {"type":"%s","sysid":"%s",
            # "version":"%s","mac":"%W","uptime":%u,"poeType":"%s","storageSize":%u,
            # "featureFlags":%s}: sysid is the same "0xa5f0" string as x-sysid, uptime whole
            # seconds, storageSize a NUMBER here (diskInfo's is the string "%d").
            "sysid": device_info.get("sysid") or "0xa5f0",
            "uptime": int(time.time() - PROCESS_START),
            "storageSize": 256,
            "version": _fw_version(device_info),
            # Read live so ResetToDefaults/readopt can't leave this stale.
            "adopted": config.is_adopted(STATE_DIR),
            "deviceId": device_info["device_id"],
            "anonymousDeviceId": device_info["device_id"],
            # The console's host, not ours (used to build upload URLs).
            "connectionHost": device_info.get("console_host") or device_info["ip"],
            "poeType": "802.3bt",  # Protect sets requiredPoeType 802.3bt for an AI Key
            "featureFlags": {**(flags := _feature_flags()),
                             # Protect clamps anything but "deep" to basic (M/643837:72) and only
                             # sends deep to a capable key, so never echo "deep" we don't support.
                             "aiMode": _ai_mode if flags["supportDeepMode"] else "basic",
                             **({"describeConfigHash": desc_hash} if desc_hash else {})},
        }
    if action == "getSupportInfo":
        return _support_file(device_info)
    if action == "firmwareState":
        _latest_fw = (body or {}).get("latestFirmwareVersion") or _latest_fw
        return {}
    if action == "updateFirmware":
        target = _version_from_update_uri((body or {}).get("uri")) or _latest_fw
        if not target:
            log.warning("updateFirmware without a target version (uri=%r); ignoring",
                        (body or {}).get("uri"))
            return {}
        if device_info.get("ws") is not None:
            threading.Thread(target=_simulate_update,
                             args=(device_info["ws"], target, body, device_info["mac_nosep"]),
                             daemon=True).start()
        else:
            config.pin_fw_version(STATE_DIR, target)
        return {}
    if action == "networkStatus":
        # Protect reads linkSpeedMbps (and ssid/rssi, wifi only).
        return {"ip": device_info["ip"], "connected": True, "linkSpeedMbps": 1000}
    if action == "changeUserPassword":
        _apply_pg_password((body or {}).get("passwordNew"))
        return {}
    if action == "changeAiInferAgentSettings":
        body = body or {}
        if body.get("modelMode"):
            _ai_mode = body["modelMode"]
            log.info("AI mode set to %s", _ai_mode)
        settings = {k: v for k, v in body.items() if k != "modelMode"}
        if settings:
            _ai_settings.update(settings)
            log.info("AI settings now %s", _ai_settings)
        return {}
    if action == "changeDescribePrompts":
        return _change_describe_prompts(body)
    if action == "diskInfo":
        # Protect parses storageSize as a numeric string into featureFlags.storageSize;
        # 128 makes it the UP-AI-KEY-128 variant, anything else the 256 GB OrinNX256.
        return {"storageSize": "256"}
    if action == "systemMetrics":
        # CONFIRMED from aikey-fw 2.2.8: `ui-websocketd` serves the object written by
        # uaibd/hwmon/aikey_monitor.py, a flat {name,value} array whose CPU/GPU/Memory are
        # fractions 0-1 (the monitor averages 1 s samples over 30 s, then 300 s, and divides
        # the percentage by 100). Protect's UsageChart plots 100*value on a 0-100 axis
        # (unifi-protect-ui-internal vantage.js, `y:100*e.value`), so raw percentages pin the
        # graph at the top. Keep the reply fractions and do not add an NPU entry: CPU, GPU
        # and Memory are the graph series. system_stats holds the cached block average.
        raw = collect_system_metrics()
        ram_total = raw["ram"].get("totalKilobytes")
        ram_avail = raw["ram"].get("availableKilobytes")
        ram_used = raw["ram"].get("usedFraction")
        if ram_used is None:
            ram_used = ((ram_total - ram_avail) / ram_total
                        if ram_total and ram_avail is not None else 0.0)
        metrics = [
            {"name": "CPU", "value": round((raw["cpu"]["load"] or 0.0) / 100, 4)},
            {"name": "GPU", "value": round((raw["gpu"]["load"] or 0.0) / 100, 4)},
            {"name": "Memory", "value": round(ram_used, 4)},
        ]
        psql = _psql_usage()
        if psql is not None:
            metrics.append({"name": "PsqlUsage", "value": psql})
        log.info("systemMetrics -> %s", metrics)
        reply = {"systemMetrics": metrics}
        ai_metrics = _ai_feature_metrics()
        if ai_metrics:
            reply["aiFeatureMetrics"] = ai_metrics
        return reply
    if action == "getTaskQueueInfo":
        # CONFIRMED schema: six numeric counters. `{}` fails validation silently on every
        # ~5 s poll (Protect M/691057:234-240). UI_TASK_NUM is what this key really holds
        # (queued + running), which Protect uses to pick the least-loaded processor;
        # UI_AUTO_RAM the recognizeKeyFrames share of it, UI_MANUAL_FACE_ENHANCE the
        # enhanceImage share (the Faces page "Enhance" button: Protect M/851272:188-206),
        # UI_AUTO_STT the speechToText share. We never enhance on our own (UI_AUTO_FACE_ENHANCE).
        stats = task_queue_stats()
        return {
            "UI_AUDIO_RAM": 0,
            "UI_AUTO_FACE_ENHANCE": 0,
            # Firmware's ui-websocketd getTaskQueueInfo also names UI_AUTO_FACE_RECOGNITION,
            # UI_AUTO_LPR_RECOGNITION and UI_TASK_FAST_LANE (strings of aikey-fw 2.2.8
            # ui-websocketd). Face/LPR: recognizeKeyFrames tasks that will run that model.
            "UI_AUTO_FACE_RECOGNITION": (stats.get("queued_face", 0)
                                         + stats.get("running_face", 0)),
            "UI_AUTO_LPR_RECOGNITION": (stats.get("queued_lpr", 0)
                                        + stats.get("running_lpr", 0)),
            # Fast lane = on-demand work that bypasses the queue. Ours are the on-demand
            # RequestAI summary threads, counted in _fast_lane while in flight.
            "UI_TASK_FAST_LANE": _fast_lane_count(),
            "UI_AUTO_RAM": stats.get("queued_ram", 0) + stats.get("running_ram", 0),
            "UI_AUTO_STT": stats.get("queued_stt", 0) + stats.get("running_stt", 0),
            "UI_MANUAL_FACE_ENHANCE": (stats.get("queued_enhance", 0)
                                       + stats.get("running_enhance", 0)),
            "UI_TASK_NUM": stats["queued"] + stats["running"],
        }
    if action == "recognizeKeyFrames":
        # Confirmed live: the console asks us to deep-analyse a clip, then we
        # POST the result (multipart field `ram`) to the console's resUrl.
        # Face/LPR share of the queue for getTaskQueueInfo: the models run when _wanted_metas
        # has entries for them (same gates as _handle_recognize).
        # After an idle unload, start reloading the VLM now; tagging runs before the summary.
        vlm_describe.prewarm()
        wanted = _wanted_metas(body or {})
        extra = tuple(g for g in ("face", "lpr") if g in wanted)
        fetch = _Prefetch()
        if _submit_task("recognizeKeyFrames", _handle_recognize,
                        (device_info["console_host"], device_info["mac_nosep"], body, fetch),
                        ram=True, **({"extra_groups": extra} if extra else {})):
            # Only download once the queue has accepted the task; a full queue or a
            # later stale drop must not spend a fetch on work that will be discarded.
            fetch.start(_start_prefetch(device_info["console_host"],
                                        device_info["mac_nosep"], body))
    elif action == "fastReverification":
        # Second Stage Verification from per-thumbnail JPEGs (or a clip when Protect falls
        # back), aikey-fw 2.2.8 syswrapper.sh:3324-3640. Same queue as the other model work.
        _submit_task("fastReverification", _handle_fast_reverification,
                     (device_info["console_host"], device_info["mac_nosep"], body))
    elif action == "enhanceImage":
        # Faces page "Enhance" (Protect M/851272:188-206): ack now, fetch/enhance/upload the
        # face JPEG from the queue; Protect learns the outcome from the resUrl upload.
        _submit_task("enhanceImage", _handle_enhance_image,
                     (device_info["console_host"], device_info["mac_nosep"], body),
                     group="enhance")
    elif action == "enhanceImageGroup":
        # Faces page group portrait (firmware download_image_to_enhance_group_from_json,
        # SW:1672-1704): same queue and UI_MANUAL_FACE_ENHANCE share as enhanceImage.
        _submit_task("enhanceImageGroup", _handle_enhance_image_group,
                     (device_info["console_host"], device_info["mac_nosep"], body),
                     group="enhance")
    elif action == "RequestAI" and str((body or {}).get("targetUri") or "").endswith(
            DESCRIBE_URI):
        # Deep-mode describe (Protect 7.3.74): runs on the shared worker
        # pool; in deep mode RAM is off (M/851272:119) so that queue holds only these.
        _submit_task("describe", _handle_describe,
                     (device_info["console_host"], device_info["mac_nosep"], body,
                      _fw_version(device_info), time.monotonic()))
    elif action == "RequestAI" and str((body or {}).get("targetUri") or "").endswith(
            EMBED_URI):
        _submit_task("generateEmbeddings", _handle_generate_embeddings,
                     (device_info["console_host"], device_info["mac_nosep"], body))
    elif action == "RequestAI" and str((body or {}).get("targetUri") or "").endswith(
            VLM_ON_DEMAND_URI):
        # On-demand AI Summary (visionToLanguage, Protect M/309156:20-47). requestAi gives up
        # after 15 s (M/490990:11-24), so it gets its own thread: queued behind a burst of
        # recognizeKeyFrames clips on the default single worker it would always time out.
        threading.Thread(target=_fast_lane_run,
                         args=(_on_demand_summary, device_info["console_host"],
                               device_info["mac_nosep"], body),
                         daemon=True, name="diykey-vlm-on-demand").start()
    elif action == "RequestAI" and str((body or {}).get("targetUri") or "").endswith(
            SEGMENT_URI):
        # Tap-to-find (fetchSegments, M/370427). Same 15 s requestAi limit as the summary.
        threading.Thread(target=_fast_lane_run,
                         args=(_segment_video, device_info["console_host"],
                               device_info["mac_nosep"], body),
                         daemon=True, name="diykey-segment-video").start()
    elif action == "RequestAI" and str((body or {}).get("targetUri") or "").endswith(
            SEGMENT_IMAGE_URI):
        threading.Thread(target=_fast_lane_run,
                         args=(_segment_image, device_info["console_host"],
                               device_info["mac_nosep"], body),
                         daemon=True, name="diykey-segment-image").start()
    elif action == "RequestAI":
        # targetUri (":7788/v1/models/<model>/inference") means "call your own
        # local gateway": there is no console callback into :7788.
        _submit_task("RequestAI", _post_request_ai_result,
                     (device_info["console_host"], device_info["mac_nosep"], body))
    elif action == "reboot":
        # Leave the socket open: Protect waits for this reply, and the delayed exit closes it.
        _request_restart("reboot RPC")
        return {}
    elif action == "speechToText":
        _accept_speech_to_text(device_info, body or {})
    elif action in ("factoryReset", "restoreDefault"):
        _factory_reset(action)
    elif action in ACK_ONLY_ACTIONS:
        # The firmware handles these (syswrapper/ui-websocketd) but they mean nothing to a
        # software key; an empty ack keeps Protect's RPC from failing. Said once per name.
        if action not in _ack_only_logged:
            _ack_only_logged.add(action)
            log.info("action %r is ack-only (nothing to do on DIY-Key)", action)
    elif action not in HANDLED_ACTIONS:
        # The firmware's router logs "Unknown action: %r" and fails the request with
        # errorCode -95 (EOPNOTSUPP; aikey-fw 2.2.8 ui-websocketd aikey_route_on_request
        # falls through with w20=-95, echoed by ucpv4_echo_response). An empty ack would
        # tell Protect an unimplemented feature worked.
        log.warning("Unknown action: %r (replying errorCode %d)", action, UNKNOWN_ACTION_CODE)
        raise ActionError(UNKNOWN_ACTION_CODE, f"Unknown action: {action}")
    return {}


def _accept_speech_to_text(device_info, body):
    """Queue a speechToText task, or raise ActionError. An ack tells Protect the transcript is
    coming, so without STT, or for a camera outside DIYKEY_STT_CAMERAS, the request fails."""
    if not speech_to_text.enabled():
        log.warning("speechToText refused: DIYKEY_STT is off")
        raise ActionError(UNKNOWN_ACTION_CODE, "speechToText is not supported")
    camera = str(body.get("camera") or "")
    if not speech_to_text.camera_allowed(camera):
        if camera not in _stt_refused_logged:
            _stt_refused_logged.add(camera)
            log.warning("speechToText refused for camera %s: not in DIYKEY_STT_CAMERAS", camera)
        raise ActionError(STT_REFUSED_CODE, "speechToText is not enabled for this camera")
    _submit_task("speechToText", _handle_speech_to_text,
                 (device_info["console_host"], device_info["mac_nosep"], body), group="stt")


def _handle_speech_to_text(console_host, mac_nosep, body):
    """Fetch the audio-only export (reqUrl), transcribe it and POST {camera, event, stt} to
    resUrl (/internal/aiprocessors/speech-to-text, IS-STT). Nothing is posted when a step
    fails: Protect then fails the task at its timeout instead of storing an empty transcript."""
    camera, event = body.get("camera"), body.get("event")
    req_url, res_url = body.get("reqUrl"), body.get("resUrl")
    try:
        start, end = int(body["start"]), int(body["end"])
    except (KeyError, TypeError, ValueError):
        start = end = None
    if not (camera and event and req_url and res_url and STATE_DIR) or start is None:
        log.warning("speechToText without camera/event/start/end/reqUrl/resUrl (or state dir)"
                    ": %s", {k: body.get(k) for k in ("camera", "event", "start", "end")})
        return
    stt_dir = os.path.join(STATE_DIR, "clips", "stt")
    hdr, cert = _callback_headers(mac_nosep), (CERT_PATH, KEY_PATH)
    t0 = time.monotonic()
    clip = clip_fetch.fetch_clip(clip_fetch.mp4_url(console_host, CONSOLE_INTERNAL_API_PORT,
                                                    req_url), hdr, cert, stt_dir, event)
    fetch_ms = int((time.monotonic() - t0) * 1000)
    if not clip:
        log.warning("speechToText event=%s: no audio export; nothing posted", event)
        return
    try:
        stt, timing = speech_to_text.transcript(clip, start, end,
                                                clip_fetch.real_start(clip, start))
    except Exception as e:  # noqa: BLE001 -- ffmpeg, the server or its reply
        log.warning("speechToText event=%s failed: %r; nothing posted", event, e)
        return
    finally:
        for path in (clip, clip + ".start"):
            try:
                os.remove(path)
            except OSError:
                pass
    # An empty list stores no rows and leaves the event's metadata alone, but completes the
    # task (saveSpeechToText); the route accepts it (z.array, no minimum).
    out = {"camera": camera, "event": event, "stt": stt}
    url = _abs_url(console_host, res_url)
    summary = (f"speechToText event={event} camera={camera}: {len(stt)} segments, "
               f"{sum(len(e['text']) for e in stt)} chars, fetch={fetch_ms} ms "
               f"wav={timing['wav']} ms stt={timing['stt']} ms")
    try:
        resp = requests.post(url, headers=hdr, json=out, cert=cert, verify=False, timeout=15)
        log.info("%s; POST -> %s: %s", summary, resp.status_code, resp.text[:100])
    except requests.RequestException as e:
        log.warning("%s; POST %s failed: %r", summary, url, e)


def _second_verifier_result(params: dict) -> dict:
    """Same placeholder shape as stage4_modelserver/model_server.py's
    _second_verifier_result. Schema confirmed from the real
    models/second_verifier.py; values stay placeholders until real inference."""
    rows = []
    for entry in _flatten_meta(params.get("thumbnailMeta")):
        ts = entry.get("ts")
        roi = entry["roi"]
        object_type = str(roi.get("objectType") or "").lower()
        rows.append({
            "thumbnailMs": ts,
            "trackerID": int(roi.get("trackerID", roi.get("trackerId", -1))),  # schema: number
            "objectType": object_type,
            "isValidDetection": True,
            "detectedAs": object_type,
            "modelRunStatus": "skipped",
            "iouScore": None,
            # Protect overwrites the detection's confidence with this (saveReverification,
            # Protect 7.3.74).
            "detectionConfidence": round(float(roi.get("confidence") or 0) / 100, 3),
            "detectionConfidenceList": [],
        })
    return {
        "cameraId": params.get("camera", ""),
        "eventId": params.get("event", ""),
        "status": "success",
        "scoreThresholdApplied": params.get("score_threshold", 0.5),
        "preProcessMs": 0,
        "inferMs": 0,
        "timeElapsedMs": 0,
        "verificationResults": rows,
    }


def _callback_headers(mac_nosep):
    return {
        "x-ident": mac_nosep.upper(),
        "x-type": "UP-AI-KEY",
        "x-sysid": "0xa5f0",
    }


VERIFY_PAD_MS = 2000


def _verify_window(req_url, moments, pad_ms=VERIFY_PAD_MS):
    """(reqUrl, start ms) for the verification clip. Protect's export can have start == end
    (one thumbnail), which leaves no frame to grab, so an export that doesn't cover every
    thumbnail is replaced by the thumbnails +- pad_ms."""
    parts = urlsplit(req_url)
    query = dict(parse_qsl(parts.query))
    start, end = query.get("start", ""), query.get("end", "")
    if start.isdigit() and end.isdigit() and int(start) <= moments[0] and moments[-1] <= int(end) \
            and int(end) > int(start):
        return req_url, int(start)
    if not (start.isdigit() and end.isdigit()):
        return req_url, int(start) if start.isdigit() else moments[0]
    query["start"], query["end"] = str(moments[0] - pad_ms), str(moments[-1] + pad_ms)
    return urlunsplit(parts._replace(query=urlencode(query))), moments[0] - pad_ms


def _verify_from_clip(params, mac_nosep, console_host):
    """Second Stage Verification on the event's own frames: fetch reqUrl (the export around
    the thumbnails) as MP4, grab each thumbnail time, classify each box. None when there is
    no tagger model or the clip/frames can't be had, so the placeholder goes back instead."""
    tagger = _get_tagger()
    req_url = params.get("reqUrl")
    if not tagger or not req_url or not STATE_DIR:
        return None
    t0 = time.monotonic()
    moments = sorted({e.get("ts") for e in params.get("thumbnailMeta") or [] if e.get("ts")}
                     | set(params.get("thumbnailMs") or []))
    if not moments:
        return None
    req_url, start = _verify_window(req_url, moments)
    clips_dir = os.path.join(STATE_DIR, "clips")
    clip = clip_fetch.fetch_clip(
        clip_fetch.mp4_url(console_host, CONSOLE_INTERNAL_API_PORT, req_url),
        _callback_headers(mac_nosep), (CERT_PATH, KEY_PATH), clips_dir,
        f"{params.get('event') or 'event'}-verify")
    if not clip:
        return None
    frames = clip_fetch.extract_frames(clip, start, moments)
    clip_fetch.prune(clips_dir)
    if not frames:
        return None
    try:
        result = second_verifier.verify(tagger, frames, params)
    except Exception as e:  # noqa: BLE001 -- fall back to the placeholder
        log.warning("verification failed for event %s: %r", params.get("event"), e)
        return None
    pre_ms = int((time.monotonic() - t0) * 1000) - result["inferMs"]
    result["preProcessMs"] = max(0, pre_ms)
    result["timeElapsedMs"] = result["preProcessMs"] + result["inferMs"]
    return result


def _post_request_ai_result(console_host, mac_nosep, task_body):
    target_uri = task_body.get("targetUri", "")
    res_url = task_body.get("resUrl")
    payload = task_body.get("payload", {})
    action = payload.get("action", "classify")
    params = payload.get("params", {})

    model_name = "unknown"
    m = re.search(r"/v1/models/([^/]+)/inference", target_uri)
    if m:
        model_name = m.group(1)
    elif target_uri.endswith(SEARCH_RERANK_URI):
        model_name = "search-reranking"

    if model_name in ("second_verifier_mlabel", PPE_MODEL):
        # ppe_mlabel and second_verifier_mlabel are both person/vehicle/animal
        # multilabel models over the claimed boxes; the reply schema is the same.
        result = _verify_from_clip(params, mac_nosep, console_host) \
            or _second_verifier_result(params)
    else:
        log.warning("RequestAI for unhandled model %r, reporting it as unsupported", model_name)
        result = {"error": f"unhandled model {model_name}"}

    response_body = {
        "model": model_name,
        "action": action,
        "inference_time_ms": float(result.get("inferMs", 0.0))
        if isinstance(result, dict) else 0.0,
        "result": result,
    }

    if not res_url:
        log.warning("RequestAI task had no resUrl, nothing to post (result=%s)", response_body)
        return
    url = _abs_url(console_host, res_url)
    try:
        resp = requests.post(url, headers=_callback_headers(mac_nosep), json=response_body,
                             cert=(CERT_PATH, KEY_PATH), verify=False, timeout=15)
        rows = result.get("verificationResults") if isinstance(result, dict) else None
        log.info("RequestAI %s %s: POST %s -> %s: %s (body keys=%s, rows=%s)", model_name,
                 _result_ids(res_url, params.get("event")), url, resp.status_code,
                 resp.text[:2000], sorted(response_body),
                 len(rows) if isinstance(rows, list) else "-")
    except requests.RequestException as e:
        log.warning("RequestAI %s %s: POST %s failed: %r", model_name,
                    _result_ids(res_url, params.get("event")), url, e)


def _handle_fast_reverification(console_host, mac_nosep, body):
    """fastReverification (aikey-fw 2.2.8 syswrapper.sh:3324-3640): re-classify the boxes of
    thumbnailMeta and POST the verdict as multipart field `reverification` to resUrl.

    reqUrl is a list of image URLs, one per thumbnailMs (fast path, downloaded as-is), or a
    single clip URL (fallback: grab each thumbnail time from it). The firmware drops a
    thumbnail whose download fails or that has no thumbnailMeta entry, aborts when the list
    and thumbnailMs lengths differ, and hands the frames to its ReverificationProc model;
    here the frames go through second_verifier (the same boxes-vs-detector logic as
    RequestAI/second_verifier_mlabel) and the flat reverificationInferenceSchema result is
    posted. With no detector or no frames at all the placeholder (every box left valid,
    modelRunStatus "skipped") goes back, as for RequestAI, so Protect's task still ends."""
    body = body or {}
    camera_id, event_id = body.get("camera"), body.get("event")
    res_url, req_url = body.get("resUrl"), body.get("reqUrl")
    moments = list(body.get("thumbnailMs") or [])
    metas = {e.get("ts"): e for e in body.get("thumbnailMeta") or []}
    if not res_url or not STATE_DIR:
        log.warning("fastReverification without resUrl (or state dir): %s", body)
        return
    if isinstance(req_url, list) and len(req_url) != len(moments):
        log.warning("fastReverification %s: reqUrl has %d images but thumbnailMs %d; aborting "
                    "like the firmware", event_id, len(req_url), len(moments))
        return
    params = {"camera": camera_id, "event": event_id,
              "thumbnailMeta": [metas[ts] for ts in moments if ts in metas] if moments
              else list(metas.values()),
              "score_threshold": body.get("score_threshold", 0.8)}
    headers, cert = _callback_headers(mac_nosep), (CERT_PATH, KEY_PATH)
    clips_dir = os.path.join(STATE_DIR, "clips")
    frames = {}
    if isinstance(req_url, list):
        out_dir = os.path.join(clips_dir, f"{re.sub(r'[^A-Za-z0-9_.-]', '_', str(event_id))}"
                                          "-reverify-images")
        for ts, url in zip(moments, req_url):
            if not url or ts not in metas:
                continue
            path = clip_fetch.fetch_image(_abs_url(console_host, url), headers, cert,
                                          os.path.join(out_dir, f"{camera_id}_{ts}.jpg"))
            if path:
                frames[ts] = path
    elif isinstance(req_url, str) and req_url and moments:
        clip = clip_fetch.fetch_clip(clip_fetch.mp4_url(console_host, CONSOLE_INTERNAL_API_PORT,
                                                        req_url),
                                     headers, cert, clips_dir, f"{event_id}-reverify")
        if clip:
            start = body.get("start")
            frames = clip_fetch.extract_frames(clip, int(start) if start is not None
                                               else min(moments), sorted(moments))
    clip_fetch.prune(clips_dir)
    result = None
    tagger = _get_tagger()
    if tagger:
        t0 = time.monotonic()
        try:
            result = second_verifier.verify(tagger, frames, params)
            result["timeElapsedMs"] = int((time.monotonic() - t0) * 1000)
        except Exception as e:  # noqa: BLE001 -- fall back to the placeholder
            log.warning("fastReverification failed for event %s: %r", event_id, e)
    result = result or _second_verifier_result(params)
    log.info("fastReverification %s: %d/%d frames, %d verdicts", event_id, len(frames),
             len(moments), len(result["verificationResults"]))
    url = _abs_url(console_host, res_url)
    files = {"reverification": ("reverification.json", json.dumps(result), "application/json")}
    try:
        resp = requests.post(url, headers=headers, files=files, cert=cert, verify=False,
                             timeout=30)
        log.info("fastReverification %s: POST %s [reverification] -> %s: %s",
                 _result_ids(res_url, event_id), url, resp.status_code, resp.text[:500])
    except requests.RequestException as e:
        log.warning("fastReverification %s: POST %s failed: %r", _result_ids(res_url, event_id),
                    url, e)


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


def _warm_one(name, fn):
    try:
        t0, m0 = time.monotonic(), _footprint_mb()
        fn()
        log.info("%s warm-up took %.1f s%s", name, time.monotonic() - t0, _mem_note(m0))
    except Exception as e:  # noqa: BLE001 -- the first task will load it or report it
        log.warning("%s warm-up failed: %r", name, e)


def _warm_models():
    """Load every enabled model at startup, one at a time, RAM++ (the slowest) last. Live
    2026-11-09 15:45: an on-demand summary loaded SmolVLM first, took 18 s against Protect's
    15 s limit and got "Invalid upload token"."""
    import cv2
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
    if vlm_describe.enabled():
        _warm_one("VLM", lambda: vlm_describe.describe(blank))
    if speech_to_text.enabled():
        _warm_one("STT", speech_to_text.warm_up)
    if reid_model.enabled():
        _warm_one("re-ID", lambda: reid_model.embed(blank))
    if _enabled(os.environ, "DIYKEY_FACE"):
        _warm_one("face", lambda: (face_recog._models.infer_fn() or (lambda _: None))(blank))
    if _enabled(os.environ, "DIYKEY_FACE_ENHANCE"):
        _warm_one("face enhance",
                  lambda: face_enhance.enhance(cv2.imencode(".jpg", blank)[1].tobytes()))
    if _enabled(os.environ, "DIYKEY_LPR") and lpr.lpr_available():
        _warm_one("LPR", lambda: lpr._alpr_reader(blank))
    if package_detect.enabled():
        _warm_one("package", package_detect.warm_up)
    _warm_ram_plus()


def _warm_ram_plus():
    """Load RAM++ at startup with one blank frame, so the first event doesn't pay for it. Live
    2026-11-09: 1 min 41 s from CoreML's cache, inside the first tagged event after a restart."""
    try:
        m0 = _footprint_mb()  # with the tagger: YOLO's session is small next to RAM++
        tagger = _get_tagger()
        if tagger and tagger.plus:
            import numpy as np
            t0 = time.monotonic()
            tagger.plus.tags(np.zeros((tagger.plus.SIZE, tagger.plus.SIZE, 3), np.uint8))
            log.info("RAM++ warm-up took %.0f s%s", time.monotonic() - t0, _mem_note(m0))
    except Exception as e:  # noqa: BLE001 -- the first event will load it or report it
        log.warning("RAM++ warm-up failed: %r", e)


def _get_tagger():
    """The RAM tagger for DIYKEY_RAM_MODEL, loaded once; None when unset or broken."""
    global _tagger, _tagger_warned
    path = os.environ.get("DIYKEY_RAM_MODEL")
    if not path:
        # Say it once: without a model recognizeKeyFrames has no RAM result to send,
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
                _tagger = ram_tagger.RamTagger(path)
            except Exception as e:  # noqa: BLE001 -- a bad model must not stop results
                log.warning("RAM tagger for %s failed to load: %r", path, e)
                _tagger = False
        return _tagger or None


class _StageTimer:
    """Milliseconds per named stage of one task; mark(name) closes the stage just finished."""

    def __init__(self):
        self.start = self.last = time.monotonic()
        self.stages = {}
        self.frames = 0
        self.detail = ""  # inside the tags stage: ram_tagger.prof_format

    def mark(self, name):
        now = time.monotonic()
        self.stages[name] = self.stages.get(name, 0) + (now - self.last) * 1000
        self.last = now

    def total_ms(self):
        return (time.monotonic() - self.start) * 1000


def _handle_recognize(console_host, mac_nosep, body, fetch=None):
    """_recognize, then one "timing" line per event, even if it failed. Live 2026-11-09: events
    waited up to 842 s in the queue, and that could only be worked out from unrelated log
    lines. wait = queue, total = the work after it; a stage that did not run is left out.
    With a prefetch (fetch, a Future of _fetch_media), clip= and frames= are how long those
    took on the prefetch pool, outside total; fetchwait= is the part the worker still waited."""
    timer = _StageTimer()
    ok = True
    try:
        _recognize(console_host, mac_nosep, body, timer, fetch)
    except Exception:
        ok = False
        raise
    finally:
        objects = sorted({str(t).lower() for key in ("roiMeta", "thumbnailMeta")
                          for t in (e["roi"].get("objectType") or
                                    (e["roi"].get("attributes") or {}).get("objectType")
                                    for e in _flatten_meta(body.get(key))) if t})
        metas = [k for k in ("personMeta", "vehicleMeta", "faceMeta") if body.get(k)]
        if STATE_DIR:
            detail = ",".join(objects) or "-"
            if metas:
                detail += " · " + ",".join(metas)
            activity.record(STATE_DIR, "recognizeKeyFrames", ok=ok,
                            wait_ms=getattr(_task_ctx, "wait_ms", 0),
                            total_ms=timer.total_ms(), camera=body.get("camera") or "",
                            detail=detail, stages=timer.stages)
        log.info("event %s: timing ms camera=%s ramType=%s objects=%s metas=%s frames=%d "
                 "wait=%d total=%d %s", body.get("event"), body.get("camera"),
                 body.get("ramType"), ",".join(objects) or "-", ",".join(metas) or "-",
                 timer.frames, getattr(_task_ctx, "wait_ms", 0), timer.total_ms(),
                 " ".join([f"{name}={ms:.0f}" for name, ms in timer.stages.items()]
                          + ([timer.detail] if timer.detail else [])))


def _frame_moments(body):
    """(ram_moments, metas, meta_start, face_meta, meta_moments) for a video task: the key
    moments/thumbnails RAM tags, and the extra face/plate grabs."""
    start = int(body["start"])
    ram_moments = set(body.get("keyMoments") or []) | set(body.get("thumbnailMs") or [])
    metas = _wanted_metas(body)
    meta_start = _meta_start_ms(metas, start)
    face_meta = _flatten_meta(body.get("faceMeta")) if "face" in metas else []
    meta_moments = {_meta_wall_ms(e["ts"], meta_start)
                    for entries in (*metas.values(), face_meta) for e in entries}
    return ram_moments, metas, meta_start, face_meta, meta_moments


def _fetch_media(console_host, mac_nosep, body):
    """Download the task's clip and grab its frames: the console and ffmpeg part of an event,
    no models. {clip, frames, clip_ms, frames_ms}."""
    t = time.monotonic()
    clips_dir = os.path.join(STATE_DIR, "clips")
    url = clip_fetch.mp4_url(console_host, CONSOLE_INTERNAL_API_PORT, body.get("reqUrl"))
    clip = clip_fetch.fetch_clip(url, _callback_headers(mac_nosep), (CERT_PATH, KEY_PATH),
                                 clips_dir, body.get("event"))
    clip_ms = (time.monotonic() - t) * 1000
    t = time.monotonic()
    frames = {}
    if clip and body.get("start") is not None:
        ram_moments, *_, meta_moments = _frame_moments(body)
        # One ffmpeg pass list for both: the meta frames are extra grabs, not key moments.
        frames = clip_fetch.extract_frames(clip, int(body["start"]),
                                           sorted(ram_moments | meta_moments))
    return {"clip": clip, "frames": frames, "clip_ms": clip_ms,
            "frames_ms": (time.monotonic() - t) * 1000}


_prefetch_pool = None


class _Prefetch:
    """A prefetch future that only starts after the task queue admits the task."""

    def __init__(self):
        self.future = None
        self.cancelled = False
        self.ready = threading.Event()

    def start(self, future):
        if self.cancelled:
            if future is not None:
                future.cancel()
            return
        self.future = future
        self.ready.set()

    def result(self):
        self.ready.wait()
        return self.future.result() if self.future is not None else None

    def cancel(self):
        self.cancelled = True
        if self.future is not None:
            self.future.cancel()


def _start_prefetch(console_host, mac_nosep, body):
    """Start _fetch_media for a video task on the prefetch pool (DIYKEY_PREFETCH_WORKERS,
    default 2, 0 = off) and return its Future, or None. Downloads then overlap the one task
    worker's model work; the models stay one event at a time. Live 2026-11-10 08:40: an event
    waited 26.5 s on the single worker while the one ahead of it spent 39 s downloading."""
    global _prefetch_pool
    body = body or {}
    workers = _env_number("DIYKEY_PREFETCH_WORKERS", 2)
    if workers <= 0 or not body.get("reqUrl") or not STATE_DIR \
            or body.get("ramType") in ("image", "multipleImages"):
        return None
    with _task_lock:
        if _prefetch_pool is None:
            _prefetch_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="diykey-prefetch")
        pool = _prefetch_pool
    return pool.submit(_fetch_media, console_host, mac_nosep, body)


def _recognize(console_host, mac_nosep, body, timer, fetch=None):
    """Fetch the task's clip (or take the prefetched one), tag its key-moment and thumbnail
    frames, add face/plate parts when asked, and POST the result; then, for postVLM, a second
    POST with the summary. Every step is best effort: on a failure that part is left out."""
    camera_id, event_id = body.get("camera"), body.get("event")
    result = None
    parts, images, frames = {}, {}, {}
    scene = None
    delivery = package_detect.Delivery()
    req_url = body.get("reqUrl")
    if body.get("ramType") in ("image", "multipleImages") and STATE_DIR:
        # Retroactive processing (and image RAM): cropped JPEGs by imageId, no clip.
        ram_tagger.prof_reset()
        try:
            result = _recognize_images(console_host, mac_nosep, body)
        finally:
            timer.mark("tags")
            timer.detail = ram_tagger.prof_format(ram_tagger.prof_take())
    elif req_url and STATE_DIR:
        t0 = time.monotonic()
        clips_dir = os.path.join(STATE_DIR, "clips")
        media = None
        if fetch is not None:
            try:
                media = fetch.result()
            except Exception as e:  # noqa: BLE001 -- fetch again here instead
                log.warning("event %s: prefetch failed (%r); fetching now", event_id, e)
            timer.mark("fetchwait")
        if media is None:
            media = _fetch_media(console_host, mac_nosep, body)
            timer.mark("clip")  # the whole fetch; split below
            timer.stages["clip"] -= media["frames_ms"]
            timer.stages["frames"] = media["frames_ms"]
        else:
            # preProcessMs: the download and frame grabs happened before this worker started.
            t0 -= (media["clip_ms"] + media["frames_ms"]) / 1000
            timer.stages["clip"] = media["clip_ms"]
            timer.stages["frames"] = media["frames_ms"]
        clip = media["clip"]
        if clip and body.get("start") is not None:
            ram_moments, metas, meta_start, face_meta, meta_moments = _frame_moments(body)
            frames = media["frames"]
            timer.frames = len(frames)
            ram_frames = {ms: p for ms, p in frames.items() if ms in ram_moments}
            log.info("event %s: %d/%d frames (%d for face/lpr)", event_id, len(frames),
                     len(ram_moments | meta_moments), len(meta_moments - ram_moments))
            tagger = _get_tagger()
            timer.mark("load")
            if tagger and ram_frames:
                scene = scene_memory.observe(STATE_DIR, tagger, camera_id, event_id, ram_frames,
                                             _event_triggers(body))
                timer.mark("scene")
                ram_tagger.prof_reset()
                try:
                    delivery = package_detect.observe(STATE_DIR, camera_id, event_id, ram_frames,
                                                      _package_blockers(body), tagger)
                    # Only Protect's key moments/thumbnails: a keyMomentsTags row per extra
                    # face/plate grab would be a key moment Protect never asked about.
                    result = ram_tagger.build_result(
                        tagger, camera_id, event_id, ram_frames,
                        pre_ms=(time.monotonic() - t0) * 1000,
                        objects=_video_objects(body, frames), roi_meta=body.get("roiMeta"),
                        packages=delivery.packages)
                    result = scene_memory.filter_result(result, scene)
                    log.info("event %s: %s", event_id, result["description"])
                    _merge_images(images, package_detect.images(delivery.packages), "package",
                                  event_id)
                except Exception as e:  # noqa: BLE001
                    log.warning("RAM tagging failed for event %s: %r", event_id, e)
                    delivery.release()
                    delivery = package_detect.Delivery()
                timer.mark("tags")
                timer.detail = ram_tagger.prof_format(ram_tagger.prof_take())
            if metas:
                _add_face_lpr(parts, images, metas, frames, meta_start, camera_id, event_id,
                              face_meta=face_meta)
                timer.mark("face")
        clip_fetch.prune(clips_dir)
    accepted = _post_recognize_result(console_host, mac_nosep, body.get("resUrl"), camera_id,
                                      event_id, result, parts=parts or None,
                                      images=images or None)
    if accepted and result:
        delivery.commit()
    else:
        delivery.release()  # a package Protect never got is sent at a later event
    timer.mark("post")
    if body.get("postVLM") and vlm_describe.enabled():
        if _truthy(os.environ.get("DIYKEY_VLM_QUEUE", "1")):
            _submit_task("summary", _run_summary, (console_host, mac_nosep, body, frames, scene),
                         q=_summary_queue())
        else:
            _post_vlm_description(console_host, mac_nosep, body, frames, scene)
            timer.mark("summary")


def _run_summary(console_host, mac_nosep, body, frames, scene):
    """The summary POST on its own queue, with its own "timing" line."""
    t0 = time.monotonic()
    try:
        _post_vlm_description(console_host, mac_nosep, body, frames, scene)
    finally:
        log.info("event %s: timing ms summary camera=%s wait=%d total=%d", body.get("event"),
                 body.get("camera"), getattr(_task_ctx, "wait_ms", 0),
                 (time.monotonic() - t0) * 1000)


# Epoch ms from Sep 2001 up; anything smaller is an offset into the clip. Protect's own ts
# fields (keyMeta, thumbnailMeta, personMeta: Protect M/346308:89-100) all share one
# z.number() with nothing saying which; keyMoments/thumbnailMs are epoch ms (they seek
# against body.start), so epoch is the expected case and the offset branch a guard.
def _wanted_metas(body):
    """{"face": personMeta, "lpr": vehicleMeta} for the features this task should run.

    Each is on by default, matching getInfo.featureFlags; its DIYKEY_* key is an explicit
    off switch. Protect's AI setting is the second gate: the firmware deletes personMeta
    unless enableFaceRecognize (or pose) is on and vehicleMeta unless enableLprRecognize is
    (aikey-fw 2.2.8 syswrapper.sh:2456-2482), and Protect only adds them for cameras with
    the feature enabled on this processor (M/851272:421-425). faceMeta (Protect's own face
    boxes) is passed separately as face_meta (see _handle_recognize)."""
    metas = {}
    derived = _roi_derived_metas(body)
    # Protect 7.3.74: with "Legacy Camera Enhancement" on, changeAiInferAgentSettings can
    # still send enableFaceRecognize False, but those cameras' tasks arrive with ramType
    # 'videoWithRecognition': Protect already chose them for recognition, so the
    # per-processor flags are not consulted there. Other ramTypes keep the 7.3.70 gates
    # (explicit metas + enable flags).
    legacy = body.get("ramType") == "videoWithRecognition"
    if _enabled(os.environ, "DIYKEY_FACE") and (
            legacy or ai_setting_enabled("enableFaceRecognize")):
        person = _flatten_meta(body.get("personMeta"))
        if not person and "person" in derived:
            person = derived["person"]
        if person:
            metas["face"] = person
    if _enabled(os.environ, "DIYKEY_LPR") and (
            legacy or ai_setting_enabled("enableLprRecognize")):
        vehicle = _flatten_meta(body.get("vehicleMeta"))
        if not vehicle and "vehicle" in derived:
            vehicle = derived["vehicle"]
        vehicle = _event_vehicles(body, vehicle)
        if vehicle:
            metas["lpr"] = vehicle
    return metas


def _add_face_lpr(parts, images, metas, frames, meta_start, camera_id, event_id,
                  face_meta=None):
    """Run face_recog/lpr on the grabbed frames and add their parts and JPEGs. face_meta is
    Protect's own camera face boxes (body faceMeta, personMeta-shaped, roi flattened)."""
    import cv2
    bgr = {}  # ts as Protect sent it (both modules look frames up by that) -> BGR frame
    for entries in (*metas.values(), face_meta or []):
        for e in entries:
            if e["ts"] in bgr:
                continue
            path = frames.get(_meta_wall_ms(e["ts"], meta_start))
            img = cv2.imread(path) if path else None
            if img is not None:
                bgr[e["ts"]] = img
    for name, build in (("face", face_recog.build_face_result), ("lpr", lpr.build_lpr)):
        if name not in metas:
            continue
        try:
            if name == "face" and face_meta:
                try:
                    out = build(camera_id, event_id, bgr, metas[name], start_ms=meta_start,
                                face_meta=face_meta)
                except TypeError:  # face_recog without the face_meta keyword yet
                    out = build(camera_id, event_id, bgr, metas[name], start_ms=meta_start)
            elif name == "face":
                out = build(camera_id, event_id, bgr, metas[name], start_ms=meta_start)
            else:
                out = build(camera_id, event_id, bgr, metas[name])
        except Exception as e:  # noqa: BLE001 -- the other parts still go
            log.warning("%s failed for event %s: %r", name, event_id, e)
            continue
        if not out:
            log.info("event %s: no %s result", event_id, name)
            continue
        part, jpegs = out
        parts[name] = part
        _merge_images(images, jpegs, name, event_id)


def _merge_images(images, new, source, event_id):
    """Add `new` JPEGs ({key: bytes}) to `images` without replacing one already there: the
    multipart field is the snapshot trackerID, and face (+100000), plate (+200000) and package
    (+300000) ids are offset to stay clear of RAM's tracker ids, so a collision means an id
    scheme broke."""
    for key, jpeg in (new or {}).items():
        key = str(key)
        if key in images:
            log.warning("event %s: %s image %s collides with an earlier part's; kept the first",
                        event_id, source, key)
            continue
        images[key] = jpeg


def _vlm_key_ms(body, frames):
    """The ms of the still for the auto summary, picked like the AI Key 2.2.8 infer agent's
    keyFrameFile: of the thumbnailMeta moments (one full frame each), the one whose objects'
    confidences sum highest, the earliest on a tie. Without one, the first thumbnailMs frame
    (diy-key only), else the first key moment, as ui-vlm-agent falls back. None without a frame."""
    sums = {}
    for entry in _flatten_meta(body.get("thumbnailMeta")):
        try:
            ts = int(float(entry["ts"]))
            conf = float(entry["roi"].get("confidence") or 0)
        except (TypeError, ValueError):
            continue
        if ts in frames:
            sums[ts] = sums.get(ts, 0.0) + conf
    if sums:
        top = max(sums.values())
        return min(ts for ts, total in sums.items() if total == top)
    for ms in list(body.get("thumbnailMs") or []) + sorted(body.get("keyMoments") or []):
        if ms in frames:
            return ms
    return None


def _vlm_frame(body, frames):
    """Path of the frame _vlm_key_ms picks, or None."""
    ms = _vlm_key_ms(body, frames)
    return frames[ms] if ms is not None else None


# What triggered the event, for the auto summary. The firmware's auto summary gets no object
# type, box or history (fw 2.2.8 ui-vlm-agent app.py: one fixed prompt, one frame); Protect's Deep
# Understanding is the precedent for describing a crop of one object. From the whole frame a
# VLM describes passing cars as parked.
VLM_CROP_SCALE = 3.0  # boxes can land about 1 s off fast cars, so a tight crop misses them
VLM_EDGE_MARGIN = 20      # on 0..1000: a box this close to the frame edge is cut off or too near
VLM_EDGE_VEHICLE_SCALE = 1.5  # see _vlm_event_crop
_VLM_KIND = {"person": "person", "vehicle": "vehicle", "car": "vehicle", "truck": "vehicle",
             "bus": "vehicle", "motorcycle": "vehicle", "bicycle": "vehicle", "animal": "animal",
             "dog": "animal", "cat": "animal", "bird": "animal"}
_VLM_SUBJECT = {"person": ("person", "the person"), "vehicle": ("vehicle", "it"),
                "animal": ("animal", "it")}


def _valid_coord(coord):
    """[x, y, w, h] floats (0..1000) with a real area, or None."""
    try:
        x, y, w, h = (float(v) for v in coord[:4])
    except (TypeError, ValueError):
        return None
    return [x, y, w, h] if w > 0 and h > 0 else None


def _event_triggers(body):
    """[{ts, coord, objectType, trackerID}]: the objects that triggered this event, from
    thumbnailMeta, else roiMeta (roi a dict or a list; coord [x, y, w, h] on 0..1000)."""
    for key in ("thumbnailMeta", "roiMeta"):
        found = []
        for entry in _flatten_meta(body.get(key)):
            roi = entry["roi"]
            coord = _valid_coord(roi.get("coord"))
            try:
                ts = int(float(entry["ts"]))
            except (TypeError, ValueError):
                continue
            if coord:
                otype = roi.get("objectType") or (roi.get("attributes") or {}).get("objectType")
                found.append({"ts": ts, "coord": coord,
                              "objectType": str(otype).lower() if otype else None,
                              "trackerID": roi.get("trackerID", roi.get("trackerId"))})
        if found:
            return found
    return []


def _package_blockers(body):
    """[{ts, coord}] person and vehicle boxes Protect sent with the task (thumbnailMeta, roiMeta,
    personMeta, vehicleMeta), ts as wall-clock ms: a box inside one of them is being carried."""
    out = []
    metas = {k: _flatten_meta(body.get(k)) for k in ("personMeta", "vehicleMeta")}
    meta_start = _meta_start_ms(metas, int(body.get("start") or 0))
    for key in ("thumbnailMeta", "roiMeta", "personMeta", "vehicleMeta"):
        entries = metas.get(key) or _flatten_meta(body.get(key))
        for entry in entries:
            roi = entry["roi"]
            coord = _valid_coord(roi.get("coord"))
            otype = roi.get("objectType") or (roi.get("attributes") or {}).get("objectType")
            kind = ram_tagger.normalise_object_type(otype) or (
                "person" if key == "personMeta" else "vehicle" if key == "vehicleMeta" else "")
            if not coord or kind not in ("person", "vehicle"):
                continue
            try:
                ts = int(float(entry["ts"]))
            except (TypeError, ValueError):
                continue
            if key in metas:
                ts = _meta_wall_ms(ts, meta_start)
            out.append({"ts": ts, "coord": coord})
    return out


def _vlm_box_at_edge(coord):
    x, y, w, h = coord
    return (x < VLM_EDGE_MARGIN or y < VLM_EDGE_MARGIN or x + w > 1000 - VLM_EDGE_MARGIN
            or y + h > 1000 - VLM_EDGE_MARGIN)


def _vlm_trigger(triggers, key_ms):
    """The trigger box to describe on the key frame: a person if there is one, else the
    largest box. None when the key frame has no box."""
    group = [t for t in triggers if t["ts"] == key_ms]
    group = [t for t in group if t["objectType"] == "person"] or group
    return max(group, key=lambda t: t["coord"][2] * t["coord"][3], default=None)


def _vlm_event_crop(img, coord, object_type=None):
    """The box expanded to VLM_CROP_SCALE times its size about its centre, clamped to the frame
    and below the timestamp band the whole-frame path crops off; None if nothing is left.

    A vehicle box at the frame edge gets VLM_EDGE_VEHICLE_SCALE and keeps the band: the 3x crop
    would take in its neighbours and the band could cut it in half."""
    h, w = img.shape[:2]
    edge_vehicle = _VLM_KIND.get(object_type) == "vehicle" and _vlm_box_at_edge(coord)
    scale = VLM_EDGE_VEHICLE_SCALE if edge_vehicle else VLM_CROP_SCALE
    top = 0 if edge_vehicle else int(h * vlm_describe.CROP_TOP_FRAC)
    x, y, bw, bh = coord[0] * w / 1000, coord[1] * h / 1000, coord[2] * w / 1000, coord[3] * h / 1000
    cx, cy, half_w, half_h = x + bw / 2, y + bh / 2, bw * scale / 2, bh * scale / 2
    x0, x1 = max(0, int(cx - half_w)), min(w, int(cx + half_w))
    y0, y1 = max(top, int(cy - half_h)), min(h, int(cy + half_h))
    return img[y0:y1, x0:x1] if x1 - x0 >= 8 and y1 - y0 >= 8 else None


def _vlm_context(trigger):
    noun, pronoun = _VLM_SUBJECT.get(_VLM_KIND.get(trigger["objectType"]), ("object", "it"))
    return (f"This event was triggered by a moving {noun}. Describe {pronoun} and what "
            f"{'they are' if noun == 'person' else 'it is'} doing. "
            "Ignore parked or stationary objects.")


def _vlm_event_subject(body, frames):
    """(crop, context) for the object that triggered the event, or (None, None) to keep the
    firmware's whole-frame summary (setting off, no usable box, or no frame for it)."""
    import cv2
    if not _truthy(os.environ.get("DIYKEY_VLM_EVENT_CONTEXT", "1")):
        return None, None
    trigger = _vlm_trigger(_event_triggers(body), _vlm_key_ms(body, frames))
    img = cv2.imread(frames[trigger["ts"]]) if trigger else None
    crop = _vlm_event_crop(img, trigger["coord"], trigger["objectType"]) if img is not None else None
    return (crop, _vlm_context(trigger)) if crop is not None else (None, None)


def _post_vlm_description(console_host, mac_nosep, body, frames, scene=None):
    """postVLM: the AI Key's VLM agent posts a second multipart after the RAM result, with
    only ram={eventId, status, description} (ui-vlm-agent app.py:376-405). Protect reads a
    ram without keyMomentsTags as a description update to the event (M/315148:99-105,
    M/618986:72-74 -> saveRamDescriptionEnhancement M/543268:18-29). cameraId is added: the
    firmware omits it, but Protect's description schema requires it (M/315148:99-104).

    Summarises the triggering object when the task names one (see _vlm_event_subject), and
    `scene` (scene_memory) adds what changed and what to leave out. Only the description
    string differs: no fields are added."""
    import cv2
    camera_id, event_id = body.get("camera"), body.get("event")
    img, context = _vlm_event_subject(body, frames)
    if img is not None:
        text = vlm_describe.describe(img, context=context, crop_top=False)
    else:
        path = _vlm_frame(body, frames)
        img = cv2.imread(path) if path else None
        if img is None:
            log.info("event %s: postVLM but no frame to describe", event_id)
            return
        context = scene_memory.ignore_context(scene)
        text = vlm_describe.describe(img, context=context) if context else vlm_describe.describe(img)
    if not text:
        log.info("event %s: postVLM but no description", event_id)
        return
    text = scene_memory.summary_text(text, scene)
    log.info("event %s: summary %r (context %r)", event_id, text, context)
    _post_recognize_result(console_host, mac_nosep, body.get("resUrl"), camera_id, event_id,
                           {"cameraId": camera_id, "eventId": event_id, "status": "success",
                            "description": text})


def _abs_url(console_host, url):
    """A console-relative callback URL made absolute on the internal API port."""
    return url if url.startswith("http") else \
        f"https://{console_host}:{CONSOLE_INTERNAL_API_PORT}{url}"


def _result_ids(res_url=None, event=None):
    """'task=<id> event=<id>' for a result POST log line, '-' for what is not known."""
    # Of Protect's result routes only descriptions/:taskId and embeddings/:taskId name the task.
    m = re.search(r"/(?:descriptions|embeddings)/([^/?#]+)", str(res_url or ""))
    return f"task={m.group(1) if m else '-'} event={event or '-'}"


def _handle_enhance_image(console_host, mac_nosep, body):
    """enhanceImage: fetch reqUrl (the face JPEG), enhance it, upload to resUrl.

    The upload is the firmware's upload_image (aikey-fw 2.2.8 syswrapper.sh:3716-3735):
    multipart file + camera + type=face + smartDetectObject, which Protect's
    /aiprocessors/image/enhanced requires (400 without smartDetectObject, type != face or no
    file: M/761379:150-170). Like the firmware, the original goes up when enhancement is off or
    fails (syswrapper.sh:1623-1628) -- face_enhance.enhance already returns it on failure."""
    body = body or {}
    req_url, obj = body.get("reqUrl"), body.get("smartDetectObject")
    res_url = body.get("resUrl") or "/internal/aiprocessors/image/enhanced"
    if not req_url or not obj or not STATE_DIR:
        log.warning("enhanceImage without reqUrl/smartDetectObject (or state dir): %s", body)
        return
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", str(body.get("imageId") or obj))
    got = _fetch_and_enhance(console_host, mac_nosep, req_url, name)
    if not got:
        return
    original, jpeg = got
    files = {
        "file": (f"{name}.jpg", jpeg, "image/jpeg"),
        "camera": (None, str(body.get("camera") or "")),
        "type": (None, "face", "text/plain"),
        "smartDetectObject": (None, str(obj), "text/plain"),
    }
    _post_enhanced("enhanceImage", f"object={obj}", console_host, mac_nosep, res_url, files,
                   original, jpeg)


def _fetch_and_enhance(console_host, mac_nosep, req_url, name):
    """(original, jpeg) for the face image at req_url, or None when the fetch fails."""
    path = os.path.join(STATE_DIR, "clips", "enhance", f"{name}.jpg")
    if not clip_fetch.fetch_image(_abs_url(console_host, req_url), _callback_headers(mac_nosep),
                                  (CERT_PATH, KEY_PATH), path):
        return None
    try:
        with open(path, "rb") as f:
            original = f.read()
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    jpeg = face_enhance.enhance(original) if _enabled(os.environ, "DIYKEY_FACE_ENHANCE") \
        else original
    return original, jpeg


def _post_enhanced(kind, ident, console_host, mac_nosep, res_url, files, original, jpeg):
    url = _abs_url(console_host, res_url)
    try:
        resp = requests.post(url, headers=_callback_headers(mac_nosep), files=files,
                             cert=(CERT_PATH, KEY_PATH), verify=False, timeout=15)
        log.info("%s %s %s (%s, %d -> %d bytes): POST %s -> %s: %s", kind, _result_ids(res_url),
                 ident, "enhanced" if jpeg is not original else "original", len(original),
                 len(jpeg), url, resp.status_code, resp.text[:300])
    except requests.RequestException as e:
        log.warning("%s %s: POST %s failed: %r", kind, _result_ids(res_url), url, e)


def _handle_enhance_image_group(console_host, mac_nosep, body):
    """enhanceImageGroup: the face-group portrait variant of enhanceImage.

    Firmware download_image_to_enhance_group_from_json (aikey-fw 2.2.8 syswrapper.sh:1672-1704)
    reads reqUrl, resUrl, smartDetectObjectGroup and imageUpdatedAt, downloads reqUrl and
    upload_image_group (SW:3747-3780) posts multipart file + imageUpdatedAt + type=face +
    smartDetectObjectGroup. No camera and no smartDetectObject (the single-object route needs
    both, M/761379:150-170). imageUpdatedAt is echoed verbatim so Protect can tell whether the
    group's image changed while we worked. The original goes up when enhancement is off or
    fails, as for enhanceImage (SW:1884-1888). Protect 7.3.70 has no dispatcher for this
    action (not found in M); it exists in the firmware, so it is handled for a newer Protect."""
    body = body or {}
    req_url, group = body.get("reqUrl"), body.get("smartDetectObjectGroup")
    res_url = body.get("resUrl")
    if not req_url or not group or not res_url or not STATE_DIR:
        log.warning("enhanceImageGroup without reqUrl/resUrl/smartDetectObjectGroup (or state "
                    "dir): %s", body)
        return
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", f"group-{group}")
    got = _fetch_and_enhance(console_host, mac_nosep, req_url, name)
    if not got:
        return
    original, jpeg = got
    files = {
        "file": (f"{name}.jpg", jpeg, "image/jpeg"),
        "imageUpdatedAt": (None, str(body.get("imageUpdatedAt") if
                                     body.get("imageUpdatedAt") is not None else "")),
        "type": (None, "face", "text/plain"),
        "smartDetectObjectGroup": (None, str(group), "text/plain"),
    }
    _post_enhanced("enhanceImageGroup", f"group={group}", console_host, mac_nosep, res_url,
                   files, original, jpeg)


# Deep Understanding targets (Protect M/851272:196-255).
DESCRIBE_URI = ":7968/describe"
EMBED_URI = ":7445/generate-embeddings"
SEGMENT_URI = ":7445/segment-video"
SEGMENT_IMAGE_URI = ":7445/segment"
SEARCH_RERANK_URI = ":7445/search-reranking"
DESCRIBE_MODEL = "diykey-vlm"
PPE_MODEL = "ppe_mlabel"

# Protect's describe prompts (changeDescribePrompts) are keyed by describeComboKey and arrive
# base64. DIYKEY_DESCRIBE_ATTRS (off: a small VLM's JSON is unproven) runs the prompt for the
# session's main object for Protect's VLM-only attributes (carry, ageRange, vehicleBrand, ...).
# Without an objectType in the request, the frame's first family in this order.
_ATTR_FAMILIES = ("person", "vehicle", "animal")
# The detector has no face class; a face is found inside its person's box.
_BOX_FAMILY = {"face": "person"}
# Prompt keys to try per main object, first found wins: a face session uses its person's
# prompt when Protect sent no face one.
_PROMPT_KEYS = {"face": ("face", "face+person", "person")}


def _attribute_prompt(prompts, fam):
    """The stored prompt config for main object ``fam``, or None without a usable one."""
    for key in _PROMPT_KEYS.get(fam, (fam,)):
        cfg = prompts.get(key)
        if isinstance(cfg, dict) and cfg.get("systemPrompt") and cfg.get("userPrompt"):
            return cfg
    return None


def _describe_prompt_configs():
    """Stored describe prompts, decoded, keyed by describeComboKey ({} before any arrive)."""
    record = config.read_describe_prompts(STATE_DIR)
    # "prompts" is the file's other layout (decoded prompts only). Protect won't resend while
    # the stored hash matches, so it has to stay readable.
    prompts = record.get("decoded") or record.get("prompts")
    return prompts if isinstance(prompts, dict) else {}


def _clear_describe_prompts():
    try:
        os.remove(config.describe_prompts_path(STATE_DIR))
    except OSError:
        pass


def _attribute_labels(tagger, img, main_object=None, box=None, deadline=None):
    """VLM key:value labels for the session's main object with Protect's prompt for its type,
    or [] (off, no prompt, nothing detected, VLM failure, too little time left).

    main_object: _describe_main_object of the request, or None to take the frame's first
    family. box: that object's pixel box (x, y, w, h) from the request; without it, the
    largest detector box of the family. deadline: time.monotonic() by which the VLM must
    have answered."""
    if not _truthy(os.environ.get("DIYKEY_DESCRIBE_ATTRS")):
        return []
    prompts = _describe_prompt_configs()
    if not prompts:
        return []
    fam = main_object
    if box is None:
        if tagger is None:
            return []
        best = {}
        for label, _score, (x, y, bw, bh) in tagger.detect(img):
            f = next((f for f, members in ram_tagger.FAMILY.items() if label in members), None)
            if f and bw * bh > best.get(f, (0, None))[0]:
                best[f] = (bw * bh, (x, y, bw, bh))
        if fam is None:
            fam = next((f for f in _ATTR_FAMILIES if f in best and f in prompts), None)
        box = best.get(_BOX_FAMILY.get(fam, fam), (0, None))[1]
    cfg = _attribute_prompt(prompts, fam) if fam else None
    if box is None or cfg is None:
        return []
    h, w = img.shape[:2]
    x, y, bw, bh = box
    margin = float(cfg.get("bboxMargin") or 0)
    mx, my = (bw * margin, bh * margin) if margin < 1 else (margin, margin)
    x0, y0 = max(0, int(x - mx)), max(0, int(y - my))
    x1, y1 = min(w, int(x + bw + mx)), min(h, int(y + bh + my))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return []
    kwargs = {"kind": fam}
    if deadline is not None:
        left = deadline - time.monotonic()
        if left < DESCRIBE_MIN_CALL_S:
            log.info("describe attributes (%s) skipped: %.1f s left for the description",
                     fam, left)
            return []
        kwargs["timeout"] = left
    labels = vlm_describe.attributes(img[y0:y1, x0:x1], cfg["systemPrompt"], cfg["userPrompt"],
                                     **kwargs)
    log.info("describe attributes (%s): %s", fam, labels)
    return labels


def _request_box(coord, img):
    """The pixel box (x, y, w, h) of a request coord [x, y, w, h] (top-left, 0..1000 of the
    frame), or None when coord is not one."""
    try:
        x, y, bw, bh = (float(v) for v in coord[:4])
    except (TypeError, ValueError):
        return None
    if bw <= 0 or bh <= 0:
        return None
    h, w = img.shape[:2]
    return x * w / 1000, y * h / 1000, bw * w / 1000, bh * h / 1000


def _dict_entries(items):
    """The dict entries of a request list; a null or malformed entry is skipped."""
    return [x for x in items if isinstance(x, dict)] if isinstance(items, list) else []


def _as_int(value):
    """``value`` as an int (epoch ms), or None when it is not a number."""
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _describe_frame(console_host, mac_nosep, payload, main_object=None):
    """(img, coord): the BGR still a describe task is about, or None, and the main object's
    box in it when the request gives one. The still is the middle main_object entry (any
    object's when none is of that type) of the first video that yields a frame (Protect sends
    `videos` [{reqUrl, objects:[{ts, coord, objectType, objectId}]}] from the close pass and
    `images` [{reqUrl, thumbnailId, objectId, objectType}] from the open pass,
    composeDescribeCalls, Protect 7.3.74; reqUrl's start/end are epoch ms like every export),
    else the first fetched image of the main object (any image when none is; no coord).
    Entries that are not objects, and objects without a numeric ts, are skipped."""
    import cv2
    clips_dir = os.path.join(STATE_DIR, "clips")
    hdr, cert = _callback_headers(mac_nosep), (CERT_PATH, KEY_PATH)
    tag = re.sub(r"[^A-Za-z0-9_.-]", "_", str(payload.get("event") or "describe"))
    img, coord = None, None
    for i, video in enumerate(_dict_entries(payload.get("videos"))):
        req = video.get("reqUrl")
        if not isinstance(req, str):
            continue
        objs = sorted((o for o in _dict_entries(video.get("objects"))
                       if _as_int(o.get("ts")) is not None), key=lambda o: _as_int(o["ts"]))
        mine = [o for o in objs if main_object
                and ram_tagger.normalise_object_type(o.get("objectType")) == main_object]
        objs = mine or objs
        start = _as_int(dict(parse_qsl(urlsplit(req).query)).get("start"))
        if not objs or start is None:
            continue
        clip = clip_fetch.fetch_clip(clip_fetch.mp4_url(console_host, CONSOLE_INTERNAL_API_PORT,
                                                        req), hdr, cert, clips_dir,
                                     f"{tag}-describe{i}")
        if not clip:
            continue
        obj = objs[len(objs) // 2]
        moment = _as_int(obj["ts"])
        frames = clip_fetch.extract_frames(clip, start, [moment])
        img = cv2.imread(frames[moment]) if moment in frames else None
        if img is not None:
            coord = obj.get("coord") if mine else None
            break
    if img is None:
        images = list(enumerate(_dict_entries(payload.get("images"))))
        mine = [(i, im) for i, im in images if main_object
                and ram_tagger.normalise_object_type(im.get("objectType")) == main_object]
        for i, image in mine or images:
            req = image.get("reqUrl")
            path = os.path.join(clips_dir, "describe", f"{tag}-{i}.jpg")
            if (isinstance(req, str) and req
                    and clip_fetch.fetch_image(_abs_url(console_host, req), hdr, cert, path)):
                img = cv2.imread(path)
                if img is not None:
                    break
    clip_fetch.prune(clips_dir)
    return img, coord


# Protect labels a session by its main object, ranked person > face > vehicle > animal
# (pickPrimaryRepresentative, Protect 7.3.74).
_MAIN_OBJECT_RANK = ("person", "face", "vehicle", "animal")


def _describe_main_object(payload):
    """The family Protect ranks first among the describe request's objects (videos[].objects[],
    images[]), or None when none carries an objectType."""
    entries = [o for video in _dict_entries(payload.get("videos"))
               for o in _dict_entries(video.get("objects"))]
    entries += _dict_entries(payload.get("images"))
    types = {ram_tagger.normalise_object_type(o.get("objectType")) for o in entries}
    return next((t for t in _MAIN_OBJECT_RANK if t in types), None)


def _describe_labels(img, main_object=None, box=None):
    """Protect key:value attribute labels (gender:male, upperClothingColor:red,
    vehicleType:car, species:dog, ...) from the frame's ram_tagger tags when DIYKEY_RAM_MODEL
    loads, else None. Bare tags are not sent: sanitizeSessionLabels drops any label without
    a known "key:" (see ram_tagger.describe_labels).

    main_object: _describe_main_object of the request. When given, only labels of its family
    are kept (ram_tagger.main_family_labels). A color: label (from the vehicle's own crop) is
    added only when that is a vehicle; with None, when the frame's tags have a vehicle and no
    person. box: the vehicle's pixel box from the request, the same crop the attribute prompt
    gets; else the largest detector box."""
    tagger = _get_tagger()
    if not tagger:
        return None
    try:
        tags = [t["tag"] for t in tagger.tag_frame(img)]
        families = {ram_tagger.normalise_object_type(t) for t in tags}
        families |= {fam for fam, members in ram_tagger.FAMILY.items()
                     if any(t in members for t in tags)}
        requested = main_object
        if main_object is None:
            main_object = next((f for f in _MAIN_OBJECT_RANK if f in families), None)
        # [] rather than None: the frame's tags must not give the colour either.
        objects = (ram_tagger.vehicle_crop_objects(tagger, img, box)
                   if main_object == "vehicle" else [])
        labels = ram_tagger.main_family_labels(
            ram_tagger.describe_labels(tags, families, objects), requested)
    except Exception as e:  # noqa: BLE001 -- labels are optional
        log.warning("describe: tagging failed: %r", e)
        return None
    return labels or None


# Namespaces with one value per object. The VLM answers them from the main object's crop, the
# tagger from the whole frame, so the VLM's value wins. Lower-case: keys are compared so.
_SINGLE_VALUED_NAMESPACES = {"gender", "vehicletype", "species"}


def _merge_describe_labels(tag_labels, attrs, main_object=None):
    """The VLM's attribute labels first, then the tagger's not already there. A tagger color:
    comes from the vehicle's own crop and replaces every VLM color:, so the session keeps one
    colour. With the request's main_object, a VLM value for a _SINGLE_VALUED_NAMESPACES key
    drops the tagger's other values of it."""
    def key(label):
        return label.partition(":")[0].strip().lower()

    tag_labels, attrs = tag_labels or [], attrs or []
    if any(key(x) == "color" for x in tag_labels):
        attrs = [x for x in attrs if key(x) != "color"]
    if main_object:
        answered = {key(x) for x in attrs} & _SINGLE_VALUED_NAMESPACES
        tag_labels = [x for x in tag_labels if key(x) not in answered]
    return attrs + [x for x in tag_labels if x not in attrs]


def _describe_failed(payload, reason):
    ids = [im.get("objectId") for im in payload.get("images") or []
           if isinstance(im, dict) and im.get("objectId") is not None]
    return [{"objectId": oid, "reason": reason} for oid in ids] or [{"reason": reason}]


def _desc_embedding(text):
    """The description's e5 vector for descEmbedding, or None when e5 is off or fails."""
    if not e5_embed.enabled():
        if _truthy(os.environ.get("DIYKEY_DESC_EMBED")):
            log.warning("DIYKEY_DESC_EMBED needs DIYKEY_E5_MODEL (multilingual-e5-small); "
                        "descEmbedding omitted")
        return None
    if not _enabled(os.environ, "DIYKEY_DESC_EMBED"):
        return None
    try:
        vec = e5_embed.passage_embed(text)
    except Exception as e:  # noqa: BLE001 -- the description still goes out
        log.warning("describe: e5 embedding failed: %r", e)
        return None
    return vec if vec and len(vec) == e5_embed.DIM else None


# Just under the 3 minutes after which Protect fails a describe task (resolveTaskTimeoutMs,
# Protect 7.3.74); it does not enforce the request's own timeoutMs.
DESCRIBE_DEADLINE_S = 170.0
DESCRIBE_DEADLINE_BOUNDS_S = (10.0, 1800.0)
# With less time left than this, a VLM call would only time out.
DESCRIBE_MIN_CALL_S = 3.0
_describe_deadline_warned = set()


def _describe_deadline_s(env=None):
    """Seconds from a describe task's arrival by which its VLM calls must finish
    (DIYKEY_DESCRIBE_DEADLINE_S), or DESCRIBE_DEADLINE_S with one warning when the setting is
    not a number within DESCRIBE_DEADLINE_BOUNDS_S."""
    env = os.environ if env is None else env
    raw = (env.get("DIYKEY_DESCRIBE_DEADLINE_S") or "").strip()
    if not raw:
        return DESCRIBE_DEADLINE_S
    lo, hi = DESCRIBE_DEADLINE_BOUNDS_S
    try:
        value = float(raw)
    except ValueError:
        value = None
    if value is not None and lo <= value <= hi:
        return value
    if raw not in _describe_deadline_warned:
        _describe_deadline_warned.add(raw)
        log.warning("DIYKEY_DESCRIBE_DEADLINE_S=%r is not a number of seconds from %g to %g; "
                    "using %g", raw, lo, hi, DESCRIBE_DEADLINE_S)
    return DESCRIBE_DEADLINE_S


def _handle_describe(console_host, mac_nosep, task_body, version=None, received=None):
    """RequestAI :7968/describe (deep mode): describe one representative frame and POST
    {camera, event, pass, description, labels?, descEmbedding?, model, version?} to resUrl
    (/internal/aiprocessors/descriptions/<taskId>, schema M/761379:420-466). An empty
    description is how a failure is reported: saveDescriptions then logs "leaving session for
    retry" and completes the task instead of waiting out Protect's task timeout.
    descEmbedding fills smartDetectSessionsSearch.descEmbedding vector(384), the column session
    search ranks by (readRankedSessionIds): e5_embed's passage vector, sent
    when DIYKEY_E5_MODEL is set unless DIYKEY_DESC_EMBED=0. Without it no session is ever found.

    version: Protect only checks it is a string; a real key's value is unknown, so the firmware
    version stands in. received: time.monotonic() when the task arrived (default: now); the
    VLM calls must finish _describe_deadline_s() after it, else it posts failed "out of time"."""
    deadline = (time.monotonic() if received is None else received) + _describe_deadline_s()
    payload = (task_body or {}).get("payload") or {}
    res_url = (task_body or {}).get("resUrl")
    body = {"camera": payload.get("camera"), "event": payload.get("event"),
            "pass": payload.get("pass"), "description": "", "model": DESCRIBE_MODEL}
    if version:
        body["version"] = str(version)
    if not res_url or not STATE_DIR:
        log.warning("describe without resUrl (or state dir): %s", task_body)
        return
    if not vlm_describe.enabled():
        body["failed"] = _describe_failed(payload,
                                          "AI summary is not enabled on this processor")
    else:
        main = _describe_main_object(payload)
        try:
            img, coord = _describe_frame(console_host, mac_nosep, payload, main)
        except Exception as e:  # noqa: BLE001 -- Protect must still get its failure POST
            log.warning("describe %s: no frame: %r", payload.get("event"), e)
            img, coord = None, None
        text, reason = None, "no frame"
        if img is not None:
            left = deadline - time.monotonic()
            if left < DESCRIBE_MIN_CALL_S:
                reason = "out of time"
                log.warning("describe %s: %.1f s left of Protect's limit; not described",
                            payload.get("event"), left)
            else:
                text = vlm_describe.describe(img, timeout=min(vlm_describe.summary_timeout(),
                                                              left))
                reason = "no description"
        if not text:
            body["failed"] = _describe_failed(payload, reason)
        else:
            body["description"] = text
            box = _request_box(coord, img)
            try:
                labels = _merge_describe_labels(
                    _describe_labels(img, main, box),
                    _attribute_labels(_get_tagger(), img, main, box, deadline=deadline), main)
            except Exception as e:  # noqa: BLE001 -- the description still goes out
                log.warning("describe %s: labels failed: %r", payload.get("event"), e)
                labels = None
            if labels:
                body["labels"] = labels
            vec = _desc_embedding(text)
            if vec:
                body["descEmbedding"] = vec
    url = _abs_url(console_host, res_url)
    try:
        resp = requests.post(url, headers=_callback_headers(mac_nosep), json=body,
                             cert=(CERT_PATH, KEY_PATH), verify=False, timeout=15)
        log.info("describe %s pass=%s: POST %s -> %s: %s", _result_ids(res_url, body["event"]),
                 body["pass"], url, resp.status_code, resp.text[:300])
    except requests.RequestException as e:
        log.warning("describe %s: POST %s failed: %r", _result_ids(res_url, body["event"]), url,
                    e)


def _handle_generate_embeddings(console_host, mac_nosep, task_body):
    """RequestAI :7445/generate-embeddings (M/851272:212-225): payload {camera, event,
    images:[{reqUrl, thumbnailId, objectId, ...}]}; reply POSTs {camera, event, embeddings:
    [{objectId, objectType, reidEmbed, model, dim}], failed:[{objectId, reason}]} to resUrl
    (schema M/761379:376-400; saveEmbeddings M/579892:21-70 keeps only vectors for person objects
    of that event and groups them into sessions). This table is vector(512) per protocol.md §6,
    so the model's native vector is sent; ramDetections.reidEmbedding is the 1024-d padded one.
    Without DIYKEY_REID_MODEL, or per crop that cannot be fetched/embedded, objects are
    reported failed so the task completes at once instead of timing out."""
    import cv2
    payload = (task_body or {}).get("payload") or {}
    res_url = (task_body or {}).get("resUrl")
    if not res_url:
        return
    embeddings, failed = [], []
    on = reid_model.enabled() and bool(STATE_DIR)
    hdr, cert = _callback_headers(mac_nosep), (CERT_PATH, KEY_PATH)
    tag = re.sub(r"[^A-Za-z0-9_.-]", "_", str(payload.get("event") or "embed"))
    for i, im in enumerate(payload.get("images") or []):
        oid = im.get("objectId")
        if not on:
            failed.append({"objectId": oid, "reason": "no re-ID model"})
            continue
        vec = None
        req = im.get("reqUrl")
        path = os.path.join(STATE_DIR, "clips", "embed", f"{tag}-{i}.jpg")
        if req and clip_fetch.fetch_image(_abs_url(console_host, req), hdr, cert, path):
            try:
                vec = reid_model.embed_raw(cv2.imread(path))
            except Exception as e:  # noqa: BLE001 -- one bad crop must not sink the task
                log.warning("generateEmbeddings: embed failed for %s: %r", oid, e)
        if vec:
            embeddings.append({"objectId": oid, "objectType": im.get("objectType") or "person",
                               "reidEmbed": vec, "model": reid_model.MODEL_NAME,
                               "dim": len(vec)})
        else:
            failed.append({"objectId": oid, "reason": "no crop" if not req else "embed failed"})
    body = {"camera": payload.get("camera"), "event": payload.get("event"),
            "embeddings": embeddings, "failed": failed}
    url = _abs_url(console_host, res_url)
    try:
        resp = requests.post(url, headers=hdr, json=body, cert=cert, verify=False, timeout=15)
        log.info("generateEmbeddings %s: %d embedded, %d failed: POST %s -> %s",
                 _result_ids(res_url, body["event"]), len(embeddings), len(failed), url,
                 resp.status_code)
    except requests.RequestException as e:
        log.warning("generateEmbeddings %s: POST %s failed: %r",
                    _result_ids(res_url, body["event"]), url, e)


SEGMENT_MIN_CONF = 0.5  # trt_engine.py segment(conf_threshold=0.5)


def _segment_results(tagger, img):
    """fetchSegmentsResponseSchema results (M/370427) for the people in a frame. Coordinates are
    0..1000 and bbox is x1,y1,x2,y2 like the firmware (trt_engine.py postprocess). The firmware
    outlines each person with SmartSegment.engine (NVIDIA-only); here the outline is the
    detector's box, so a tap selects the rectangle rather than the silhouette."""
    h, w = img.shape[:2]
    results = []
    for label, score, (x, y, bw, bh) in tagger.detect(img):
        if label != "person" or score < SEGMENT_MIN_CONF:
            continue
        x0, y0, x1, y1 = (max(0, int(x)), max(0, int(y)), min(w, int(x + bw)), min(h, int(y + bh)))
        vec = reid_model.embed(img[y0:y1, x0:x1])
        if not vec:
            continue
        box = [int(x0 * 1000 / w), int(y0 * 1000 / h), int(x1 * 1000 / w), int(y1 * 1000 / h)]
        contour = [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]]
        results.append({"embedding": vec, "bbox": box, "contour": contour, "contours": [contour],
                        "objectType": "person"})
    return results


def _segment_video(console_host, mac_nosep, task_body):
    """RequestAI :7445/segment-video (M/126498 reidentifyFrame, firmware agent.py /segment-video):
    payload {cameraId, timestamp, videoUrl}; POST {"results": [...]} or {"error": ...} to resUrl.
    Like the firmware, only +-1 s of the +-5 s export is fetched."""
    import shutil

    import cv2
    payload = (task_body or {}).get("payload") or {}
    res_url = (task_body or {}).get("resUrl")
    if not res_url:
        return
    hdr, cert = _callback_headers(mac_nosep), (CERT_PATH, KEY_PATH)
    out, clip = {"error": "Failed to download video"}, None
    try:
        tagger = _get_tagger()
        ts, url = int(payload["timestamp"]), str(payload["videoUrl"])
        if tagger is None or not reid_model.enabled() or not STATE_DIR:
            out = {"error": "no re-ID model"}
        else:
            url = url.replace(f"start={ts - 5000}", f"start={ts - 1000}")
            url = url.replace(f"end={ts + 5000}", f"end={ts + 1000}")
            clip = clip_fetch.fetch_clip(
                clip_fetch.mp4_url(console_host, CONSOLE_INTERNAL_API_PORT, url), hdr, cert,
                os.path.join(STATE_DIR, "clips"), f"segment-{payload.get('cameraId')}-{ts}")
            frames = clip_fetch.extract_frames(clip, ts - 1000, [ts]) if clip else {}
            img = cv2.imread(frames[ts]) if ts in frames else None
            if img is not None:
                out = {"results": _segment_results(tagger, img)}
    except Exception as e:  # noqa: BLE001 -- Protect is waiting on this reply
        log.warning("segment-video failed: %r", e)
        out = {"error": "Internal server error"}
    finally:
        if clip:
            for path in (clip, clip + ".start"):
                try:
                    os.remove(path)
                except OSError:
                    pass
            shutil.rmtree(os.path.splitext(clip)[0], ignore_errors=True)
    url = _abs_url(console_host, res_url)
    try:
        resp = requests.post(url, headers=hdr, json=out, cert=cert, verify=False, timeout=15)
        log.info("segment-video %s: %s: POST %s -> %s", _result_ids(res_url),
                 f"{len(out['results'])} results" if "results" in out else out["error"], url,
                 resp.status_code)
    except requests.RequestException as e:
        log.warning("segment-video %s: POST %s failed: %r", _result_ids(res_url), url, e)


def _segment_image(console_host, mac_nosep, task_body):
    """RequestAI :7445/segment on a still: payload {imageUrl|reqUrl}; POST {"results": [...]}
    or {"error": ...} to resUrl, the same result shape as /segment-video."""
    import cv2

    payload = (task_body or {}).get("payload") or {}
    res_url = (task_body or {}).get("resUrl")
    if not res_url:
        return
    url = payload.get("imageUrl") or payload.get("reqUrl")
    out = {"error": "no image"}
    path = None
    try:
        tagger = _get_tagger()
        if not tagger or not reid_model.enabled() or not STATE_DIR:
            out = {"error": "no re-ID model"}
        elif url:
            path = os.path.join(STATE_DIR, "clips", "segment",
                                f"segment-image-{uuid.uuid4().hex}.jpg")
            if clip_fetch.fetch_image(_abs_url(console_host, url), _callback_headers(mac_nosep),
                                      (CERT_PATH, KEY_PATH), path):
                img = cv2.imread(path)
                if img is not None:
                    out = {"results": _segment_results(tagger, img)}
    except Exception as e:  # noqa: BLE001 -- Protect is waiting on this reply
        log.warning("segment-image failed: %r", e)
        out = {"error": "Internal server error"}
    finally:
        if path:
            try:
                os.remove(path)
            except OSError:
                pass
    url = _abs_url(console_host, res_url)
    try:
        resp = requests.post(url, headers=_callback_headers(mac_nosep), json=out,
                             cert=(CERT_PATH, KEY_PATH), verify=False, timeout=15)
        log.info("segment-image %s: %s: POST %s -> %s", _result_ids(res_url),
                 f"{len(out['results'])} results" if "results" in out else out["error"], url,
                 resp.status_code)
    except requests.RequestException as e:
        log.warning("segment-image %s: POST %s failed: %r", _result_ids(res_url), url, e)


# requestAi's visionToLanguage target (Protect M/490990:11).
VLM_ON_DEMAND_URI = ":7968/on_demand_inference"


def _on_demand_frame_ms(timestamp, start):
    """Clip moment for visionToLanguage's timestamp. Protect builds the export as
    timestamp +/- 5 s (M/309156:22-30), so timestamp is epoch ms; a small value is taken as
    an offset from the export start in case another caller sends one (unverified)."""
    ts = int(float(timestamp))
    return ts if ts >= EPOCH_MS_MIN else int(start) + ts


def _summarize_clip(console_host, mac_nosep, payload):
    """(description, None) or (None, error) for an on-demand summary payload."""
    import cv2
    if not vlm_describe.enabled():
        return None, "AI summary is not enabled on this processor"
    video_url, ts = payload.get("videoUrl"), payload.get("timestamp")
    if not video_url or ts is None or not STATE_DIR:
        return None, "missing videoUrl or timestamp"
    start = dict(parse_qsl(urlsplit(video_url).query)).get("start")
    try:
        start = int(start) if start else int(float(ts)) - 5000
        moment = _on_demand_frame_ms(ts, start)
    except (TypeError, ValueError):
        return None, f"bad timestamp {ts!r}"
    clips_dir = os.path.join(STATE_DIR, "clips")
    clip = clip_fetch.fetch_clip(
        clip_fetch.mp4_url(console_host, CONSOLE_INTERNAL_API_PORT, video_url),
        _callback_headers(mac_nosep), (CERT_PATH, KEY_PATH), clips_dir,
        f"{payload.get('eventId') or 'summary'}-summary")
    if not clip:
        return None, "could not fetch the clip"
    frames = clip_fetch.extract_frames(clip, start, [moment])
    img = cv2.imread(frames[moment]) if moment in frames else None
    clip_fetch.prune(clips_dir)
    if img is None:
        return None, "no frame at the timestamp"
    text = vlm_describe.describe(img)
    return (text, None) if text else (None, "no description")


def _on_demand_summary(console_host, mac_nosep, task_body):
    """RequestAI visionToLanguage: describe the frame at payload.timestamp and POST
    {"description": text} to resUrl. That is Protect's camera-upload callback, which resolves
    the waiting request with the body only when Content-Type is exactly application/json
    (M/854445:82-90) and then parses {description: string} (M/309156:18, 50-52) -- not the
    {model, result} wrapper the :7788 models get. Failures send {"error": ...}, which fails
    that parse, so Protect reports the summary as failed instead of waiting out 15 s."""
    res_url = task_body.get("resUrl")
    payload = task_body.get("payload") or {}
    try:
        text, error = _summarize_clip(console_host, mac_nosep, payload)
    except Exception as e:  # noqa: BLE001 -- Protect is waiting for an answer
        log.warning("on-demand summary failed: %r", e)
        text, error = None, "summary failed"
    reply = {"description": text} if text else {"error": error}
    log.info("on-demand summary camera %s at %s: %s", payload.get("cameraId"),
             payload.get("timestamp"), reply)
    if not res_url:
        log.warning("on-demand summary had no resUrl, nothing to post")
        return
    url = _abs_url(console_host, res_url)
    try:
        resp = requests.post(url, data=json.dumps(reply),
                             headers={**_callback_headers(mac_nosep),
                                      "Content-Type": "application/json"},
                             cert=(CERT_PATH, KEY_PATH), verify=False, timeout=15)
        log.info("on-demand summary %s: POST %s -> %s: %s",
                 _result_ids(res_url, payload.get("eventId")), url, resp.status_code,
                 resp.text[:300])
    except requests.RequestException as e:
        log.warning("on-demand summary %s: POST %s failed: %r",
                    _result_ids(res_url, payload.get("eventId")), url, e)


def _video_objects(body, frames):
    """Tracked objects of a video RAM task, cropped out of the frame at their thumbnail time."""
    import cv2
    objects = []
    for entry in _flatten_meta(body.get("thumbnailMeta")):
        ts = entry.get("ts")
        img = cv2.imread(frames[ts]) if ts in frames else None
        roi = entry["roi"]
        tracker = roi.get("trackerID", roi.get("trackerId"))
        if img is None or tracker is None or not roi.get("coord"):
            continue
        objects.append({"trackerID": tracker, "keyMomentMs": ts,
                        "img": ram_tagger.crop_box(img, roi["coord"]), "hint": roi})
    return objects


def _recognize_images(console_host, mac_nosep, body):
    """RAM result for an image task: ramType "image" (reqUrl + keyMoment) or "multipleImages"
    (images[] with their own reqUrl and timestamps). None when nothing could be tagged."""
    tagger = _get_tagger()
    if not tagger:
        return None
    t0 = time.monotonic()
    event_id = body.get("event") or "event"
    if body.get("ramType") == "image":
        entries = [body]
    else:
        entries = list(body.get("images") or [])
    items = [(e.get("reqUrl"), e.get("keyMoment") or body.get("keyMoment") or body.get("start"),
              e.get("imageId"), e) for e in entries]
    clips_dir = os.path.join(STATE_DIR, "clips")
    frames, hints, objects = {}, {}, []
    for n, (url, ms, image_id, entry) in enumerate(items):
        if not url or ms is None:
            continue
        url = url if url.startswith("http") else \
            f"https://{console_host}:{CONSOLE_INTERNAL_API_PORT}{url}"
        path = os.path.join(clips_dir, f"{event_id}-images", f"{image_id or n}.jpg")
        if clip_fetch.fetch_image(url, _callback_headers(mac_nosep), (CERT_PATH, KEY_PATH), path):
            frames[int(ms)] = path
            if entry.get("objectType") or entry.get("attributes"):
                hints[int(ms)] = entry
            tracker = entry.get("trackerId", entry.get("trackerID"))
            if tracker is not None:
                import cv2
                objects.append({"trackerID": tracker, "keyMomentMs": int(ms),
                                "img": cv2.imread(path), "hint": entry})
    clip_fetch.prune(clips_dir)
    log.info("event %s: %d/%d images (%s)", event_id, len(frames), len(items), body.get("ramType"))
    if not frames:
        return None
    try:
        result = ram_tagger.build_result(tagger, body.get("camera"), body.get("event"), frames,
                                         pre_ms=(time.monotonic() - t0) * 1000, hints=hints,
                                         objects=objects)
    except Exception as e:  # noqa: BLE001
        log.warning("RAM image tagging failed for event %s: %r", event_id, e)
        return None
    log.info("event %s: %s", event_id, result["description"])
    return result


# (connect, read) seconds. Read was 15: live 2026-11-11 two results of ~1,300 timed out while a
# swapping UDM-Pro took longer than that to save them (its own log showed DB pool timeouts).
RESULT_POST_TIMEOUT = (10, 45)
RESULT_POST_RETRY_S = 3


def _post_recognize_result(console_host, mac_nosep, res_url, camera_id, event_id, result=None,
                           parts=None, images=None):
    """POST our recognize-anything result to resUrl.

    CONFIRMED from the real firmware's syswrapper.sh: this is multipart/form-data with the
    JSON under form field ``ram`` (optionally with per-tracker JPEG fields), not a plain JSON
    POST. `result` is a ramInferenceSchema dict from ram_tagger.build_result, or None.
    `parts` adds other JSON parts by field name (e.g. {"face": ..., "lpr": ...}) and
    `images` per-tracker JPEGs ({trackerID: jpeg_bytes}, field str(trackerID)).

    Protect validates each JSON part against its schema and rejects the whole multipart if
    any fails, or if their eventIds differ (Protect M/761379:343-375), so every part gets
    this task's eventId. There is no placeholder ram any more: one without `description`
    failed ramInferenceSchema (M/315148) and took face/lpr down with it. Without a RAM
    result the ram part is left out and Protect keys the save on lpr/face's eventId
    instead (M/618986:51). With no JSON part at all nothing is POSTed: an empty upload has
    no eventId, so Protect's save returns before touching the task (M/618986:46-55) -- the
    POST would change nothing, and the task simply times out on Protect's side as before.

    Returns True when Protect answered 2xx.
    """
    if not res_url:
        log.warning("recognizeKeyFrames task had no resUrl, nothing to post")
        return False
    json_parts = {}
    for name, part in (("ram", result), *((parts or {}).items())):
        if not part:
            continue
        part = dict(part)
        if part.get("eventId") not in (None, event_id):
            log.warning("%s part for event %s carried eventId %r; replacing it",
                        name, event_id, part["eventId"])
        part["eventId"] = event_id
        json_parts[name] = part
    if not json_parts:
        log.info("event %s: no ram/face/lpr result; nothing to POST to %s", event_id, res_url)
        return False
    url = res_url if res_url.startswith("http") else \
        f"https://{console_host}:{CONSOLE_INTERNAL_API_PORT}{res_url}"
    files = {name: (f"{name}.json", json.dumps(part), "application/json")
             for name, part in json_parts.items()}
    for tracker_id, jpeg in (images or {}).items():
        if jpeg:
            files[str(tracker_id)] = (f"{tracker_id}.jpg", jpeg, "image/jpeg")
    ids = _result_ids(res_url, event_id)
    for attempt in (1, 2):
        try:
            resp = requests.post(url, headers=_callback_headers(mac_nosep), files=files,
                                 cert=(CERT_PATH, KEY_PATH), verify=False,
                                 timeout=RESULT_POST_TIMEOUT)
            log.info("recognizeKeyFrames %s: POST %s [%s] -> %s: %s", ids, url,
                     ", ".join(files), resp.status_code, resp.text[:2000])
            return 200 <= resp.status_code < 300
        except requests.ConnectionError as e:  # includes ConnectTimeout, not ReadTimeout
            # Never reached Protect: safe to send again. A ReadTimeout is not retried (it
            # lands in RequestException below): Protect may have saved it, only slowly.
            if attempt == 2:
                log.warning("recognizeKeyFrames %s: POST %s failed: %r", ids, url, e)
                return False
            log.warning("recognizeKeyFrames %s: POST %s failed (%r); retrying once", ids, url, e)
            time.sleep(RESULT_POST_RETRY_S)
        except requests.RequestException as e:
            log.warning("recognizeKeyFrames %s: POST %s failed: %r", ids, url, e)
            return False


def _watch_for_reconnect(ws, this_connection_token, stop_event, poll_interval=2.0):
    """A fresh adopt POST means the console wants a new WSS session carrying the
    new token and will not necessarily close the old one. Any token change --
    including clearing on un-adopt -- makes X-Adopted stale, so tear down."""
    while not stop_event.is_set():
        time.sleep(poll_interval)
        current = config.read_token(STATE_DIR)
        if current != this_connection_token:
            log.info("adopt token changed (%s -> %s) -- closing this connection "
                     "to force a fresh one", this_connection_token, current)
            try:
                ws.close()
            except Exception:
                pass
            return


def run(host: str, port: int, token: str, send_token_header: bool, device_info: dict,
        adopted: bool = True, connected: threading.Event = None):
    device_info = {**device_info, "console_host": host}
    url = f"wss://{host}:{port}/"
    headers = {
        "X-Ident": device_info["mac_nosep"],
        "X-Mode": "0",
        "X-Type": device_info["type"],
        "X-Sysid": device_info["sysid"],
        "X-Adopted": "true" if adopted else "false",
        "X-Ip": device_info["ip"],
        "X-Device-Id": device_info["device_id"],
        "X-Version": _fw_version(device_info),
    }
    # No X-Guid: Protect stores any it gets (verifyUcpClientHttp, Protect 7.3.74); without
    # one it looks up the AI Key's product guid by sysid (updateDeviceFromDiscoveryPacket).
    if send_token_header:
        headers["X-Token"] = token

    log.info("connecting to %s with headers=%s", url, headers)
    ctx = build_ssl_context()

    # Leave from the bound address too, so a second IP on a shared host is the
    # one the console sees (websockets passes this to socket.create_connection).
    extra = {}
    if device_info.get("bind_ip") not in (None, "", "0.0.0.0"):
        extra["source_address"] = (device_info["bind_ip"], 0)

    with connect(url, subprotocols=["ucp4"], additional_headers=headers,
                 ssl=ctx, open_timeout=15, **extra) as ws:
        log.info("WSS CONNECTED (subprotocol=%s)", ws.subprotocol)
        if connected is not None:
            connected.set()  # the console has seen the token (or pinned fingerprint)
        device_info["ws"] = ws  # this connection's copy; updateFirmware closes it to "reboot"

        stop_watch = threading.Event()
        watcher = threading.Thread(target=_watch_for_reconnect, args=(ws, token, stop_watch),
                                   daemon=True)
        watcher.start()

        req_id = str(uuid.uuid4())
        msg = pack_message(
            {"timestamp": int(time.time() * 1000), "type": "request",
             "action": "getConsoleInfo", "id": req_id},
            {},
        )
        ws.send(msg)
        log.info(">>> sent getConsoleInfo request id=%s", req_id)

        try:
            _send_time_sync(ws)
            threading.Thread(target=_time_sync_loop, args=(ws, stop_watch), daemon=True,
                             name="diykey-timesync").start()
            _consume(ws, device_info)
        finally:
            stop_watch.set()


# Firmware ucpv4_time_sync_monitor sends request action "timeSync" body {"t0":<ms>}
# (ui-websocketd format string {"t0":%ld%03ld}); Protect's devices.timeSync handler answers
# the same id with {t0, t1: Protect's receive Date.now(), t2: its send Date.now()}
# (M/322759_timeSync.js, routed from M/188339 devices.websockets:211-219). The poll
# interval is not in the binary's strings; DIYKEY_TIMESYNC_S (default 60) stands in.
_time_sync_pending = {}  # request id -> t0 ms; drained by _on_time_sync_response
_time_sync_lock = threading.Lock()


def _send_time_sync(ws):
    req_id = str(uuid.uuid4())
    t0 = int(time.time() * 1000)
    with _time_sync_lock:
        _time_sync_pending[req_id] = t0
        if len(_time_sync_pending) > 8:  # unanswered ones must not pile up
            _time_sync_pending.pop(next(iter(_time_sync_pending)))
    ws.send(pack_message({"timestamp": t0, "type": "request", "action": "timeSync",
                          "id": req_id}, {"t0": t0}))


def _on_time_sync_response(head, body):
    """True when `head` answers one of our timeSync requests (then logs the NTP-style offset:
    positive = Protect's clock ahead of ours); other responses (getConsoleInfo) fall through."""
    with _time_sync_lock:
        t0 = _time_sync_pending.pop(head.get("id"), None)
    if t0 is None:
        return False
    t3 = int(time.time() * 1000)
    try:
        t1, t2 = float(body["t1"]), float(body["t2"])
    except (KeyError, TypeError, ValueError):
        log.debug("timeSync response without t1/t2: %s", body)
        return True
    offset = ((t1 - t0) + (t2 - t3)) / 2
    delay = (t3 - t0) - (t2 - t1)
    log.debug("timeSync: offset %+.0f ms, round trip %.0f ms", offset, delay)
    global _time_sync_warned
    if abs(offset) > 2000 and not _time_sync_warned:
        _time_sync_warned = True
        log.info("timeSync: clock differs from the console by %+.1f s", offset / 1000)
    return True


_time_sync_warned = False


def _time_sync_loop(ws, stop_event):
    interval = max(1.0, _env_number("DIYKEY_TIMESYNC_S", 60, float))
    while not stop_event.wait(interval):
        try:
            _send_time_sync(ws)
        except Exception:  # noqa: BLE001 -- the connection is closing
            return


def _consume(ws, device_info):
    for raw in ws:
        if isinstance(raw, str):
            log.warning("unexpected TEXT frame (protocol says binary-only): %r", raw[:200])
            continue
        records = unpack_all_records(raw)
        if len(records) < 2:
            log.warning("frame with <2 records: %s", records)
            continue
        head = records[0][2]
        body = records[1][2]

        if head.get("type") == "response":
            if _on_time_sync_response(head, body):
                continue
            log.info("<<< response to our request id=%s errorCode=%s body=%s",
                     head.get("id"), head.get("errorCode"), body)
            continue

        error = None
        try:
            reply_body = handle_action(head, body, device_info)
        except ActionError as e:
            reply_body, error = {}, e
        if head.get("id"):
            reply_head = {"timestamp": int(time.time() * 1000), "type": "response",
                          "action": head.get("action"), "id": head["id"], "errorCode": 0}
            if error:
                reply_head.update(errorCode=error.code, error=error.message)
            reply = pack_message(reply_head, reply_body)
            ws.send(reply)
            log.info(">>> replied to action=%s id=%s errorCode=%s body=%s",
                     head.get("action"), head["id"], reply_head["errorCode"],
                     f"<{len(reply_body)} bytes>" if isinstance(reply_body, (bytes, bytearray))
                     else reply_body)
        if _reset_pending.is_set():
            _reset_pending.clear()
            log.info("closing ucp4 connection after %s", head.get("action"))
            try:
                ws.close()
            except Exception:  # noqa: BLE001
                pass
            return


def _split_host_port(host_port, default_port=7442):
    if ":" in str(host_port):
        host, port_s = str(host_port).rsplit(":", 1)
        return host, int(port_s)
    return str(host_port), default_port


def advanced_alarm_gaps(env=None):
    """What AI Key Advanced alarms (Alarm Manager natural-language rules) lack, by env name.
    Protect parses each rule sentence once over nl-search into txtEmbed + ramTagIds
    (M/253677_aiprocessors.js:17-45), then on every RAM save matches only objects that carry
    an embedding (M/12387_aiprocessors.js:213-231) and share a tag id with the rule
    (M/718745_aiprocessors.js:23,33). So it needs: CLIP (imgEmbed and txtEmbed), the RAM
    detector (thumbnailTags at all), Protect's tag list (query tags it won't drop; the
    built-in list is a safe subset) and the nl-search socket (NL_PARSE)."""
    env = os.environ if env is None else env
    missing = []
    if not clip_embed.enabled(env):
        missing.append("DIYKEY_CLIP=1")
    if not (env.get("DIYKEY_RAM_MODEL") or "").strip():
        missing.append("DIYKEY_RAM_MODEL")
    if not (env.get("DIYKEY_RAM_TAGS") or "").strip():
        missing.append("DIYKEY_RAM_TAGS")
    if (env.get("DIYKEY_NL_SEARCH") or "1") == "0":
        missing.append("DIYKEY_NL_SEARCH (set to 0)")
    return missing


def main():
    cfg = config.load_config_and_logging(sys.argv[1:])
    ap = argparse.ArgumentParser(description=__doc__)
    config.add_common_flags(ap)
    ap.add_argument("--iface", default=None,
                    help="interface to derive identity from (never bound); defaults to "
                         "cfg [network] iface, else the default-route interface")
    ap.add_argument("--bind-ip", default="0.0.0.0",
                    help="local IP to report as our own (X-Ip etc); outbound client, "
                         "so no socket is bound to it")
    ap.add_argument("--mac", default=None)
    ap.add_argument("--type", default=cfg["platform"],
                    help="catalog model string (ucp4 X-Type)")
    ap.add_argument("--version", default=cfg["fw_version"])
    ap.add_argument("--device-id", default=cfg["device_id"])
    ap.add_argument("--guid", help=argparse.SUPPRESS)  # accepted from older units, unused
    ap.add_argument("--fallback-host-port", default=None,
                    help="host:port to reconnect to (tokenless) if no fresh adopt POST "
                         "shows up within --fallback-after seconds")
    ap.add_argument("--fallback-after", type=float, default=10.0)
    ap.add_argument("--state-dir", default=None,
                    help="where adopt_state.json/server.crt/server.key live -- defaults "
                         "to stage1_http/; set this to isolate another instance")
    args = ap.parse_args()
    args.iface = config.resolve_iface(args.iface, cfg)

    global STATE_DIR, ADOPT_STATE_FILE, CERT_PATH, KEY_PATH
    global _runtime_connected, _runtime_console_host
    STATE_DIR = config.resolve_state_dir(args.state_dir)
    paths = config.state_paths(STATE_DIR)
    ADOPT_STATE_FILE, CERT_PATH, KEY_PATH = (
        paths["adopt_state"], paths["cert"], paths["key"])
    clip_embed.CACHE_DIR = os.path.join(STATE_DIR, "openvino-cache")
    package_detect.set_state_dir(STATE_DIR)

    device_info = {
        "mac_nosep": config.resolve_mac(args.iface, args.mac, cfg).lower(),
        "type": args.type,
        "version": args.version,
        "device_id": args.device_id,
        "ip": config.advertised_ip(config.resolve_ip(args.iface, cfg, args.bind_ip)),
        "bind_ip": args.bind_ip,
        "sysid": f"0x{config.sysid_int(cfg):04x}",
    }

    missing = advanced_alarm_gaps()
    if missing:
        log.warning("AI Key Advanced alarms (natural-language Alarm Manager rules) won't fire "
                    "reliably -- missing: %s", ", ".join(missing))
    e5_embed.warn_legacy_switch()
    vlm_describe.warn_attributes_unavailable()
    threading.Thread(target=_warm_models, daemon=True, name="diykey-warm").start()
    # Protect's rerank() calls 127.0.0.1:8123 from the PostgreSQL server (rerank_server.py).
    rerank_server.start()
    idle_unload.start([("VLM", vlm_describe.unload_if_idle),
                       ("face enhance", face_enhance.unload_if_idle)], footprint=_footprint_mb)
    # Keep the 1 s samples running from process start so Protect's 5-minute poll always
    # gets a block average instead of a value sampled inside the RPC.
    start_system_metrics_sampler()
    start_psql_usage_sampler()
    threading.Thread(target=_runtime_snapshot_loop, args=(STATE_DIR,), daemon=True,
                     name="diykey-runtime").start()
    if os.environ.get("DIYKEY_NL_SEARCH", "1") != "0":
        threading.Thread(target=_nl_search_loop, args=(args.fallback_host_port, device_info),
                         daemon=True).start()

    used_tokens = _used_tokens
    backoff = 2

    while True:
        state = wait_for_adopt_state(args.fallback_host_port, fallback_after=args.fallback_after)
        hosts = state.get("hosts") or []
        token = state.get("token")
        # Canonical adopted predicate (token or hosts), matching getInfo,
        # /api/info and discovery.
        adopted = config.is_adopted(STATE_DIR)
        if not hosts:
            log.warning("adopt state had no hosts, retrying in 5s")
            time.sleep(5)
            continue
        try:
            host, port = _split_host_port(hosts[0])
        except (TypeError, ValueError):
            log.warning("malformed adopt state host %r; retrying in 5s", hosts[0])
            time.sleep(5)
            continue

        send_token = token is not None and token not in used_tokens
        if token is not None and not send_token:
            log.info("token already used on a prior connection -- reconnecting tokenless "
                     "(fingerprint should already be pinned)")
        # Protect opens our PostgreSQL right after the socket is up: admit this console first
        # (a moved or re-adopting console is otherwise refused) and check the setup.
        pg_access.ensure_console(host, bind_ip=device_info["ip"])
        _reset_pending.clear()
        connected = threading.Event()
        _runtime_console_host = host
        _runtime_connected = connected
        try:
            run(host, port, token, send_token, device_info, adopted=adopted,
                connected=connected)
            if not config.is_adopted(STATE_DIR):
                log.info("ucp4 connection closed after factory reset; waiting for a fresh adopt POST")
                continue
            log.warning("ucp4 connection closed cleanly by peer; reconnecting in 3s")
            backoff = 2
            time.sleep(3)
        except Exception as e:
            if not config.is_adopted(STATE_DIR):
                log.info("ucp4 connection ended after un-adopt (%r); waiting for a fresh adopt POST", e)
                continue
            log.warning("connection ended: %r -- reconnecting in %ds", e, backoff)
            time.sleep(backoff)
            backoff = min(backoff * 2, 30)
        finally:
            _runtime_connected = None
            # Burn the token only after the console accepted the connection; a failed
            # first connect must retry with the same token (protocol.md §3).
            if token is not None and connected.is_set():
                used_tokens.add(token)


if __name__ == "__main__":
    main()
