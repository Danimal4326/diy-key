# SPDX-License-Identifier: AGPL-3.0-or-later
"""Protect's ucp4 actions (RPCs): which ones the key answers and how, and where each AI task goes."""
import base64
import io
import json
import logging
import subprocess
import sys
import tarfile
import threading
import time
from diykey.core import config
from diykey.host.system_stats import collect_system_metrics
from diykey.ai import vlm_describe
from diykey.host import pg_access

from diykey.ai.handlers import describe
from diykey.ai.handlers import enhance
from diykey.protocol.ucp4 import flags as feature_flags
from diykey.protocol.ucp4 import firmware_update
from diykey.protocol.ucp4.errors import ActionError, INVALID_ARGUMENT_CODE, IO_ERROR_CODE, UNKNOWN_ACTION_CODE
from diykey.protocol.ucp4 import nl_search_socket
from diykey.host import pg_usage
from diykey.ai.handlers import recognize
from diykey.ai.handlers import segment
from diykey.ai.handlers import speech
from diykey.protocol.ucp4 import state as ucp4_state
from diykey.ai.handlers import summary
from diykey.protocol.ucp4 import tasks as task_queue

log = logging.getLogger("diykey.ucp4")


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


# Admin actions the firmware routes (ui-websocketd + syswrapper) that DIY-Key has nothing to do
# for; Protect expects them to succeed. locate stays an ack although supportLocate is false.
ACK_ONLY_ACTIONS = frozenset({
    "setInfo", "updateTimezone", "sshService", "locate",
    "updateLcmSettings", "setConsoleInfo", "RequestTts"})


# Actions handled by the if/elif chains in handle_action (the ones above are acks too).
HANDLED_ACTIONS = frozenset({
    "getInfo", "firmwareState", "updateFirmware", "networkStatus", "changeUserPassword",
    "changeAiInferAgentSettings", "diskInfo", "systemMetrics", "getTaskQueueInfo",
    "recognizeKeyFrames", "enhanceImage", "enhanceImageGroup",
    "RequestAI", "factoryReset", "restoreDefault", "reboot", "changeDescribePrompts",
    "getSupportInfo", "speechToText"})


_ack_only_logged = set()


# Tokens are single-use: send X-Token only the first time a value is seen. Module-level so a
# factory reset can forget them (a re-adopt may legitimately reuse nothing, but stale entries
# would also suppress a repeated token).
_used_tokens = set()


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
    config.clear_adopt_state(ucp4_state.STATE_DIR)
    _used_tokens.clear()
    describe._clear_describe_prompts()  # a new console must send its own (its hash would otherwise match)
    _reset_pending.set()
    ws = nl_search_socket._nl_ws
    if ws is not None:
        try:
            ws.close()
        except Exception:  # noqa: BLE001
            pass


DESCRIBE_PROMPTS_MAX_BYTES = 64000  # Protect's own limit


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
        config.write_describe_prompts(ucp4_state.STATE_DIR, {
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
        "version": firmware_update._fw_version(device_info),
        "uptime": int(time.time() - ucp4_state.PROCESS_START),
        "adopted": config.is_adopted(ucp4_state.STATE_DIR),
        "featureFlags": feature_flags._feature_flags(),
        "aiMode": feature_flags._ai_mode,
        "taskQueue": task_queue.task_queue_stats(),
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
    action = head.get("action")
    log.info("<<< controller action=%r head=%s body=%s", action, head, body)

    if action == "getInfo":
        return {
            "mac": device_info["mac_nosep"],
            "type": device_info["type"],
            # Firmware getInfo format (ui-websocketd strings): {"type":"%s","sysid":"%s",
            # "version":"%s","mac":"%W","uptime":%u,"poeType":"%s","storageSize":%u,
            # "featureFlags":%s}: sysid is the same "0xa5f0" string as x-sysid, uptime whole
            # seconds, storageSize a NUMBER here (diskInfo's is the string "%d").
            "sysid": device_info.get("sysid") or "0xa5f0",
            "uptime": int(time.time() - ucp4_state.PROCESS_START),
            "storageSize": 256,
            "version": firmware_update._fw_version(device_info),
            # Read live so ResetToDefaults/readopt can't leave this stale.
            "adopted": config.is_adopted(ucp4_state.STATE_DIR),
            "deviceId": device_info["device_id"],
            "anonymousDeviceId": device_info["device_id"],
            # The console's host, not ours (used to build upload URLs).
            "connectionHost": device_info.get("console_host") or device_info["ip"],
            "poeType": "802.3bt",  # Protect sets requiredPoeType 802.3bt for an AI Key
            "featureFlags": feature_flags._getinfo_feature_flags(),
        }
    if action == "getSupportInfo":
        return _support_file(device_info)
    if action == "firmwareState":
        firmware_update._latest_fw = (body or {}).get("latestFirmwareVersion") or firmware_update._latest_fw
        return {}
    if action == "updateFirmware":
        target = firmware_update._version_from_update_uri((body or {}).get("uri")) or firmware_update._latest_fw
        if not target:
            log.warning("updateFirmware without a target version (uri=%r); ignoring",
                        (body or {}).get("uri"))
            return {}
        if device_info.get("ws") is not None:
            threading.Thread(target=firmware_update._simulate_update,
                             args=(device_info["ws"], target, body, device_info["mac_nosep"]),
                             daemon=True).start()
        else:
            config.pin_fw_version(ucp4_state.STATE_DIR, target)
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
            feature_flags._ai_mode = body["modelMode"]
            log.info("AI mode set to %s", feature_flags._ai_mode)
        settings = {k: v for k, v in body.items() if k != "modelMode"}
        if settings:
            feature_flags._ai_settings.update(settings)
            log.info("AI settings now %s", feature_flags._ai_settings)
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
        psql = pg_usage._psql_usage()
        if psql is not None:
            metrics.append({"name": "PsqlUsage", "value": psql})
        log.info("systemMetrics -> %s", metrics)
        reply = {"systemMetrics": metrics}
        ai_metrics = feature_flags._ai_feature_metrics()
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
        stats = task_queue.task_queue_stats()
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
            "UI_TASK_FAST_LANE": task_queue._fast_lane_count(),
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
        wanted = recognize._wanted_metas(body or {})
        extra = tuple(g for g in ("face", "lpr") if g in wanted)
        fetch = recognize._Prefetch()
        if task_queue._submit_task("recognizeKeyFrames", recognize._handle_recognize,
                        (device_info["console_host"], device_info["mac_nosep"], body, fetch),
                        ram=True, **({"extra_groups": extra} if extra else {})):
            # Only download once the queue has accepted the task; a full queue or a
            # later stale drop must not spend a fetch on work that will be discarded.
            fetch.start(recognize._start_prefetch(device_info["console_host"],
                                        device_info["mac_nosep"], body))
    elif action == "enhanceImage":
        # Faces page "Enhance" (Protect M/851272:188-206): ack now, fetch/enhance/upload the
        # face JPEG from the queue; Protect learns the outcome from the resUrl upload.
        task_queue._submit_task("enhanceImage", enhance._handle_enhance_image,
                     (device_info["console_host"], device_info["mac_nosep"], body),
                     group="enhance")
    elif action == "enhanceImageGroup":
        # Faces page group portrait (firmware download_image_to_enhance_group_from_json,
        # SW:1672-1704): same queue and UI_MANUAL_FACE_ENHANCE share as enhanceImage.
        task_queue._submit_task("enhanceImageGroup", enhance._handle_enhance_image_group,
                     (device_info["console_host"], device_info["mac_nosep"], body),
                     group="enhance")
    elif action == "RequestAI" and str((body or {}).get("targetUri") or "").endswith(
            describe.DESCRIBE_URI):
        # Deep-mode describe (Protect 7.3.74): runs on the shared worker
        # pool; in deep mode RAM is off (M/851272:119) so that queue holds only these.
        task_queue._submit_task("describe", describe._handle_describe,
                     (device_info["console_host"], device_info["mac_nosep"], body,
                      firmware_update._fw_version(device_info), time.monotonic()))
    elif action == "RequestAI" and str((body or {}).get("targetUri") or "").endswith(
            describe.EMBED_URI):
        task_queue._submit_task("generateEmbeddings", describe._handle_generate_embeddings,
                     (device_info["console_host"], device_info["mac_nosep"], body))
    elif action == "RequestAI" and str((body or {}).get("targetUri") or "").endswith(
            summary.VLM_ON_DEMAND_URI):
        # On-demand AI Summary (visionToLanguage, Protect M/309156:20-47). requestAi gives up
        # after 15 s (M/490990:11-24), so it gets its own thread: queued behind a burst of
        # recognizeKeyFrames clips on the default single worker it would always time out.
        threading.Thread(target=task_queue._fast_lane_run,
                         args=(summary._on_demand_summary, device_info["console_host"],
                               device_info["mac_nosep"], body),
                         daemon=True, name="diykey-vlm-on-demand").start()
    elif action == "RequestAI" and str((body or {}).get("targetUri") or "").endswith(
            describe.SEGMENT_URI):
        # Tap-to-find (fetchSegments, M/370427). Same 15 s requestAi limit as the summary.
        threading.Thread(target=task_queue._fast_lane_run,
                         args=(segment._segment_video, device_info["console_host"],
                               device_info["mac_nosep"], body),
                         daemon=True, name="diykey-segment-video").start()
    elif action == "RequestAI" and str((body or {}).get("targetUri") or "").endswith(
            describe.SEGMENT_IMAGE_URI):
        threading.Thread(target=task_queue._fast_lane_run,
                         args=(segment._segment_image, device_info["console_host"],
                               device_info["mac_nosep"], body),
                         daemon=True, name="diykey-segment-image").start()
    elif action == "RequestAI":
        # A model this key doesn't run, e.g. Protect 7.3's second_verifier_mlabel. Protect 7.4
        # sends none; acking keeps the socket going and the log shows what was asked.
        log.info("RequestAI for a model this key doesn't run: %s",
                 str((body or {}).get("targetUri") or "")[:120])
    elif action == "reboot":
        # Leave the socket open: Protect waits for this reply, and the delayed exit closes it.
        ucp4_state._request_restart("reboot RPC")
        return {}
    elif action == "speechToText":
        speech._accept_speech_to_text(device_info, body or {})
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
