#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Outbound mTLS WebSocket ("ucp4") client: the connection a real AI Key opens to the console
after ``POST /api/adopt`` (protocol/adopt_http.py writes ``adopt_state.json`` for it to pick up).

This module connects, reconnects and reads frames. The envelope format is in wire.py, the
actions Protect sends in actions.py, and the AI work they start in diykey/ai/handlers/.
An unknown action gets error -95 (actions.UNKNOWN_ACTION_CODE) and a log line, so the console's
own ``errors.log`` can teach us new shapes.
"""
import argparse
import logging
import os
import sys
import threading
import time
import uuid

import urllib3
from websockets.sync.client import connect

from diykey.core import config
from diykey.host.system_stats import start_system_metrics_sampler
from diykey.ai import clip_embed
from diykey.ai.cloud import vision
from diykey.ai import e5_embed
from diykey.ai import rerank_server
from diykey.ai import idle_unload
from diykey.ai import face_enhance
from diykey.ai import speech_to_text
from diykey.ai import vlm_describe
from diykey.ai import ov_session
from diykey.ai import package_detect
from diykey.host import pg_access
from diykey.protocol.ucp4.wire import pack_message, unpack_all_records
from diykey.protocol.ucp4 import actions
from diykey.protocol.ucp4 import firmware_update
from diykey.protocol.ucp4 import nl_search_socket
from diykey.host import pg_usage
from diykey.protocol.ucp4 import snapshot as runtime_status
from diykey.protocol.ucp4 import state as ucp4_state
from diykey.protocol.ucp4 import tasks as task_queue
from diykey.ai.handlers import warmup

log = logging.getLogger("diykey.ucp4")


urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def _watch_for_reconnect(ws, this_connection_token, stop_event, poll_interval=2.0):
    """A fresh adopt POST means the console wants a new WSS session carrying the
    new token and will not necessarily close the old one. Any token change --
    including clearing on un-adopt -- makes X-Adopted stale, so tear down."""
    while not stop_event.is_set():
        time.sleep(poll_interval)
        current = config.read_token(ucp4_state.STATE_DIR)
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
        "X-Version": firmware_update._fw_version(device_info),
    }
    # No X-Guid: Protect stores any it gets (verifyUcpClientHttp, Protect 7.3.74); without
    # one it looks up the AI Key's product guid by sysid (updateDeviceFromDiscoveryPacket).
    if send_token_header:
        headers["X-Token"] = token

    log.info("connecting to %s with headers=%s", url, headers)
    ctx = ucp4_state.build_ssl_context()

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
    interval = max(1.0, task_queue._env_number("DIYKEY_TIMESYNC_S", 60, float))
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
            reply_body = actions.handle_action(head, body, device_info)
        except actions.ActionError as e:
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
        if actions._reset_pending.is_set():
            actions._reset_pending.clear()
            log.info("closing ucp4 connection after %s", head.get("action"))
            try:
                ws.close()
            except Exception:  # noqa: BLE001
                pass
            return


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
    if not config.model_path("DIYKEY_RAM_MODEL", env, what="RAM tagging"):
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
                         "to the standalone folder (core/state.py); set this to isolate another instance")
    args = ap.parse_args()
    args.iface = config.resolve_iface(args.iface, cfg)

    ucp4_state.STATE_DIR = config.resolve_state_dir(args.state_dir)
    paths = config.state_paths(ucp4_state.STATE_DIR)
    ucp4_state.ADOPT_STATE_FILE, ucp4_state.CERT_PATH, ucp4_state.KEY_PATH = (
        paths["adopt_state"], paths["cert"], paths["key"])
    clip_embed.CACHE_DIR = os.path.join(ucp4_state.STATE_DIR, "openvino-cache")
    ov_session.CACHE_DIR = clip_embed.CACHE_DIR
    vision.STATE_DIR = ucp4_state.STATE_DIR
    package_detect.set_state_dir(ucp4_state.STATE_DIR)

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
    threading.Thread(target=warmup._warm_models, daemon=True, name="diykey-warm").start()
    # Protect's rerank() calls 127.0.0.1:8123 from the PostgreSQL server (rerank_server.py).
    rerank_server.start()
    idle_unload.start([("VLM", vlm_describe.unload_if_idle),
                       ("STT", speech_to_text.unload_if_idle),
                       ("face enhance", face_enhance.unload_if_idle)], footprint=warmup._footprint_mb)
    # Keep the 1 s samples running from process start so Protect's 5-minute poll always
    # gets a block average instead of a value sampled inside the RPC.
    start_system_metrics_sampler()
    pg_usage.start_psql_usage_sampler(state_dir=ucp4_state.STATE_DIR)
    threading.Thread(target=runtime_status._runtime_snapshot_loop, args=(ucp4_state.STATE_DIR,), daemon=True,
                     name="diykey-runtime").start()
    if os.environ.get("DIYKEY_NL_SEARCH", "1") != "0":
        threading.Thread(target=nl_search_socket._nl_search_loop, args=(args.fallback_host_port, device_info),
                         daemon=True).start()

    used_tokens = actions._used_tokens
    backoff = 2

    while True:
        state = ucp4_state.wait_for_adopt_state(args.fallback_host_port, fallback_after=args.fallback_after)
        hosts = state.get("hosts") or []
        token = state.get("token")
        # Canonical adopted predicate (token or hosts), matching getInfo,
        # /api/info and discovery.
        adopted = config.is_adopted(ucp4_state.STATE_DIR)
        if not hosts:
            log.warning("adopt state had no hosts, retrying in 5s")
            time.sleep(5)
            continue
        try:
            host, port = ucp4_state._split_host_port(hosts[0])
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
        actions._reset_pending.clear()
        connected = threading.Event()
        ucp4_state._runtime_console_host = host
        ucp4_state._runtime_connected = connected
        try:
            run(host, port, token, send_token, device_info, adopted=adopted,
                connected=connected)
            if not config.is_adopted(ucp4_state.STATE_DIR):
                log.info("ucp4 connection closed after factory reset; waiting for a fresh adopt POST")
                continue
            log.warning("ucp4 connection closed cleanly by peer; reconnecting in 3s")
            backoff = 2
            time.sleep(3)
        except Exception as e:
            if not config.is_adopted(ucp4_state.STATE_DIR):
                log.info("ucp4 connection ended after un-adopt (%r); waiting for a fresh adopt POST", e)
                continue
            log.warning("connection ended: %r -- reconnecting in %ds", e, backoff)
            time.sleep(backoff)
            backoff = min(backoff * 2, 30)
        finally:
            ucp4_state._runtime_connected = None
            # Burn the token only after the console accepted the connection; a failed
            # first connect must retry with the same token (protocol.md §3).
            if token is not None and connected.is_set():
                used_tokens.add(token)


if __name__ == "__main__":
    main()
