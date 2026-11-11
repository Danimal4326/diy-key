# SPDX-License-Identifier: AGPL-3.0-or-later
"""The nl-search WebSocket a real AI Key keeps open to the console (:7443). While it is open, Find
Anything sends NL_PARSE and IMAGE_SEARCH here instead of to a console-local AI controller."""
import logging
import time
import requests
from websockets.sync.client import connect
from diykey.core import config
from diykey.host import activity
from diykey.ai import nl_search
from diykey.ai import e5_embed
from diykey.protocol.ucp4.wire import pack_message, unpack_all_records

from diykey.ai.handlers import common as handler_common
from diykey.protocol.ucp4 import state as ucp4_state

log = logging.getLogger("diykey.ucp4")

# websockets' default 20 s ping timeout closed this socket twice in 4 minutes (live 2026-11-11,
# 03:06/03:10) while the console (a swapping UDM-Pro under retroactive processing) was slow to
# answer; each drop cost 6-16 s of Find Anything. 60 s rides those stalls out.
NL_PING_TIMEOUT_S = 60


def _record_search(action, query, ok, detail=""):
    if ucp4_state.STATE_DIR:
        activity.record(ucp4_state.STATE_DIR, action or "NL_PARSE", capability_name="search", ok=ok,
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
            url = handler_common._abs_url(device_info["console_host"], body.get("imgUri") or "")
            resp = requests.get(url, headers=handler_common._callback_headers(
                device_info["mac_nosep"]), cert=(ucp4_state.CERT_PATH, ucp4_state.KEY_PATH), verify=False, timeout=30)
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


def _nl_search_loop(fallback_host_port, device_info):
    """Hold the AI Key's second WebSocket (wss://<console>:7443/wss/nl-search/v1) open while
    adopted, so Protect routes Find Anything here (see nl_search.py)."""
    backoff = 5
    while True:
        host = ucp4_state._console_host(fallback_host_port) if config.is_adopted(ucp4_state.STATE_DIR) else None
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
                         ssl=ucp4_state.build_ssl_context(), open_timeout=15,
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


# The live nl-search socket, so a factory reset can drop it (the loop only re-checks adoption
# between connections).
_nl_ws = None
