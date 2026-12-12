# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ucp4 client's process state: where its state lives, the identity files, whether the console
is connected, and how the process asks run_all for a restart."""
import json
import logging
import os
import ssl
import threading
import time
from diykey.core import config


log = logging.getLogger("diykey.ucp4")


CONSOLE_INTERNAL_API_PORT = 7444


# --state-dir (or None for the standalone folder, core/state.py). Resolved in
# main(); kept as plain paths here so importing this module has no side effects.
STATE_DIR = None


PROCESS_START = time.time()  # getInfo "uptime" counts from here


# Read by the runtime snapshot thread; assigned around the connection loop.
_runtime_connected = None


_runtime_console_host = ""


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


ADOPT_STATE_FILE = os.path.join(config.LEGACY_STATE_DIR, "adopt_state.json")


CERT_PATH = os.path.join(config.LEGACY_STATE_DIR, "server.crt")


KEY_PATH = os.path.join(config.LEGACY_STATE_DIR, "server.key")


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


def wait_for_adopt_state(fallback_host_port, poll_interval=1.0, fallback_after=10.0):
    """Wait for adopt_http to write adopt_state.json from a fresh adopt POST.

    If the device is already adopted server-side (restart with no fresh POST),
    the controller may never re-POST; after the grace period fall back to a
    tokenless reconnect to the configured console host (the controller's
    record has our pinned fingerprint and accepts that).
    """
    log.info("waiting for %s to appear (written by adopt_http on a successful adopt POST)...",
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


def _split_host_port(host_port, default_port=7442):
    if ":" in str(host_port):
        host, port_s = str(host_port).rsplit(":", 1)
        return host, int(port_s)
    return str(host_port), default_port
