# SPDX-License-Identifier: AGPL-3.0-or-later
"""updateFirmware: the version the key reports and the simulated update Protect waits for."""
import logging
import os
import time
from urllib.parse import parse_qsl, urlsplit
from diykey.core import config
from diykey.protocol.ucp4 import firmware

from diykey.ai.handlers import common as handler_common
from diykey.protocol.ucp4 import state as ucp4_state

log = logging.getLogger("diykey.ucp4")


# latestFirmwareVersion from the console's last firmwareState: the update target when the
# updateFirmware uri doesn't name one.
_latest_fw = None


# How long a simulated firmware update "installs" before the fake reboot.
FAKE_UPDATE_S = float(os.environ.get("DIYKEY_FAKE_UPDATE_S") or 15)


def _fw_version(device_info):
    """Reported firmware: the version a simulated update pinned, else the configured one."""
    return config.pinned_fw_version(ucp4_state.STATE_DIR) or device_info["version"]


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


def _simulate_update(ws, target, body, mac_nosep):
    """Keep a copy of the firmware (unless DIYKEY_FW_DOWNLOAD=0), pretend to flash, pin the
    new version, then restart the service as the reboot. The reconnect reports the pinned
    version with a fresh uptime, which ends Protect's update. Nothing is ever installed."""
    t0 = time.monotonic()
    if os.environ.get("DIYKEY_FW_DOWNLOAD", "1") != "0" and body.get("uri"):
        log.info("updateFirmware: downloading %s to %s", target, firmware.firmware_dir())
        firmware.download(body["uri"], target, body.get("md5"), handler_common._callback_headers(mac_nosep),
                          (ucp4_state.CERT_PATH, ucp4_state.KEY_PATH))
    wait = max(0.0, FAKE_UPDATE_S - (time.monotonic() - t0))
    log.info("updateFirmware: simulating install of %s for %.0fs", target, wait)
    time.sleep(wait)
    config.pin_fw_version(ucp4_state.STATE_DIR, target)
    log.info("updateFirmware: now on %s; restarting the service", target)
    ucp4_state._request_restart(f"firmware update to {target}", ws)
