# SPDX-License-Identifier: AGPL-3.0-or-later
"""Firmware version a new instance starts on: the latest public AI Key release.

A real AI Key reports a recent release and Protect only offers updates from there, so a new
instance pins the newest release once, like an installed update.
"""
import configparser
import logging
import os
import re
import threading

from diykey.core import config

log = logging.getLogger("diykey.fw_release")

FIRMWARE_FEED = ("https://fw-update.ui.com/api/firmware"
                 "?filter=eq~~product~~AI-Key&filter=eq~~platform~~OrinNX256")
LOOKUP_TIMEOUT_S = 5.0
# An adopted instance without a pin has been reporting this; Protect already knows it.
PREVIOUS_DEFAULT = "2.2.6"


def parse_version(text):
    """(2, 2, 8) for "v2.2.8" or "2.2.8", so versions order numerically; None otherwise."""
    match = re.fullmatch(r"v?(\d+(?:\.\d+)*)", str(text or "").strip())
    return tuple(int(part) for part in match.group(1).split(".")) if match else None


def latest_release(feed):
    """Highest version on the feed's release channel as "X.Y.Z", or None."""
    embedded = feed.get("_embedded") if isinstance(feed, dict) else None
    entries = embedded.get("firmware") if isinstance(embedded, dict) else None
    best = None
    for entry in entries or []:
        if not isinstance(entry, dict) or entry.get("channel") != "release":
            continue
        version = parse_version(entry.get("version"))
        if version and (best is None or version > best):
            best = version
    return ".".join(str(part) for part in best) if best else None


def fetch_feed(timeout=LOOKUP_TIMEOUT_S):
    import requests

    resp = requests.get(FIRMWARE_FEED, timeout=timeout,
                        headers={"User-Agent": "diy-key", "Accept": "application/json"})
    resp.raise_for_status()
    return resp.json()


def _lookup(fetch, timeout):
    """latest_release() of fetch(), within timeout seconds overall; raises on failure."""
    result = {}

    def run():
        try:
            result["version"] = latest_release(fetch(timeout))
        except Exception as exc:  # noqa: BLE001 -- any failure means: use the default
            result["error"] = exc

    # requests' timeout does not cover DNS resolution; a hung resolver must not hold up startup.
    worker = threading.Thread(target=run, daemon=True, name="diykey-fw-lookup")
    worker.start()
    worker.join(timeout + 1)
    if worker.is_alive():
        raise TimeoutError(f"no answer within {timeout:.0f}s")
    if "error" in result:
        raise result["error"]
    if not result.get("version"):
        raise ValueError("no release in the feed")
    return result["version"]


def _explicit_source(config_path, env):
    """Where an explicitly set fw_version comes from, or None."""
    if (env.get("DIYKEY_FW_VERSION") or "").strip():
        return "DIYKEY_FW_VERSION"
    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read(config_path or config.DEFAULT_CONFIG_PATH)
    except configparser.Error:
        return None
    for section in parser.sections():
        if parser.get(section, "fw_version", fallback="").strip():
            return "diykey.cfg"
    return None


def settle_fw_version(cfg, state_dir, config_path=None, env=None, fetch=fetch_feed,
                      timeout=LOOKUP_TIMEOUT_S):
    """Pin the latest release on a new instance; returns the version the instance reports."""
    env = os.environ if env is None else env
    pinned = config.pinned_fw_version(state_dir)
    if pinned:
        log.info("firmware %s: installed version (fw_version.json)", pinned)
        return pinned
    source = _explicit_source(config_path, env)
    if source:
        log.info("firmware %s: set by %s", cfg["fw_version"], source)
        return cfg["fw_version"]
    if config.is_adopted(state_dir):
        config.pin_fw_version(state_dir, PREVIOUS_DEFAULT)
        log.info("firmware %s: kept, the version this adopted instance has been reporting",
                 PREVIOUS_DEFAULT)
        return PREVIOUS_DEFAULT
    if (env.get("DIYKEY_FW_LOOKUP") or "1").strip().lower() in ("0", "false", "no", "off"):
        log.info("firmware %s: built-in default (DIYKEY_FW_LOOKUP=0)", cfg["fw_version"])
        return cfg["fw_version"]
    try:
        latest = _lookup(fetch, timeout)
    except Exception as exc:  # noqa: BLE001
        log.warning("firmware %s: built-in default, latest-release lookup failed (%s); "
                    "retrying at next start", cfg["fw_version"], exc)
        return cfg["fw_version"]
    config.pin_fw_version(state_dir, latest)
    log.info("firmware %s: latest AI Key release, pinned for this instance", latest)
    return latest
