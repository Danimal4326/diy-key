# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Execute orchestrator commands for diy-key and post the result.

Only host.reboot exists. The command is marked seen, and that is written to
<state-dir>/orchestrator-commands.json, before the reboot is scheduled. A
redelivery after the lease (also one after the reboot itself, when the result
post failed) posts the same result again and does not reboot a second time.
"""
import json
import logging
import os
import random
import subprocess

import client
from core import config

log = logging.getLogger("orchestrator")

CAPABILITIES = ["host.reboot"]


def _jitter(seconds):
    return max(1.0, seconds * random.uniform(0.8, 1.2))


def system_reboot():
    subprocess.run(["shutdown", "-r", "now"], check=False)


SEEN_FILE = "orchestrator-commands.json"
SEEN_MAX = 200


class Runner:
    """Dispatch one command at a time; injectable reboot and post for tests.

    With a state_dir the seen command IDs survive a restart or reboot (the last
    SEEN_MAX of them); without one they live in memory only.
    """

    def __init__(self, state_dir=None, reboot=None):
        self.reboot = reboot or system_reboot
        self.path = os.path.join(state_dir, SEEN_FILE) if state_dir else None
        self.load_error = ""
        self.seen = self._load()

    def _load(self):
        if not self.path:
            return {}
        try:
            with open(self.path) as f:
                data = json.load(f)
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            self.load_error = str(e)
            log.warning("control: seen-command file unreadable: %s", e)
            return {}
        seen = data.get("seen") if isinstance(data, dict) else None
        if not isinstance(seen, dict):
            self.load_error = "seen-command file has no seen map"
            log.warning("control: %s", self.load_error)
            return {}
        return {str(k): str(v) for k, v in seen.items()}

    def _mark(self, cid, state):
        updated = dict(self.seen)
        updated.pop(cid, None)
        updated[cid] = state
        while len(updated) > SEEN_MAX:
            updated.pop(next(iter(updated)))
        if self.path:
            try:
                config.atomic_write_json(self.path, {"seen": updated})
            except OSError as e:
                log.error("control: cannot persist seen commands: %s", e)
                raise
        self.seen = updated

    def handle(self, command, post):
        if not isinstance(command, dict):
            log.warning("control: command is not an object; ignoring")
            return
        cid = str(command.get("id") or "")
        action = command.get("action")
        if not cid:
            log.warning("control: command without an id; ignoring")
            return
        if self.load_error:
            try:
                post(cid, "failed", None, f"state_unreadable: {self.load_error}")
            except Exception as e:  # noqa: BLE001
                log.warning("control: failure result for %s failed: %s", cid, e)
            return
        state = self.seen.get(cid)
        if state == "scheduled":
            try:
                post(cid, "succeeded", {"reboot_scheduled": True, "duplicate": True})
            except Exception as e:  # noqa: BLE001 - the command is already applied
                log.warning("control: duplicate result for %s failed: %s", cid, e)
            return
        if state == "rejected" or action != "host.reboot":
            if state is None:
                try:
                    self._mark(cid, "rejected")
                except OSError as e:
                    log.warning("control: cannot persist rejection for %s: %s", cid, e)
            try:
                post(cid, "failed", None, f"unsupported_action: {action}")
            except Exception as e:  # noqa: BLE001
                log.warning("control: failure result for %s failed: %s", cid, e)
            return

        try:
            self._mark(cid, "scheduled")
        except OSError as e:
            # Without a durable record a redelivery after the reboot would reboot again.
            try:
                post(cid, "failed", None, f"state_not_writable: {e}")
            except Exception as pe:  # noqa: BLE001
                log.warning("control: failure result for %s failed: %s", cid, pe)
            return
        try:
            post(cid, "succeeded", {"reboot_scheduled": True})
        except Exception as e:  # noqa: BLE001 - the reboot still needs to happen
            log.warning("control: result for %s failed: %s", cid, e)
        try:
            self.reboot()
        except Exception as e:  # noqa: BLE001
            log.error("control: reboot failed: %s", e)


def run_loop(load_config, runner, stop, interval=5,
             timeout=client.DEFAULT_TIMEOUT, urlopen=None):
    """Poll until stop is set, reloading settings each cycle.

    load_config returns (config, error). A missing control key idles the loop;
    a malformed saved config logs its error until it is fixed in the web UI.
    """
    urlopen = urlopen or client.open_no_redirect
    backoff = interval

    while not stop.is_set():
        cfg, err = load_config()
        if err:
            log.warning("control: %s", err)
            stop.wait(interval)
            continue
        if not cfg or not cfg.get("control_key"):
            stop.wait(interval)
            continue

        def post(cid, status, result=None, error_text=None):
            client.post_result(cfg["commands_url"], cfg["control_key"], cid, status,
                               result, error_text, ca_file=cfg.get("ca"),
                               timeout=timeout, urlopen=urlopen)

        try:
            command = client.get_command(cfg["commands_url"], cfg["control_key"],
                                         ca_file=cfg.get("ca"), timeout=timeout,
                                         urlopen=urlopen)
        except client.Unauthorized:
            log.warning("control: unauthorized; check the control key")
            stop.wait(300)
            continue
        except client.RateLimited as e:
            stop.wait(e.retry_after or interval)
            continue
        except Exception as e:  # noqa: BLE001 - network/TLS errors
            log.warning("control: poll: %s", e)
            stop.wait(_jitter(backoff))
            backoff = min(backoff * 2, 60)
            continue

        backoff = interval
        if command is None:
            stop.wait(interval)
            continue
        try:
            runner.handle(command, post)
        except Exception:  # noqa: BLE001 - one bad command must not end the control loop
            log.exception("control: command handling failed")
        stop.wait(1)
