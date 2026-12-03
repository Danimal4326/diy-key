# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Execute orchestrator commands for diy-key and post the result.

Only host.reboot exists. The command is marked seen before the reboot is
scheduled, so a redelivery after the lease posts the same success result and
does not schedule a second reboot.
"""
import logging
import random
import subprocess
import time

import client

log = logging.getLogger("orchestrator")


def _jitter(seconds):
    return max(1.0, seconds * random.uniform(0.8, 1.2))


def system_reboot():
    subprocess.run(["shutdown", "-r", "now"], check=False)


class Runner:
    """Dispatch one command at a time; injectable reboot and post for tests."""

    def __init__(self, reboot=None):
        self.reboot = reboot or system_reboot
        self.seen = {}

    def handle(self, command, post):
        cid = str((command or {}).get("id") or "")
        action = (command or {}).get("action")
        if not cid:
            log.warning("control: command without an id; ignoring")
            return
        if cid in self.seen:
            if action == "host.reboot":
                try:
                    post(cid, "succeeded", {"reboot_scheduled": True, "duplicate": True})
                except Exception as e:  # noqa: BLE001 - the command is already applied
                    log.warning("control: duplicate result for %s failed: %s", cid, e)
            return
        if action != "host.reboot":
            self.seen[cid] = "rejected"
            try:
                post(cid, "failed", None, f"unsupported_action: {action}")
            except Exception as e:  # noqa: BLE001
                log.warning("control: failure result for %s failed: %s", cid, e)
            return

        self.seen[cid] = "scheduled"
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
    urlopen = urlopen or client.request.urlopen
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
        except client.OrchestratorError as e:
            log.warning("control: poll: %s", e)
            stop.wait(_jitter(backoff))
            backoff = min(backoff * 2, 60)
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
        runner.handle(command, post)
        stop.wait(1)
