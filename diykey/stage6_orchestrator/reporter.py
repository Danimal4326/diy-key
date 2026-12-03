#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Report a diy-key instance to diy-orchestrator and run its control loop.

Started by run_all.py only when DIY_ORCHESTRATOR_KEY is set. The reporter is a
separate process so a slow HTTP call never stalls the emulated device stages.
The report key and control key are read from the environment and never logged.
"""
import argparse
import json
import logging
import os
import signal
import sys
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _path in (_ROOT, _HERE, os.path.join(_ROOT, "stage3_wss")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from core import config  # noqa: E402
import client  # noqa: E402
import control  # noqa: E402
import payload  # noqa: E402
import system_stats  # noqa: E402

log = logging.getLogger("orchestrator")


def read_runtime(state_dir):
    try:
        with open(os.path.join(state_dir, "runtime.json")) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _identity(cfg, args, state_dir):
    device_id = (args.device_id or cfg.get("device_id") or "").strip()
    hostname = (args.hostname or cfg.get("hostname") or device_id or "diy-key").strip()
    address = "" if not args.bind_ip or args.bind_ip == "0.0.0.0" else args.bind_ip
    return {
        "id": device_id or hostname,
        "name": hostname,
        "address": address,
        "version": config.effective_fw_version(cfg, state_dir),
    }


def report_loop(report_cfg, state_dir, identity, console_host, capabilities,
                started_epoch, stop):
    interval = report_cfg["interval"]
    backoff = 30
    while not stop.is_set():
        runtime = read_runtime(state_dir)
        try:
            metrics = system_stats.collect_system_metrics()
        except Exception as e:  # noqa: BLE001 - a metrics failure must not stop reports
            log.warning("host metrics unavailable: %s", e)
            metrics = {}
        report = payload.build_report(
            runtime=runtime,
            metrics=metrics,
            identity=identity,
            adopted=config.is_adopted(state_dir),
            console_host=console_host,
            capabilities=capabilities,
            started_epoch=started_epoch,
        )
        try:
            client.post_report(report_cfg, report)
        except client.Unauthorized:
            log.warning("report: unauthorized; check DIY_ORCHESTRATOR_KEY")
            stop.wait(300)
            continue
        except client.RateLimited as e:
            stop.wait(e.retry_after or interval)
            continue
        except client.Invalid as e:
            log.warning("report: rejected: %s", e)
            stop.wait(interval)
            continue
        except Exception as e:  # noqa: BLE001 - network/TLS errors
            log.warning("report: post failed: %s", e)
            stop.wait(max(30, min(300, backoff)))
            backoff = min(backoff * 2, 300)
            continue
        backoff = 30
        stop.wait(interval)


def main():
    cfg = config.load_config_and_logging(sys.argv[1:])
    ap = argparse.ArgumentParser(description=__doc__)
    config.add_common_flags(ap)
    ap.add_argument("--state-dir", default=None,
                    help="instance state directory; runtime.json lives here")
    ap.add_argument("--bind-ip", default="0.0.0.0")
    ap.add_argument("--hostname", default=cfg["hostname"])
    ap.add_argument("--device-id", default=cfg["device_id"])
    args = ap.parse_args()

    state_dir = config.resolve_state_dir(args.state_dir)
    try:
        report_cfg = client.report_config_from_env()
    except ValueError as e:
        log.error("reporter configuration: %s", e)
        return 2
    if report_cfg is None:
        log.info("orchestrator reporter disabled (DIY_ORCHESTRATOR_KEY is not set)")
        return 0

    capabilities = []
    control_key = None
    commands_url = None
    try:
        control_key = client.control_key_from_env()
        if control_key:
            commands_url = client.commands_url_from_env(report_cfg["endpoint"])
            capabilities = ["host.reboot"]
    except ValueError as e:
        log.error("control configuration: %s", e)
        control_key = None
        capabilities = []

    identity = _identity(cfg, args, state_dir)
    console_host = str(cfg.get("host") or "")
    started_epoch = time.time()
    stop = threading.Event()

    def _stop(*_):
        stop.set()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    threads = [threading.Thread(
        target=report_loop,
        args=(report_cfg, state_dir, identity, console_host, capabilities,
              started_epoch, stop),
        name="orchestrator-report", daemon=True)]
    runner = control.Runner()
    if control_key and commands_url:
        threads.append(threading.Thread(
            target=control.run_loop,
            args=(commands_url, control_key, report_cfg.get("ca"), runner, stop),
            name="orchestrator-control", daemon=True))
    else:
        log.info("orchestrator control disabled (DIY_ORCHESTRATOR_CONTROL_KEY is not set)")

    for thread in threads:
        thread.start()
    try:
        while not stop.is_set():
            if not any(thread.is_alive() for thread in threads):
                break
            stop.wait(1)
    except KeyboardInterrupt:
        stop.set()
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
