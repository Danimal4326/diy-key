#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Report a diy-key instance to diy-orchestrator and run its control loop.

Started by run_all.py as a separate process so a slow HTTP call never stalls
the emulated device stages. Settings come from <state-dir>/orchestrator.json
(written by the local web UI) or DIY_ORCHESTRATOR_* in the environment. The
file is reloaded every cycle; keys are never logged.
"""
import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from datetime import datetime, timezone

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _path in (_ROOT, _HERE, os.path.join(_ROOT, "stage3_wss")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from core import config  # noqa: E402
import client  # noqa: E402
import control  # noqa: E402
import payload  # noqa: E402
import settings  # noqa: E402
import system_stats  # noqa: E402

log = logging.getLogger("orchestrator")


def _now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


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


def _post_cfg(cfg):
    return {"endpoint": cfg["endpoint"], "key": cfg["report_key"], "ca": cfg.get("ca")}


def _outage_summary(status, now):
    if not status.get("outage_active"):
        return None
    return {
        "start": status.get("outage_start") or now,
        "end": now,
        "failures": int(status.get("outage_failures") or 0),
        "last_error": str(status.get("outage_last_error") or "")[:300],
        "restarted": bool(status.get("outage_restarted")),
    }


def _record_outage_failure(state_dir, err):
    status = settings.read_status(state_dir)
    fields = {
        "outage_active": True,
        "outage_failures": int(status.get("outage_failures") or 0) + 1,
        "outage_last_error": str(err)[:300],
    }
    if not status.get("outage_active"):
        fields["outage_start"] = _now()
        fields["outage_restarted"] = False
    settings.write_status(state_dir, **fields)


def _clear_outage(state_dir):
    settings.write_status(
        state_dir,
        outage_active=False,
        outage_start="",
        outage_failures=0,
        outage_last_error="",
        outage_restarted=False,
    )


def _report_once(state_dir, identity, console_host, started_epoch, cfg, state):
    """Send one report and return how long to wait before the next one."""
    runtime = read_runtime(state_dir)
    try:
        metrics = system_stats.collect_system_metrics()
    except Exception as e:  # noqa: BLE001 - a metrics failure must not stop reports
        log.warning("host metrics unavailable: %s", e)
        metrics = {}
    capabilities = control.CAPABILITIES if cfg.get("control_key") else []
    status = settings.read_status(state_dir)
    report = payload.build_report(
        runtime=runtime,
        metrics=metrics,
        identity=identity,
        adopted=config.is_adopted(state_dir),
        console_host=console_host,
        capabilities=capabilities,
        started_epoch=started_epoch,
        outage=_outage_summary(status, _now()),
    )
    settings.write_status(state_dir, last_attempt=_now(), target=cfg["endpoint"])
    try:
        code = client.post_report(_post_cfg(cfg), report)
    except client.Unauthorized:
        log.warning("report: unauthorized; check the report key")
        settings.write_status(state_dir, last_status=401, last_error="unauthorized")
        return 300
    except client.RateLimited as e:
        settings.write_status(state_dir, last_status=429, last_error="rate limited")
        return e.retry_after or cfg["interval"]
    except client.Invalid as e:
        log.warning("report: rejected: %s", e)
        settings.write_status(state_dir, last_status=e.status or 400, last_error=str(e))
        return cfg["interval"]
    except Exception as e:  # noqa: BLE001 - network/TLS errors
        log.warning("report: post failed: %s", e)
        _record_outage_failure(state_dir, e)
        settings.write_status(state_dir, last_status=getattr(e, "status", None) or 0,
                              last_error=str(e)[:300])
        wait = max(30, min(300, state["backoff"]))
        state["backoff"] = min(state["backoff"] * 2, 300)
        return wait

    state["backoff"] = 30
    settings.write_status(state_dir, last_success=_now(), last_status=code, last_error="")
    if status.get("outage_active"):
        _clear_outage(state_dir)
    return cfg["interval"]


def report_loop(state_dir, identity, console_host, started_epoch, stop):
    """Reload settings each cycle; idle until the UI or environment configures them.

    Any unexpected error (a full disk, odd data in runtime.json) is logged and the
    cycle retried, so the thread never ends while the process runs."""
    state = {"backoff": 30}
    last_error = None
    try:
        if settings.read_status(state_dir).get("outage_active"):
            settings.write_status(state_dir, outage_restarted=True)
    except OSError as e:
        log.warning("report: cannot update status: %s", e)
    while not stop.is_set():
        try:
            cfg, err = settings.load(state_dir)
            if err:
                if err != last_error:
                    log.warning("report: %s", err)
                    last_error = err
                stop.wait(10)
                continue
            if not cfg:
                stop.wait(10)
                continue
            last_error = None
            wait = _report_once(state_dir, identity, console_host, started_epoch, cfg, state)
        except Exception:  # noqa: BLE001 - keep reporting after an unexpected failure
            log.exception("report: cycle failed")
            wait = 30
        stop.wait(wait)


def main():
    cfg = config.load_config_and_logging(sys.argv[1:])
    ap = argparse.ArgumentParser(description=__doc__)
    config.add_common_flags(ap)
    ap.add_argument("--state-dir", default=None,
                    help="instance state directory; runtime.json and orchestrator.json live here")
    ap.add_argument("--bind-ip", default="0.0.0.0")
    ap.add_argument("--hostname", default=cfg["hostname"])
    ap.add_argument("--device-id", default=cfg["device_id"])
    args = ap.parse_args()

    state_dir = config.resolve_state_dir(args.state_dir)
    identity = _identity(cfg, args, state_dir)
    console_host = str(cfg.get("host") or "")
    started_epoch = time.time()
    stop = threading.Event()

    def _stop(*_):
        stop.set()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    loaded, err = settings.load(state_dir)
    if err:
        log.warning("orchestrator settings: %s", err)
    elif not loaded:
        log.info("orchestrator settings are empty; configure them in the local web UI")

    threads = [
        threading.Thread(target=report_loop,
                         args=(state_dir, identity, console_host, started_epoch, stop),
                         name="orchestrator-report", daemon=True),
        threading.Thread(target=control.run_loop,
                         args=(lambda: settings.load(state_dir), control.Runner(state_dir=state_dir), stop),
                         name="orchestrator-control", daemon=True),
    ]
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
