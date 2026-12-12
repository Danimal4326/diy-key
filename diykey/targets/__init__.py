# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Deployment-target adapter for the local web UI.

The same page runs under systemd on Linux, launchd on macOS and Docker. Each target
keeps diykey.env somewhere else and applies it differently; this module owns those
differences so the UI never guesses. Restarts are best effort and never escalate:
systemd is asked to restart the unit; launchd is asked by touching the wrapper's
restart file; in Docker run_all restarts the key inside its container (SIGHUP), and
without run_all the container has to be recreated (no Docker socket is mounted).
"""
import logging
import os
import signal
import subprocess
import sys
import threading
import time


log = logging.getLogger("diykey.targets")

# Imported after the package's own names: each runtime module imports this package back.
from diykey.targets import docker  # noqa: E402
from diykey.targets import launchd  # noqa: E402
from diykey.targets import services  # noqa: E402
from diykey.targets import systemd  # noqa: E402


RESTART_NAMES = ("core", "vlm", "stt")


def _in_container():
    """Docker writes /.dockerenv in every container; tests fake this to describe other hosts."""
    return os.path.exists("/.dockerenv")


def _env(environ):
    return os.environ if environ is None else environ


def _state_dir(state_dir):
    return os.path.abspath(state_dir or ".")


def detect(state_dir, environ=None, platform=None):
    """Describe this install: target kind, env file, and how a restart is applied."""
    env = _env(environ)
    platform = platform or sys.platform
    explicit = (env.get("DIYKEY_ENV_FILE") or "").strip()
    forced_docker = (env.get("DIYKEY_CONTAINER") == "1"
                     or (explicit and explicit.startswith("/config/")))
    docker = forced_docker or (platform != "darwin" and _in_container())
    if explicit:
        env_file = os.path.expanduser(explicit)
    elif docker:
        env_file = "/config/diykey.env"
        if not os.path.exists(env_file):
            env_file = os.path.join(_state_dir(state_dir), "diykey.env")
    elif platform == "darwin":
        env_file = os.path.join(launchd._instance_base(state_dir, env), "diykey.env")
    else:
        env_file = os.path.join(_state_dir(state_dir), "diykey.env")

    if docker:
        kind, label = "docker", "Docker"
        restart, note = "recreate", ("Saving writes the mounted diykey.env, which the key reads "
                                     "each time it starts.")
    elif platform == "darwin":
        kind, label = "launchd", "macOS launchd"
        restart, note = "launchd", ("Saving writes the instance env file and asks the "
                                    "wrapper to restart.")
    elif systemd._looks_like_diykey(env.get("DIYKEY_UNIT") or systemd._read_cgroup_unit()):
        kind, label = "systemd", "Linux systemd"
        restart, note = "systemd", "Saving writes the unit's EnvironmentFile and restarts it."
    else:
        kind, label = "standalone", "Standalone"
        restart, note = "manual", ("Saving writes the env file. Restart the process to "
                                   "apply it.")
    writable = os.access(env_file, os.W_OK) if os.path.exists(env_file) else \
        os.access(os.path.dirname(env_file) or ".", os.W_OK)
    if docker and not explicit and not os.path.exists("/config/diykey.env"):
        # Without the single-file mount, writing here only changes the container layer.
        writable = False
        note = ("diykey.env is not mounted at /config; use this repository's compose.yaml, "
                "or set DIYKEY_ENV_FILE to a mounted path.")
    return {
        "kind": kind,
        "label": label,
        "env_file": env_file,
        "env_writable": bool(writable),
        "restart": restart,
        "note": note,
        "unit": systemd._detected_unit(state_dir, env, kind),
        "instance": launchd._instance_name(state_dir, env),
    }


def _which(name):
    for directory in (os.environ.get("PATH") or "").split(os.pathsep):
        candidate = os.path.join(directory, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return ""


def apply_info(state_dir, environ=None, platform=None, info=None):
    """When saved settings take effect on this runtime, and what a restart runs."""
    env = _env(environ)
    info = info or detect(state_dir, env, platform)
    kind = info["kind"]
    writable = info["env_writable"]
    if kind == "docker":
        if docker._supervisor(env) and docker.mounted_env_file(env):
            return {"runtime": "docker", "takes_effect": "when the key restarts",
                    "restart_runs": "", "auto": writable}
        return {"runtime": "docker", "takes_effect": "when the container is recreated",
                "restart_runs": "docker compose up -d", "auto": False}
    if kind == "launchd":
        return {"runtime": "launchd", "takes_effect": "when the key restarts",
                "restart_runs": f"touch {launchd._restart_file(state_dir, env)}", "auto": writable}
    if kind == "systemd":
        return {"runtime": "systemd", "takes_effect": "when the service restarts",
                "restart_runs": f"systemctl restart {info['unit'] or '<unit>'}",
                "auto": bool(writable and info["unit"] and _which("systemctl"))}
    return {"runtime": "manual", "takes_effect": "when the key restarts",
            "restart_runs": "", "auto": False}


def restart(state_dir, environ=None, platform=None, delay=0.8, service="core", values=None):
    """Ask the supervisor to restart this instance. Returns {ok, message, scheduled}; for a
    model server, which no runtime lets the key restart, {ok: False, error, hint}."""
    env = _env(environ)
    info = detect(state_dir, env, platform)
    if service != "core":
        error, hint = services._server_unreachable(service, info, values or {}, "restart")
        return {"ok": False, "scheduled": False, "error": error, "hint": hint,
                "message": error}
    kind = info["kind"]
    apply = apply_info(state_dir, env, platform, info)
    if kind == "systemd":
        unit = info["unit"]
        if not unit or not _which("systemctl"):
            return {"ok": False, "scheduled": False,
                    "message": "systemd unit not found; restart it manually"}
        def run():
            time.sleep(delay)
            subprocess.run(["systemctl", "restart", unit], capture_output=True,
                           timeout=30)
        threading.Thread(target=run, daemon=True, name="diykey-webui-restart").start()
        return {"ok": True, "scheduled": True,
                "message": f"Restarting: {apply['restart_runs']}. Saved settings take "
                           f"effect {apply['takes_effect']}."}
    if kind == "launchd":
        trigger = launchd._restart_file(state_dir, env)
        try:
            os.makedirs(os.path.dirname(trigger), exist_ok=True)
        except OSError as e:
            return {"ok": False, "scheduled": False,
                    "message": f"cannot reach {trigger}: {e}"}

        def touch():
            time.sleep(delay)
            try:
                with open(trigger, "a"):
                    os.utime(trigger, None)
            except OSError as e:
                log.warning("cannot touch %s: %s", trigger, e)
        threading.Thread(target=touch, daemon=True, name="diykey-webui-restart").start()
        return {"ok": True, "scheduled": True,
                "message": f"Restarting: {apply['restart_runs']}. Saved settings take "
                           f"effect {apply['takes_effect']}."}
    if kind == "docker" and docker._supervisor(env):
        pid = docker._supervisor(env)

        def hang_up():
            time.sleep(delay)
            os.kill(pid, signal.SIGHUP)
        threading.Thread(target=hang_up, daemon=True, name="diykey-webui-restart").start()
        return {"ok": True, "scheduled": True, "message": "Restarting the key."}
    if kind == "docker":
        return {"ok": True, "scheduled": False,
                "message": f"Saved settings take effect {apply['takes_effect']}: run "
                           f"{apply['restart_runs']}."}
    return {"ok": False, "scheduled": False,
            "message": f"Saved settings take effect {apply['takes_effect']}: restart the "
                       "process."}
