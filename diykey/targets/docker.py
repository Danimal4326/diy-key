# SPDX-License-Identifier: AGPL-3.0-or-later
"""Docker: the mounted diykey.env, run_all as the supervisor, and the compose service names."""
import os
from diykey import targets


# Service names in deploy/docker/compose*.yaml.
_COMPOSE = {"core": "diykey", "database": "postgres", "vlm": "vlm", "stt": "stt"}


def mounted_env_file(environ=None):
    """The diykey.env mounted into this container, or "" outside one or without the mount."""
    info = targets.detect("/state", environ)
    explicit = (targets._env(environ).get("DIYKEY_ENV_FILE") or "").strip()
    if info["kind"] != "docker" or not os.path.isfile(info["env_file"]) or \
            not (explicit or info["env_file"] == "/config/diykey.env"):
        return ""
    return info["env_file"]


def _supervisor(env):
    """run_all.py's pid when it started this web UI, else 0."""
    pid = (env.get("DIYKEY_SUPERVISOR_PID") or "").strip()
    return int(pid) if pid.isdigit() and int(pid) == os.getppid() else 0
