# SPDX-License-Identifier: AGPL-3.0-or-later
"""macOS launchd: the ~/.diy-key/<instance>/ layout and the restart file the wrapper watches.
deploy/macos/paths.sh defines the same layout for the shell side; keep the two in step."""
import os
from diykey import targets


def _instance_name(state_dir, environ):
    name = (environ.get("DIYKEY_INSTANCE") or "").strip()
    if name:
        return name
    path = targets._state_dir(state_dir)
    if os.path.basename(path) == "state":
        return os.path.basename(os.path.dirname(path)) or "main"
    return os.path.basename(path) or "main"


def _instance_base(state_dir, environ):
    path = targets._state_dir(state_dir)
    if os.path.basename(path) == "state":
        return os.path.dirname(path)
    if (environ.get("DIYKEY_INSTANCE") or "").strip():
        return os.path.join(os.path.expanduser("~"), ".diy-key",
                            _instance_name(state_dir, environ))
    return path


def _restart_file(state_dir, env):
    return env.get("DIYKEY_RESTART_FILE") or os.path.join(_instance_base(state_dir, env),
                                                          "restart")
