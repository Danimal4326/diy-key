# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Read and update diykey.env without disturbing the rest of the file.

The three targets parse this file differently (systemd EnvironmentFile, the macOS
wrapper's shell loop, Docker's env_file). Values are therefore written plain,
unquoted, and validated to exclude anything the parsers disagree about: #, quotes,
backslashes and control characters. Comments, blank lines and unknown keys stay
where they are.
"""
import os
import re
import shutil
import time

from diykey.core import env_schema

_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
# The image's own DIYKEY_* values (deploy/docker/Dockerfile), which a cleared setting returns to.
IMAGE_ENV = "/opt/diy-key/image.env"
# Docker keeps a removed key's old value in the container's environment, so clearing one leaves
# this note for apply_to().
_CLEARED = re.compile(r"^#\s*([A-Za-z_][A-Za-z0-9_]*) cleared in the web console\s*$")
_HEADER = ("# DIY-Key settings. The local web UI edits this file; keys it does not know "
           "are kept.\n")


class EnvError(Exception):
    pass


def _strip_quotes(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def parse(text):
    """(values, lines). Last assignment wins, as in every target's parser."""
    values = {}
    lines = text.splitlines(keepends=True)
    for line in lines:
        match = _LINE.match(line.rstrip("\r\n"))
        if match:
            values[match.group(1)] = _strip_quotes(match.group(2))
    return values, lines


def read(path):
    """(values, error). A missing file is empty, not an error."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            values, _ = parse(f.read())
        return values, ""
    except FileNotFoundError:
        return {}, ""
    except OSError as e:
        return {}, f"cannot read {path}: {e}"


def cleared(path):
    """Keys the web console cleared and nothing has set since."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return set()
    values, lines = parse(text)
    return {m.group(1) for m in map(_CLEARED.match, (line.rstrip("\r\n") for line in lines))
            if m} - set(values)


def container_changes(environ, path):
    """{key: value, or None to unset}: where a container's environment differs from what
    diykey.env says now, for the settings the console can change. Docker only reads the file
    when it creates the container."""
    values, error = read(path)
    if error:
        return {}
    wanted = {k: v for k, v in values.items() if k in env_schema.SETTINGS}
    defaults = read(IMAGE_ENV)[0]
    for key in cleared(path) & set(env_schema.SETTINGS):
        wanted[key] = defaults.get(key)
    return {k: v for k, v in wanted.items() if environ.get(k) != v}


def _backup(path):
    """One timestamped copy before each edit; keep the newest five (0600)."""
    try:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        target = f"{path}.bak-{stamp}"
        shutil.copy2(path, target)
        os.chmod(target, 0o600)
        directory = os.path.dirname(path) or "."
        backups = sorted(name for name in os.listdir(directory)
                         if name.startswith(os.path.basename(path) + ".bak-"))
        for name in backups[:-5]:
            try:
                os.remove(os.path.join(directory, name))
            except OSError:
                pass
        return target
    except OSError:
        return ""


def _atomic_write(path, text):
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    try:
        original = os.stat(path)
        owner = (original.st_uid, original.st_gid)
    except OSError:
        owner = None
        # A new file written by the root launchd daemon should stay editable by the
        # account that installed it.
        try:
            owner = (int(os.environ.get("SUDO_UID", "")),
                     int(os.environ.get("SUDO_GID", "")))
        except (TypeError, ValueError):
            owner = None
    tmp = f"{path}.{os.getpid()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if owner is not None:
            try:
                os.chown(tmp, *owner)
            except OSError:
                pass
        try:
            os.replace(tmp, path)
        except OSError:
            # A single-file bind mount (Docker's /config/diykey.env) cannot be
            # replaced; rewrite the existing inode. The backup above covers a
            # crash during the non-atomic window.
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
        try:
            dfd = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError:
            pass
    finally:
        try:
            os.remove(tmp)
        except FileNotFoundError:
            pass


def write(path, updates, allowed=None, mark_cleared=False):
    """Apply {key: value} to path. Returns (changed keys, backup path). `mark_cleared` notes a
    cleared key in the file, even one only the container's environment sets.

    Raises EnvError for an unknown key or an invalid value. A value of None or an
    empty string clears the key (the line is removed when it exists).
    """
    if not isinstance(updates, dict):
        raise EnvError("settings must be an object")
    allowed = set(env_schema.SETTINGS) if allowed is None else set(allowed)
    normalized = {}
    for key, value in updates.items():
        if key not in allowed:
            raise EnvError(f"unknown setting {key}")
        clean, error = env_schema.validate(key, value)
        if error:
            raise EnvError(error)
        normalized[key] = clean

    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except FileNotFoundError:
        text = _HEADER
    except OSError as e:
        raise EnvError(f"cannot read {path}: {e}") from e

    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith(("\n", "\r")):
        lines[-1] += "\n"
    changed = []
    missing = []
    for key, value in normalized.items():
        prefix = re.compile(r"^\s*(?:export\s+)?" + re.escape(key) + r"\s*=")
        marks = [index for index, line in enumerate(lines)
                 if (m := _CLEARED.match(line.rstrip("\r\n"))) and m.group(1) == key]
        if value != "":
            for index in reversed(marks):
                lines.pop(index)
        hits = [index for index, line in enumerate(lines) if prefix.match(line)]
        if value == "":
            for index in reversed(hits):
                lines.pop(index)
            if mark_cleared and not marks:
                lines.append(f"# {key} cleared in the web console\n")
            if hits or (mark_cleared and not marks):
                changed.append(key)
            # otherwise clearing an absent key is a no-op, not a change
            continue
        if hits:
            lines[hits[0]] = f"{key}={value}\n"
            for index in reversed(hits[1:]):
                lines.pop(index)
            changed.append(key)
        else:
            missing.append((key, f"{key}={value}\n"))
    if missing:
        if lines and lines[-1].strip():
            lines.append("\n")
        lines.append("# Set by the diy-key web UI\n")
        for key, line in missing:
            lines.append(line)
            changed.append(key)
    if not changed:
        return [], ""
    backup = _backup(path) if os.path.exists(path) else ""
    _atomic_write(path, "".join(lines))
    return changed, backup
