# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where an instance keeps its adoption state, and the one-time move out of the source tree.

Before v2 a standalone key kept its state in diykey/stage1_http/ and Linux instances in
diykey/instances/<name>/, inside the checkout. Now they live in /var/lib/diy-key/<name>
(STATE_ROOT; "default" for a standalone run), or ~/.diy-key/default/state when not root.
Docker (/state) and macOS (~/.diy-key/<instance>/state) pass their folder explicitly and are
untouched.

The token and pinned certificate are what Protect knows the key by, so the move never leaves
them split between two folders: the whole folder is copied into a staging folder next to the
new one and renamed into place, and only then is the old folder cleared. It runs only when the
instance starts (run_all, before anything else) or on an explicit command, never while another
process may be using the folder. The old folder keeps MOVED.txt, which anything still naming it
follows, and links to the files an old systemd unit reads by path. When the new folder already
holds state, or the move fails, the key keeps using the old folder and says so.
"""
import logging
import os
import shutil
import tempfile

from diykey.core import config

log = logging.getLogger("diykey.state")

STATE_ROOT = "/var/lib/diy-key"
LEGACY_DEFAULT = os.path.join(config.PROJECT_DIR, "stage1_http")
LEGACY_INSTANCES = os.path.join(config.PROJECT_DIR, "instances")
NOTE = "MOVED.txt"
_NOTE_KEY = "moved-to: "
# diykey/stage1_http/ held code before v2, so a checkout updated in place keeps its bytecode
# cache there; that alone is no state.
_NOT_STATE = (NOTE, "__pycache__")
# A unit written before the move reads these by their old path (EnvironmentFile, dhclient's
# -cf and -lf), so the old folder keeps a link to each until refresh rewrites the unit.
LINKED = ("diykey.env", "dhclient.conf", "dhclient.leases")


def default_dir(euid=None, home=None):
    """A standalone key's folder: STATE_ROOT/default as root, else under ~/.diy-key."""
    euid = os.geteuid() if euid is None else euid
    if euid == 0:
        return os.path.join(STATE_ROOT, "default")
    return os.path.join(home or os.path.expanduser("~"), ".diy-key", "default", "state")


def instance_dir(name):
    return os.path.join(STATE_ROOT, name)


def _new_home(path):
    """Where a pre-v2 folder belongs now, or None when `path` isn't one."""
    path = os.path.abspath(path)
    if path == os.path.abspath(LEGACY_DEFAULT):
        return default_dir()
    if os.path.dirname(path) == os.path.abspath(LEGACY_INSTANCES):
        return instance_dir(os.path.basename(path))
    return None


def _entries(path):
    try:
        names = os.listdir(path)
    except OSError:
        return []
    return sorted(n for n in names if n not in _NOT_STATE)


def _has_state(path):
    return bool(_entries(path))


def _note_target(path):
    try:
        with open(os.path.join(path, NOTE), encoding="utf-8") as f:
            for line in f:
                if line.startswith(_NOTE_KEY):
                    return line[len(_NOTE_KEY):].strip() or None
    except OSError:
        return None
    return None


def moved_to(path):
    """The folder a MOVED.txt note in `path` points at, when that folder holds state; else None."""
    target = _note_target(path)
    if target is None:
        return None
    if os.path.isdir(target) and _has_state(target):
        return target
    log.error("%s says the state moved to %s, but that folder is missing or empty; using %s. "
              "Restore the moved folder, or remove the note, to settle it.",
              os.path.join(path, NOTE), target, path)
    return None


def resolve(path):
    """The folder `path` stands for, without moving anything: the target of a valid MOVED.txt,
    else `path` itself."""
    path = os.path.abspath(path)
    return moved_to(path) or path


def current_default():
    """The standalone folder without moving anything: where settle() would put it, or the old
    folder while it still holds unmoved state (a stage run by hand before run_all moved it)."""
    if os.path.exists(os.path.join(LEGACY_DEFAULT, NOTE)):
        return resolve(LEGACY_DEFAULT)
    return LEGACY_DEFAULT if _has_state(LEGACY_DEFAULT) else default_dir()


def needs_move(path):
    """True when `path` is a pre-v2 folder whose state settle() would move."""
    path = os.path.abspath(path)
    return (_new_home(path) is not None and not os.path.exists(os.path.join(path, NOTE))
            and _has_state(path))


def settle(state_dir=None):
    """The folder this instance should use, moving a pre-v2 one there first when needed.

    Call it only while nothing else uses the folder: at the instance's own start, or with the
    instance stopped."""
    old = os.path.abspath(state_dir) if state_dir else os.path.abspath(LEGACY_DEFAULT)
    new = _new_home(old)
    if new is None:
        return old  # an explicit folder outside the checkout: used as given
    if os.path.exists(os.path.join(old, NOTE)):
        return resolve(old)
    if not _has_state(old):
        # Nothing there: a fresh start goes straight to the new place, when it may.
        return new if os.path.isdir(new) or _can_create(new) else old
    if os.path.isdir(new) and _has_state(new):
        log.warning("state is in %s and also in %s; using %s. Move one away to settle it.", old, new, old)
        return old
    try:
        _move(old, new)
    except OSError as e:
        log.warning("can't move the state from %s to %s (%s); using it where it is", old, new, e)
        return old
    log.info("moved the state from %s to %s", old, new)
    return new


def _copy_file(src, dst):
    return shutil.copy2(src, dst)


def _fsync_dir(path):
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _fsync_tree(root):
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            path = os.path.join(dirpath, name)
            if os.path.islink(path):
                continue
            fd = os.open(path, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        _fsync_dir(dirpath)


def _move(old, new):
    """Move everything in `old` to `new`, all or nothing: on OSError `old` is as it was."""
    parent = os.path.dirname(new)
    os.makedirs(parent, exist_ok=True)
    entries = _entries(old)
    # Staged next to the new folder so the final rename stays on one filesystem; the old
    # folder may be on another.
    staging = tempfile.mkdtemp(prefix=f".{os.path.basename(new)}.moving-", dir=parent)
    try:
        for name in entries:
            src, dst = os.path.join(old, name), os.path.join(staging, name)
            if os.path.islink(src):
                os.symlink(os.readlink(src), dst)
            elif os.path.isdir(src):
                shutil.copytree(src, dst, symlinks=True, copy_function=_copy_file)
            else:
                _copy_file(src, dst)
        os.chmod(staging, 0o700)
        _fsync_tree(staging)
        if os.path.isdir(new):
            os.rmdir(new)  # empty: settle() stops before a move into a folder with state
        os.rename(staging, new)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    _fsync_dir(parent)
    try:
        _write_note(old, new)
    except OSError:
        # Without the note the old folder still looks unmoved: undo, so only one copy counts.
        shutil.rmtree(new, ignore_errors=True)
        raise
    # The note now makes the new folder the one in use; what follows only tidies the old one.
    for name in entries:
        path = os.path.join(old, name)
        try:
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path)
            else:
                os.unlink(path)
            if name in LINKED:
                os.symlink(os.path.join(new, name), path)
        except OSError as e:
            log.warning("moved the state to %s but could not tidy %s (%s); %s is the one in use",
                        new, path, e, new)


def _write_note(old, new):
    path = os.path.join(old, NOTE)
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("This instance's state moved out of the source tree (diy-key v2).\n"
                    "The key reads it from the folder below; units that still name this folder "
                    "follow it.\n"
                    f"{_NOTE_KEY}{new}\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    _fsync_dir(old)


def _can_create(path):
    parent = os.path.dirname(path)
    while parent and not os.path.isdir(parent):
        parent = os.path.dirname(parent)
    return bool(parent) and os.access(parent, os.W_OK)
