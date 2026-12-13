#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Run multiple independent AI Key emulator instances, each as its own systemd
unit that survives reboot and keeps a fixed identity (MAC/device-id,
generated once at creation).

Each instance gets a macvlan sub-interface with its own MAC and DHCP lease (or static
address), a separate L2 device. destroy refuses a registry entry in physical mode (bound to a
real interface), which create never writes, rather than tear down the host's own network.

CLI usage, from the repository root:
  sudo venv/bin/python diykey/core/instance_manager.py create <name> [--parent-iface <iface>]
  sudo venv/bin/python diykey/core/instance_manager.py destroy <name>
  sudo venv/bin/python diykey/core/instance_manager.py refresh <name> [--python <interpreter>]
  sudo venv/bin/python diykey/core/instance_manager.py list
"""
import argparse
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
from http.client import HTTPException

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_THIS_DIR)

from diykey.core import config
from diykey import targets
from diykey.core import state

PROJECT_DIR = _PROJECT_DIR
# Each instance's state, and the registry of instances (core/state.py moves older ones here).
INSTANCES_DIR = state.STATE_ROOT
REGISTRY_PATH = os.path.join(INSTANCES_DIR, "registry.json")
RUN_ALL = os.path.join(PROJECT_DIR, "run_all.py")
SYSTEMD_DIR = "/etc/systemd/system"

NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,12}$")
DHCP_TIMEOUT_S = 20


class InstanceError(Exception):
    pass


def _unit_name(name):
    return f"diy-key-instance-{name}.service"


def _unit_path(name):
    return os.path.join(SYSTEMD_DIR, _unit_name(name))


def _move_legacy_registry():
    """Before v2 the registry and instance folders lived in diykey/instances/. Move the
    registry; each instance's folder moves when that instance next starts (or on refresh),
    and _load_registry follows the MOVED.txt it leaves behind."""
    old = os.path.join(state.LEGACY_INSTANCES, "registry.json")
    if os.path.exists(REGISTRY_PATH) or not os.path.exists(old):
        return
    with open(old) as f:
        reg = json.load(f)
    os.makedirs(INSTANCES_DIR, exist_ok=True)
    _save_registry(reg)
    os.replace(old, old + ".moved")


def _load_registry():
    """The registry, each entry's state_dir resolved to the folder in use. Never moves state:
    this runs for `list` too, while the instances may be running."""
    _move_legacy_registry()
    try:
        with open(REGISTRY_PATH) as f:
            reg = json.load(f)
    except FileNotFoundError:
        return {}
    except PermissionError:
        raise
    except (OSError, json.JSONDecodeError) as e:
        # Returning {} here would make create overwrite every existing instance.
        raise RuntimeError(f"instance registry {REGISTRY_PATH} is unreadable: {e}") from e
    for entry in reg.values():
        if entry.get("state_dir"):
            entry["state_dir"] = state.resolve(entry["state_dir"])
    return reg


def _save_registry(reg):
    config.atomic_write_json(REGISTRY_PATH, reg)


def _iface_exists(iface):
    return os.path.exists(f"/sys/class/net/{iface}")


def _random_mac():
    return config.UBNT_OUI + "".join(f"{random.randint(0, 255):02X}" for _ in range(3))


def _mac_with_colons(mac_nosep):
    return ":".join(mac_nosep[i:i + 2] for i in range(0, 12, 2))


def _systemctl(*args):
    return subprocess.run(["systemctl", *args], capture_output=True, text=True)


def _is_active(name):
    r = _systemctl("is-active", _unit_name(name))
    return r.stdout.strip() == "active"


def _get_ip_on_iface(iface):
    try:
        out = subprocess.run(["ip", "-4", "-json", "addr", "show", iface],
                             capture_output=True, text=True, timeout=5)
        data = json.loads(out.stdout or "[]")
        for link in data:
            for addr in link.get("addr_info", []):
                if addr.get("family") == "inet":
                    return addr.get("local")
    except (subprocess.SubprocessError, json.JSONDecodeError, OSError):
        pass
    return None


def list_instances():
    """Registry entries enriched with live status; `running` cross-checks the
    real systemd unit state rather than trusting the registry."""
    reg = _load_registry()
    out = []
    for name, entry in sorted(reg.items()):
        out.append({
            **entry, "name": name,
            "running": _is_active(name),
            "ip": _get_ip_on_iface(entry["iface"]),
        })
    return out


def _build_unit(entry):
    common_args = [
        "--iface", entry["iface"],
        "--mac", entry["mac"],
        "--device-id", entry["device_id"],
        "--hostname", entry["hostname"],
        "--state-dir", entry["state_dir"],
    ]
    python = entry.get("python") or sys.executable
    exec_start = " ".join(shlex.quote(a) for a in [python, RUN_ALL] + common_args)

    pre_lines = []
    post_lines = []
    if entry["mode"] == "macvlan":
        iface, parent, mac_colons = entry["iface"], entry["parent_iface"], entry["mac_display"]
        # '-' prefix tolerates nonzero exit: cleanup only does real work after a
        # crash left the interface behind (a normal first start has nothing to delete).
        pre_lines = [
            f"ExecStartPre=-/sbin/ip link del {shlex.quote(iface)}",
            f"ExecStartPre=/sbin/ip link add link {shlex.quote(parent)} "
            f"name {shlex.quote(iface)} address {shlex.quote(mac_colons)} type macvlan mode bridge",
            f"ExecStartPre=/sbin/ip link set {shlex.quote(iface)} up",
        ]
        if entry.get("netmode") == "static":
            prefix = config.netmask_to_prefix(entry.get("netmask")) or 24
            pre_lines.append(
                f"ExecStartPre=/sbin/ip addr add {shlex.quote(str(entry['ip']))}/{prefix} "
                f"dev {shlex.quote(iface)}")
            if entry.get("gateway"):
                pre_lines.append(
                    f"ExecStartPre=-/sbin/ip route add default via "
                    f"{shlex.quote(str(entry['gateway']))} dev {shlex.quote(iface)}")
            post_lines = [
                f"ExecStopPost=-/sbin/ip link del {iface}",
            ]
        else:
            leases = os.path.join(entry["state_dir"], "dhclient.leases")
            pidfile = f"/run/dhclient-{iface}.pid"
            # dhclient 4.4.3-P1 has no -H flag, so override DHCP option 12 via a
            # per-interface config file with `send host-name "...";` (-cf).
            dhclient_conf = os.path.join(entry["state_dir"], "dhclient.conf")
            # -1 waits for one lease attempt instead of daemonising before the address
            # exists, which otherwise lets run_all resolve 0.0.0.0 on a cold boot.
            pre_lines.append(f"ExecStartPre=/usr/sbin/dhclient -1 -pf {shlex.quote(pidfile)} "
                             f"-lf {shlex.quote(leases)} -cf {shlex.quote(dhclient_conf)} "
                             f"{shlex.quote(iface)}")
            post_lines = [
                f"ExecStopPost=-/usr/bin/pkill -f 'dhclient.* {iface}$'",
                f"ExecStopPost=-/sbin/ip link del {iface}",
            ]

    lines = [
        "[Unit]",
        f"Description=AI Key emulator instance '{entry['name']}' ({entry['mode']})",
        # postgresql.service orders after the console's result database when one exists;
        # a host without PostgreSQL still starts (ordering only, no hard dependency).
        "After=network-online.target postgresql.service",
        "Wants=network-online.target",
        "",
        "[Service]",
        "Type=simple",
        f"WorkingDirectory={PROJECT_DIR}",
        # Optional per-instance AI settings (DIYKEY_RAM_MODEL, DIYKEY_CLIP, ...); missing is fine.
        f"EnvironmentFile=-{os.path.join(entry['state_dir'], 'inference.env')}",
        f"EnvironmentFile=-{os.path.join(entry['state_dir'], 'diykey.env')}",
        *pre_lines,
        f"ExecStart={exec_start}",
        *post_lines,
        "Restart=on-failure",
        "RestartSec=5",
        "KillMode=control-group",
        "TimeoutStopSec=10",
        "",
        "[Install]",
        "WantedBy=multi-user.target",
        "",
    ]
    return "\n".join(lines)


def _prepare_state(entry):
    """Write the per-instance dhclient config used by the unit (capability
    files are written by _build_unit's caller, not by the renderer)."""
    if entry["mode"] == "macvlan" and entry.get("netmode") != "static":
        os.makedirs(entry["state_dir"], mode=0o700, exist_ok=True)
        with open(os.path.join(entry["state_dir"], "dhclient.conf"), "w") as f:
            f.write(f'send host-name "{entry["hostname"]}";\n')


def _write_and_start_unit(entry):
    _prepare_state(entry)
    with open(_unit_path(entry["name"]), "w") as f:
        f.write(_build_unit(entry))
    _systemctl("daemon-reload")
    r = _systemctl("enable", "--now", _unit_name(entry["name"]))
    if r.returncode != 0:
        raise InstanceError(f"systemd failed to start the instance: {r.stderr.strip()}")


def _unit_python(name):
    """The interpreter an installed unit runs, from its ExecStart line, or None."""
    try:
        with open(_unit_path(name), encoding="utf-8") as f:
            for line in f:
                if line.startswith("ExecStart="):
                    words = shlex.split(line[len("ExecStart="):])
                    return words[0] if words else None
    except (OSError, ValueError):
        return None
    return None


def refresh_instance(name, python=None):
    """Rewrite and restart an existing instance's unit from the registry, preserving its
    identity (MAC/device-id). The unit keeps the interpreter it was created with unless
    `python` names another, so refreshing with the system python can't drop the venv. A
    pre-v2 state folder is moved first, with the instance stopped, so the unit names the new
    folder."""
    reg = _load_registry()
    entry = reg.get(name)
    if not entry:
        raise InstanceError(f"no such instance {name!r}")
    before = dict(entry)
    entry["python"] = (os.path.abspath(python) if python
                       else entry.get("python") or _unit_python(name) or sys.executable)
    if state.needs_move(entry["state_dir"]):
        _systemctl("stop", _unit_name(name))
        if _is_active(name):
            raise InstanceError(f"could not stop {_unit_name(name)} to move its state")
        entry["state_dir"] = state.settle(entry["state_dir"])
    if entry != before:
        _save_registry(reg)
    _write_and_start_unit(entry)
    _systemctl("restart", _unit_name(name))
    return {**entry, "name": name, "running": True}


def _inference_health(url):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=1.0) as resp:
            body = json.loads(resp.read(1 << 20))
    except (OSError, ValueError, HTTPException):
        return False
    if not isinstance(body, dict) or body.get("ok") is not True:
        return False
    service = body.get("service")
    api = body.get("api")
    if service is None and api is None:
        return True
    return service == "diy-inference" and type(api) is int and api == 1


def _inference_installer():
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(_PROJECT_DIR)))
    candidates = [os.environ.get("DIY_INFERENCE_INSTALLER", ""),
                  "/opt/diy-inference/deploy/linux/install.sh",
                  os.path.join(project_root, "diy-inference",
                               "diy-inference-git", "deploy", "linux", "install.sh"),
                  os.path.join(project_root, "diy-inference",
                               "deploy", "linux", "install.sh")]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return ""


def _write_inference_env(state_dir, values):
    os.makedirs(state_dir, mode=0o700, exist_ok=True)
    path = os.path.join(state_dir, "inference.env")
    keep = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            keep = [line for line in f if not line.startswith(
                ("DIYKEY_MODELD_MODE=", "DIYKEY_MODELD_URL=", "DIYKEY_MODELD_TOKEN="))]
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(keep)
        for key, value in values.items():
            f.write(f"{key}={value}\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _inference_token():
    for path in ("/etc/diy-inference/token",
                 "/var/lib/diy-inference/token",
                 os.path.join(os.environ.get("XDG_STATE_HOME",
                                             os.path.expanduser("~/.local/state")),
                              "diy-inference", "token")):
        try:
            with open(path, encoding="utf-8") as f:
                value = f.read().strip()
                if value:
                    return value
        except OSError:
            continue
    return ""


def _env_has(path, key):
    try:
        with open(path, encoding="utf-8") as f:
            return any(line.startswith(key + "=") for line in f)
    except OSError:
        return False


def _configure_inference(state_dir, mode, model):
    """Write the per-instance modeld settings before the unit starts."""
    mode = (mode or "local").strip()
    values = {"DIYKEY_MODELD_MODE": "local"}
    if mode.startswith("remote="):
        url = mode[len("remote="):].strip()
        if not url or not url.startswith(("http://", "https://")) or any(c.isspace() for c in url):
            raise InstanceError("--inference remote= needs an http(s) URL")
        if not _inference_health(url):
            raise InstanceError(f"remote inference is not healthy: {url}")
        values = {"DIYKEY_MODELD_MODE": "remote", "DIYKEY_MODELD_URL": url}
        token = _inference_token()
        if token:
            values["DIYKEY_MODELD_TOKEN"] = token
    elif mode == "auto":
        token = _inference_token()
        found = ""
        for url in ("http://127.0.0.1:8090", "http://127.0.0.1:8091",
                    "http://inference:8090", "http://inference:8091",
                    "http://diy-inference:8090", "http://diy-inference:8091"):
            if _inference_health(url):
                found = url
                break
        if not found and model:
            installer = _inference_installer()
            if installer:
                print(f"installing diy-inference from {installer}", file=sys.stderr)
                result = subprocess.run(["sh", installer, "--model", model, "--port", "8092"], check=False)
                if result.returncode == 0:
                    token = _inference_token()
                    for url in ("http://127.0.0.1:8090", "http://127.0.0.1:8091",
                                "http://inference:8090"):
                        if _inference_health(url):
                            found = url
                            break
        if not found:
            print("inference: no daemon available; using the local detector", file=sys.stderr)
            if model and not _env_has(os.path.join(state_dir, "diykey.env"), "DIYKEY_RAM_MODEL"):
                values["DIYKEY_RAM_MODEL"] = model
            _write_inference_env(state_dir, values)
            return
        values = {"DIYKEY_MODELD_MODE": "auto", "DIYKEY_MODELD_URL": found}
        if token:
            values["DIYKEY_MODELD_TOKEN"] = token
    elif mode != "local":
        raise InstanceError("--inference must be local, auto or remote=URL")
    if model and not _env_has(os.path.join(state_dir, "diykey.env"), "DIYKEY_RAM_MODEL") \
            and not _env_has(os.path.join(state_dir, "inference.env"), "DIYKEY_RAM_MODEL"):
        values["DIYKEY_RAM_MODEL"] = model
    _write_inference_env(state_dir, values)


def create_instance(name, parent_iface=None, ip=None, netmask=None, gateway=None,
                    mac=None, device_id=None, state_dir=None,
                    inference="local", inference_model=None):
    if not NAME_RE.match(name):
        raise InstanceError(
            "name must be 1-12 characters, letters/digits/-/_ only (kept short: "
            "it becomes part of a Linux interface name, 15-char hard limit)")
    reg = _load_registry()
    if name in reg:
        raise InstanceError(f"instance {name!r} already exists")

    cfg = config.load_config()
    parent_iface = parent_iface or config.resolve_parent_iface(cfg)
    if not _iface_exists(parent_iface):
        raise InstanceError(
            f"parent interface {parent_iface!r} does not exist -- pass --parent-iface or "
            f"set [network] parent_iface/[network] iface in diykey.cfg")

    # An already-adopted device must keep its MAC/device-id/state dir: passing
    # all three migrates the existing identity instead of minting a new one.
    if mac:
        mac_clean = mac.replace(":", "").replace("-", "").upper()
        if not re.fullmatch(r"[0-9A-F]{12}", mac_clean):
            raise InstanceError(f"invalid MAC {mac!r}")
    else:
        mac_clean = _random_mac()
    if device_id is not None and not str(device_id).strip():
        raise InstanceError("--device-id must not be empty")

    iface = f"dk-{name}"[:15]
    state_dir = os.path.abspath(state_dir) if state_dir else os.path.join(INSTANCES_DIR, name)
    # It holds the adopt token, the device key and API keys in diykey.env.
    os.makedirs(state_dir, mode=0o700, exist_ok=True)
    os.chmod(state_dir, 0o700)
    _configure_inference(state_dir, inference, inference_model)

    netmode = "dhcp"
    if ip or (str(cfg["mode"]).lower() == "static" and cfg.get("ip")):
        netmode = "static"
        ip = ip or cfg["ip"]
        netmask = netmask or cfg.get("netmask") or "255.255.255.0"
        gateway = gateway or cfg.get("gateway") or ""

    entry = {
        "name": name,
        "mode": "macvlan",
        "iface": iface,
        "parent_iface": parent_iface,
        "mac": mac_clean,
        "device_id": str(device_id) if device_id else str(uuid.uuid4()),
        "hostname": f"{cfg['hostname']}-{name}",
        "state_dir": state_dir,
        "python": sys.executable,
        "netmode": netmode,
        "ip": ip or "",
        "netmask": netmask or "",
        "gateway": gateway or "",
        "created": time.time(),
    }
    entry["mac_display"] = _mac_with_colons(entry["mac"])

    reg[name] = entry
    _save_registry(reg)
    try:
        _write_and_start_unit(entry)
    except Exception:
        del reg[name]
        _save_registry(reg)
        raise

    # A failed DHCP lease isn't a systemd failure (dhclient exits 0 on timeout),
    # so poll for an address to surface a useful error.
    deadline = time.time() + DHCP_TIMEOUT_S
    ip_addr = None
    while time.time() < deadline:
        ip_addr = _get_ip_on_iface(iface)
        if ip_addr:
            break
        time.sleep(0.5)
    if not ip_addr:
        if netmode == "static":
            detail = f"static IP {entry['ip']} did not appear on {iface}"
        else:
            detail = f"no DHCP lease appeared on {iface} -- check the LAN's DHCP server"
        raise InstanceError(
            f"instance created and started, but {detail} within "
            f"{DHCP_TIMEOUT_S}s; instance is left running, tear it down if you want to retry")

    return {**entry, "name": name, "running": True, "ip": ip_addr}


def destroy_instance(name, keep_state=False):
    reg = _load_registry()
    entry = reg.get(name)
    if not entry:
        raise InstanceError(f"no such instance {name!r}")
    if entry["mode"] == "physical":
        raise InstanceError(
            f"{name!r} is bound to a physical interface ({entry['iface']}) -- refusing to "
            "auto-tear-down its network config to avoid taking down the box's real "
            "connectivity; stop it manually with systemctl if you really mean to")

    _systemctl("disable", "--now", _unit_name(name))
    try:
        os.remove(_unit_path(name))
    except OSError:
        pass
    _systemctl("daemon-reload")

    # Destroy is a real teardown: delete only state dirs this manager owns, never an
    # external --state-dir (a standalone key's folder must survive).
    state_dir = entry.get("state_dir")
    if state_dir and not keep_state:
        owned_root = os.path.abspath(INSTANCES_DIR) + os.sep
        if os.path.abspath(state_dir).startswith(owned_root):
            shutil.rmtree(state_dir, ignore_errors=True)
        else:
            print(f"kept external state dir {state_dir} (not under {INSTANCES_DIR})",
                  file=sys.stderr)

    del reg[name]
    _save_registry(reg)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_create = sub.add_parser("create")
    p_create.add_argument("name")
    p_create.add_argument("--parent-iface", default=None,
                          help="physical interface to build the macvlan on; defaults to "
                               "cfg [network] parent_iface, then [network] iface, then the "
                               "default-route interface")
    p_create.add_argument("--ip", default=None,
                          help="static IP for this instance (overrides cfg [network] mode/ip)")
    p_create.add_argument("--netmask", default=None)
    p_create.add_argument("--gateway", default=None)
    p_create.add_argument("--mac", default=None,
                          help="reuse an existing identity's MAC (e.g. migrating an already-"
                               "adopted device); default is a fresh Ubiquiti-OUI MAC")
    p_create.add_argument("--device-id", default=None,
                          help="reuse an existing identity's device-id (default: fresh UUID)")
    p_create.add_argument("--state-dir", default=None,
                          help="existing adopt_state.json/server.crt/server.key directory to "
                               "keep (default: /var/lib/diy-key/<name>/)")
    p_create.add_argument("--inference", default="local",
                          help="local (default), auto, or remote=http://host:8090")
    p_create.add_argument("--inference-model", default=None,
                          help="detector model passed to a new diy-inference install")

    p_destroy = sub.add_parser("destroy")
    p_destroy.add_argument("name")
    p_destroy.add_argument("--keep-state", action="store_true",
                           help="remove the unit and registry entry but keep the instance state")

    p_refresh = sub.add_parser("refresh",
                               help="rewrite an existing instance's unit (current paths) and "
                                    "restart it, preserving its identity and interpreter")
    p_refresh.add_argument("name")
    p_refresh.add_argument("--python", default=None,
                           help="interpreter for the unit (default: the one it already runs, "
                                "else the one running this command)")

    sub.add_parser("list")

    args = ap.parse_args()

    if os.geteuid() != 0 and args.cmd in ("create", "destroy", "refresh"):
        sys.exit(f"{args.cmd} needs root (creates/deletes network interfaces and systemd units)")

    try:
        if args.cmd == "create":
            entry = create_instance(args.name, args.parent_iface,
                                    ip=args.ip, netmask=args.netmask, gateway=args.gateway,
                                    mac=args.mac, device_id=args.device_id,
                                    state_dir=args.state_dir,
                                    inference=args.inference,
                                    inference_model=args.inference_model)
            print(json.dumps(entry, indent=2))
        elif args.cmd == "destroy":
            destroy_instance(args.name, keep_state=args.keep_state)
            print(f"destroyed {args.name!r}")
        elif args.cmd == "refresh":
            entry = refresh_instance(args.name, python=args.python)
            print(json.dumps(entry, indent=2))
        elif args.cmd == "list":
            print(json.dumps(list_instances(), indent=2))
    except InstanceError as e:
        sys.exit(f"error: {e}")
    except PermissionError as e:
        # The registry and state folders are root's (0600/0700).
        sys.exit(f"error: no permission to read or write {e.filename or INSTANCES_DIR}; "
                 f"run it with sudo")



# What the web console needs to know about the unit it runs under.
_SERVICE_UNITS = {"database": "postgresql.service"}


def _read_cgroup_unit():
    try:
        with open("/proc/self/cgroup", encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return ""
    match = re.search(r"/([^/]+\.service)(?:\n|$)", text)
    return match.group(1) if match else ""


def _looks_like_diykey(unit):
    unit = (unit or "").lower()
    return "diy-key" in unit or "diykey" in unit


def _detected_unit(state_dir, environ, kind):
    if kind != "systemd":
        return ""
    explicit = (environ.get("DIYKEY_UNIT") or "").strip()
    if explicit:
        return explicit
    unit = _read_cgroup_unit()
    if _looks_like_diykey(unit):
        return unit
    path = targets._state_dir(state_dir)
    if os.path.dirname(path) == INSTANCES_DIR or os.path.basename(os.path.dirname(path)) == "instances":
        return _unit_name(os.path.basename(path))
    return ""


def _service_unit_state(unit):
    if not unit or not targets._which("systemctl"):
        return ""
    try:
        out = subprocess.run(["systemctl", "is-active", unit], capture_output=True,
                             text=True, timeout=4)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


if __name__ == "__main__":
    main()
