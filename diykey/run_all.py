#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Run every AI Key stage as one supervised process group.

All listeners are on unprivileged ports (>1024); root is needed for interface
scoping/macvlan (SO_BINDTODEVICE, dhclient), not for the ports themselves.
Settings come from diykey.cfg; identity and state paths are resolved once here
and passed to every stage so they cannot disagree.

Usage:
  sudo python3 run_all.py --iface eth0
  sudo python3 run_all.py --state-dir instances/main --mac <mac>
"""
import argparse
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# Installed units and Docker's CMD run this file by path, so the package's parent goes on the path
# here, and every child gets it through PYTHONPATH.
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from diykey.core import config, fw_release  # noqa: E402


def _reload_settings():
    """In a container, take the console's settings from the mounted diykey.env on every start."""
    from diykey.targets import envfile
    from diykey import targets
    path = targets.docker.mounted_env_file(os.environ)
    if not path:
        return
    changes = envfile.container_changes(os.environ, path)
    for key, value in changes.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    if changes:
        print(f"Settings from {path}: {', '.join(sorted(changes))}")


def _stop_all(procs):
    """Terminate the whole stage group, then kill anything that ignored TERM."""
    for p in procs:
        if p.poll() is None:
            p.terminate()
    deadline = time.monotonic() + 5
    for p in procs:
        try:
            p.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            p.kill()
    # Reap the killed ones too, so no zombie is left behind on shutdown.
    for p in procs:
        try:
            p.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass


def main():
    started_with = dict(os.environ)
    _reload_settings()
    # The web UI signals this process to restart the key; a child that finds another parent
    # (a stage run by hand) must not.
    os.environ["DIYKEY_SUPERVISOR_PID"] = str(os.getpid())
    cfg = config.load_config_and_logging(sys.argv[1:])
    ap = argparse.ArgumentParser(description=__doc__)
    config.add_common_flags(ap)
    ap.add_argument("--iface", default=None,
                    help="interface to bind/derive identity from; defaults to cfg "
                         "[network] iface, else the default-route interface")
    ap.add_argument("--bind-ip", default="0.0.0.0",
                    help="address for the TCP listeners; defaults to --iface's own IP so "
                         "several instances can share a box")
    ap.add_argument("--mac", default=None,
                    help="defaults to a real Ubiquiti OUI (FC:EC:DA) + the interface's "
                         "own last 3 octets")
    ap.add_argument("--hostname", default=cfg["hostname"])
    ap.add_argument("--fallback-host-port", default=None,
                    help="console host:port for a tokenless reconnect; defaults to "
                         "[console] host/port from diykey.cfg")
    ap.add_argument("--state-dir", default=None,
                    help="adopt_state.json/server.crt/server.key directory; defaults to "
                         "/var/lib/diy-key/default (root) or ~/.diy-key/default/state, and an "
                         "older one inside the checkout is moved there once")
    ap.add_argument("--device-id", default=cfg["device_id"])
    # Accepted so systemd units and plists that still pass --guid keep starting; unused.
    ap.add_argument("--guid", help=argparse.SUPPRESS)
    # Accepted so the Docker image and older units that pass it keep starting; there is no
    # gRPC stub any more (Protect serves ProtectAPI itself and never calls a device's).
    ap.add_argument("--skip-grpc", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if os.geteuid() != 0 and sys.platform != "darwin":
        sys.exit("run_all.py needs root (interface scoping/macvlan; ports are unprivileged)")

    args.iface = config.resolve_iface(args.iface, cfg)
    print(f"Using interface {args.iface}")

    if args.mac is None:
        args.mac = config.resolve_mac(args.iface, None, cfg)
        print(f"No --mac given; using MAC {args.mac}")

    # Bind each listener to the interface's own IP so a second instance's ports
    # stay free. macOS without root can only bind the wildcard address.
    if args.bind_ip == "0.0.0.0" and not (
            sys.platform == "darwin" and os.geteuid() != 0):
        resolved = config.resolve_ip(args.iface, cfg)
        if resolved and resolved != "0.0.0.0":
            args.bind_ip = resolved
            print(f"No --bind-ip given; using {args.iface}'s own IP {resolved}")
        else:
            print(f"WARNING: could not resolve {args.iface}'s IP, binding 0.0.0.0 -- "
                  f"this instance will collide with any other instance's ports")

    from diykey.core import state
    args.state_dir = config.resolve_state_dir(state.settle(args.state_dir))
    print(f"Using state dir {args.state_dir}")

    # Stages read the pin live, so discovery must not advertise the default first.
    fw_release.settle_fw_version(cfg, args.state_dir, args.config)

    fallback = args.fallback_host_port
    if not fallback and cfg.get("host"):
        fallback = f"{cfg['host']}:{cfg.get('port') or '7442'}"

    common = []
    if args.config:
        common += ["--config", args.config]
    if args.debug:
        common += ["--debug"]

    child_env = dict(os.environ)
    child_env["PYTHONPATH"] = os.pathsep.join(
        p for p in (REPO, os.environ.get("PYTHONPATH", "")) if p)
    modeld_mode = (os.environ.get("DIYKEY_MODELD_MODE") or "auto").strip().lower()
    # macOS has no /run, so there the socket is only served when DIYKEY_MODELD_SOCKET names one.
    if (modeld_mode in ("auto", "local") and os.environ.get("DIYKEY_MODELD", "1") != "0"
            and os.path.isdir("/run")):
        child_env.setdefault("DIYKEY_MODELD_SOCKET", "/run/diy-modeld.sock")

    def stage(module, *extra):
        return [sys.executable, "-m", module, *extra, *common]

    identity = ["--iface", args.iface, "--bind-ip", args.bind_ip, "--mac", args.mac,
                "--state-dir", args.state_dir]

    beacon_args = stage("diykey.protocol.discovery", *identity, "--hostname", args.hostname,
                        "--device-id", args.device_id)
    http_args = stage("diykey.protocol.adopt_http", *identity, "--hostname", args.hostname,
                      "--device-id", args.device_id)
    wss_args = stage("diykey.protocol.ucp4.client", *identity,
                     "--device-id", args.device_id)
    if fallback:
        wss_args += ["--fallback-host-port", fallback]

    procs = [
        subprocess.Popen(beacon_args, env=child_env),
        subprocess.Popen(http_args, env=child_env),
        subprocess.Popen(wss_args, env=child_env),
    ]

    # The reporter and the web UI are optional: their exit is logged and the
    # emulated device keeps running, so an orchestrator problem never takes it down.
    optional = []
    if os.environ.get("DIYKEY_ORCHESTRATOR", "1") != "0":
        optional.append(subprocess.Popen(stage(
            "diykey.orchestrator.reporter",
            "--state-dir", args.state_dir,
            "--bind-ip", args.bind_ip,
            "--hostname", args.hostname,
            "--device-id", args.device_id), env=child_env))
    else:
        print("Orchestrator reporter disabled (DIYKEY_ORCHESTRATOR=0)")

    if os.environ.get("DIYKEY_WEBUI", "1") != "0":
        optional.append(subprocess.Popen(stage(
            "diykey.webui.server",
            "--state-dir", args.state_dir,
            "--hostname", args.hostname,
            "--device-id", args.device_id), env=child_env))
    else:
        print("Web UI disabled (DIYKEY_WEBUI=0)")

    # A checkout can run the converter itself, in its own venv with torch and
    # RKNN Toolkit2. Docker uses the separate converter service and leaves this unset.
    converter_python = (os.environ.get("DIYKEY_CONVERT_PYTHON") or "").strip()
    run_job = os.path.join(REPO, "tools", "model_export", "run_job.py")
    if converter_python and os.path.exists(converter_python) and os.path.exists(run_job):
        child_env.setdefault("DIYKEY_CONVERT_JOBS",
                             os.path.join(args.state_dir, "convert-jobs"))
        child_env.setdefault("DIYKEY_MODEL_LIBRARY",
                             os.path.join(args.state_dir, "models"))
        optional.append(subprocess.Popen([converter_python, "-u", run_job], env=child_env))
        print(f"Converter started with {converter_python}")
    elif converter_python:
        print(f"Converter disabled: {converter_python} or {run_job} is missing")

    print(f"Started {len(procs) + len(optional)} components. Ctrl-C to stop all.")

    def _on_term(*_):
        raise KeyboardInterrupt

    restart = []
    signal.signal(signal.SIGHUP, lambda *_: restart.append(True))
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    try:
        while True:
            if restart:
                print("Restarting every component with the saved settings")
                _stop_all(procs + optional)
                sys.stdout.flush()
                # Same process, so this works whatever the container's restart policy is.
                os.execve(sys.executable, [sys.executable, os.path.abspath(__file__),
                                           *sys.argv[1:]], started_with)
            for p in procs:
                rc = p.poll()
                if rc is not None:
                    print(f"Component {p.pid} exited rc={rc}; stopping the rest")
                    _stop_all(procs + optional)
                    return 1
            for p in list(optional):
                rc = p.poll()
                if rc is not None:
                    print(f"Optional component {p.pid} exited rc={rc}; continuing")
                    optional.remove(p)
            time.sleep(1)
    except KeyboardInterrupt:
        _stop_all(procs + optional)
        return 0


if __name__ == "__main__":
    sys.exit(main())
