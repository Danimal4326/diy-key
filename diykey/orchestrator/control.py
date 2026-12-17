# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Execute orchestrator commands for diy-key and post the result.

host.reboot, settings.get, settings.set, settings.restart and settings.set_interval
are the supported actions. A command is marked seen, and that is written to
<state-dir>/orchestrator-commands.json, before the action is scheduled. A
redelivery after the lease (also one after the restart or reboot itself, when
the result post failed) posts the same terminal result and does not repeat the
action.
"""
import json
import logging
import os
import random
import subprocess


from diykey.orchestrator import client
from diykey.core import env_schema
from diykey.core import features
from diykey.core import env_reference
from diykey.targets import envfile
from diykey import targets
from diykey.core import config

log = logging.getLogger("diykey.orchestrator")

CAPABILITIES = ["host.reboot", "settings.get", "settings.set", "settings.restart",
                "settings.set_interval"]


def _jitter(seconds):
    return max(1.0, seconds * random.uniform(0.8, 1.2))


def system_reboot():
    subprocess.run(["shutdown", "-r", "now"], check=False)


SEEN_FILE = "orchestrator-commands.json"
SEEN_MAX = 200


def _failed(error):
    return "failed", None, error, None


def _without_blank_secrets(values):
    """A blank secret means keep the stored value, matching the local console."""
    return {
        key: value for key, value in values.items()
        if not (env_schema.SETTINGS.get(key, {}).get("secret") and str(value) == "")
    }


def _model_choices(state_dir, target, modules):
    """Attach the installed library entries as choices on model settings."""
    try:
        from diykey.library import model_kinds, store
        listing = store.listing(
            state_dir, target["env_file"], os.environ,
            docker=target.get("kind") == "docker", with_servers=False)
    except Exception as e:  # noqa: BLE001 - the rest of the settings still load
        log.warning("control: model library unavailable: %s", e)
        return
    items = listing.get("items", []) if isinstance(listing, dict) else []
    choices = {}
    for key, kind in model_kinds.SETTING_KINDS.items():
        options = []
        for item in items:
            if item.get("kind") != kind:
                continue
            value = item.get("entry") or item.get("path")
            if value and str(value) not in options:
                options.append(str(value))
        if options:
            choices[key] = options
    for module in modules:
        for setting in module.get("settings", []):
            options = choices.get(setting.get("key"))
            if not options:
                continue
            current = str(setting.get("value") or "")
            if current and current not in options:
                options = [current] + options
            if (not current or setting.get("key") in ("DIYKEY_LPR_OCR_MODEL",
                                                       "DIYKEY_LPR_DETECTOR_MODEL")) \
                    and "" not in options:
                options = [""] + options
            setting["kind"] = "select"
            setting["choices"] = options
        enable = module.get("enable") or {}
        options = choices.get(enable.get("key"))
        if options:
            current = str(enable.get("value") or "")
            if current and current not in options:
                options = [current] + options
            elif not current and "" not in options:
                options = [""] + options
            enable["choices"] = options
        for setting in module.get("settings", []):
            if setting.get("key") != "DIYKEY_LPR_DETECTOR_MODEL":
                continue
            cache = os.path.join(os.path.expanduser("~"), ".cache", "open-image-models")
            try:
                names = sorted(n for n in os.listdir(cache)
                               if os.path.isdir(os.path.join(cache, n)))
            except OSError:
                names = []
            current = str(setting.get("value") or "")
            if current and current not in names:
                names = [current] + names
            if "" not in names:
                names = [""] + names
            setting["kind"] = "select"
            setting["choices"] = names


def _settings_snapshot(state_dir):
    """The catalog and current values the local console shows, in one payload."""
    target = targets.detect(state_dir)
    file_values, error = envfile.read(target["env_file"])
    values = {
        key: (file_values[key] if key in file_values else os.environ.get(key, ""))
        for key in env_schema.SETTINGS
    }
    system = []
    for spec in env_schema.SYSTEM:
        raw = values.get(spec["key"], "")
        if spec["kind"] == "bool":
            present = env_schema.as_bool(raw, bool(spec["default"]))
        else:
            present = bool(str(raw or "").strip())
        system.append({
            **spec,
            "local_only": spec["key"] in env_reference.LOCAL_ONLY,
            "value": "" if spec["secret"] else str(raw or ""),
            "set": present,
            "from_file": spec["key"] in file_values,
            "from_env": spec["key"] not in file_values
                        and bool(os.environ.get(spec["key"], "").strip()),
        })
    pending = sorted(
        key for key, value in file_values.items()
        if key in env_schema.SETTINGS and str(value) != str(os.environ.get(key, ""))
    )
    target["error"] = error
    target["pending"] = len(pending)
    target["pending_keys"] = pending[:40]
    modules = features.describe_modules(values)
    _model_choices(state_dir, target, modules)
    for module in modules:
        if module.get("enable", {}).get("key"):
            module["enable"]["local_only"] = (
                module["enable"]["key"] in env_reference.LOCAL_ONLY)
        for setting in module.get("settings", []):
            setting["local_only"] = setting.get("key") in env_reference.LOCAL_ONLY
    return {
        "modules": modules,
        "system": system,
        "target": target,
        "pending": len(pending),
        "pending_keys": pending[:40],
    }


class Runner:
    """Dispatch one command at a time; injectable reboot and post for tests.

    With a state_dir the seen command IDs and their terminal state survive a
    restart or reboot (the last SEEN_MAX of them); without one they live in
    memory only.
    """

    def __init__(self, state_dir=None, reboot=None):
        self.reboot = reboot or system_reboot
        self.path = os.path.join(state_dir, SEEN_FILE) if state_dir else None
        self.state_dir = state_dir
        self.load_error = ""
        self.seen = self._load()

    def _load(self):
        if not self.path:
            return {}
        try:
            with open(self.path) as f:
                data = json.load(f)
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            self.load_error = str(e)
            log.warning("control: seen-command file unreadable: %s", e)
            return {}
        seen = data.get("seen") if isinstance(data, dict) else None
        if not isinstance(seen, dict):
            self.load_error = "seen-command file has no seen map"
            log.warning("control: %s", self.load_error)
            return {}
        # Older files store a plain state string; newer settings entries are
        # objects with the terminal status and error.
        return {
            str(k): (v if isinstance(v, dict) else str(v))
            for k, v in seen.items()
        }

    def _mark(self, cid, state):
        updated = dict(self.seen)
        updated.pop(cid, None)
        updated[cid] = state
        while len(updated) > SEEN_MAX:
            updated.pop(next(iter(updated)))
        if self.path:
            try:
                config.atomic_write_json(self.path, {"seen": updated})
            except OSError as e:
                log.error("control: cannot persist seen commands: %s", e)
                raise
        self.seen = updated

    def handle(self, command, post):
        if not isinstance(command, dict):
            log.warning("control: command is not an object; ignoring")
            return
        cid = str(command.get("id") or "")
        action = command.get("action")
        if not cid:
            log.warning("control: command without an id; ignoring")
            return
        if self.load_error:
            try:
                post(cid, "failed", None, f"state_unreadable: {self.load_error}")
            except Exception as e:  # noqa: BLE001
                log.warning("control: failure result for %s failed: %s", cid, e)
            return
        state = self.seen.get(cid)
        if isinstance(state, dict):
            if state.get("state") == "running":
                post(cid, "failed", None,
                     "result_unknown: command was started before the agent restarted")
            else:
                post(cid, state.get("status") or "succeeded", None,
                     state.get("error") or "")
            return
        if state == "scheduled":
            try:
                post(cid, "succeeded", {"reboot_scheduled": True, "duplicate": True})
            except Exception as e:  # noqa: BLE001 - the command is already applied
                log.warning("control: duplicate result for %s failed: %s", cid, e)
            return
        if state == "rejected" or action not in (
                "host.reboot", "settings.get", "settings.set", "settings.restart",
                "settings.set_interval"):
            if state is None:
                try:
                    self._mark(cid, "rejected")
                except OSError as e:
                    log.warning("control: cannot persist rejection for %s: %s", cid, e)
            try:
                post(cid, "failed", None, f"unsupported_action: {action}")
            except Exception as e:  # noqa: BLE001
                log.warning("control: failure result for %s failed: %s", cid, e)
            return

        if action != "host.reboot":
            self._handle_settings(cid, action, command.get("params") or {}, post)
            return

        try:
            self._mark(cid, "scheduled")
        except OSError as e:
            # Without a durable record a redelivery after the reboot would reboot again.
            try:
                post(cid, "failed", None, f"state_not_writable: {e}")
            except Exception as pe:  # noqa: BLE001
                log.warning("control: failure result for %s failed: %s", cid, pe)
            return
        try:
            post(cid, "succeeded", {"reboot_scheduled": True})
        except Exception as e:  # noqa: BLE001 - the reboot still needs to happen
            log.warning("control: result for %s failed: %s", cid, e)
        try:
            self.reboot()
        except Exception as e:  # noqa: BLE001
            log.error("control: reboot failed: %s", e)

    def _handle_settings(self, cid, action, params, post):
        if not isinstance(params, dict):
            params = {}
        try:
            self._mark(cid, {"state": "running"})
        except OSError as e:
            try:
                post(cid, "failed", None, f"state_not_writable: {e}")
            except Exception as pe:  # noqa: BLE001
                log.warning("control: failure result for %s failed: %s", cid, pe)
            return
        try:
            status, result, error, after = self._dispatch_settings(action, params)
        except Exception as e:  # noqa: BLE001 - answer the command instead of looping
            log.error("control: settings command %s raised: %s", cid, e)
            status, result, error, after = _failed(f"internal error: {e}")
        try:
            # Store the terminal state, not the snapshot: the result can be
            # large and the orchestrator already holds the original post.
            self._mark(cid, {"state": "done", "status": status, "error": error})
        except OSError as e:
            log.warning("control: cannot persist the outcome of %s: %s", cid, e)
        try:
            post(cid, status, result, error)
        except Exception as e:  # noqa: BLE001 - the action may still need to run
            log.warning("control: result post for %s failed: %s", cid, e)
        if after is not None:
            try:
                after()
            except Exception as e:  # noqa: BLE001 - the result is already recorded
                log.error("control: deferred action for %s failed: %s", cid, e)

    def _dispatch_settings(self, action, params):
        if not self.state_dir:
            return _failed("no_state_dir: this agent has no writable state directory")
        if action == "settings.get":
            return "succeeded", {"settings": _settings_snapshot(self.state_dir)}, "", None
        if action == "settings.set_interval":
            raw = params.get("seconds")
            if isinstance(raw, bool):
                return _failed("seconds must be an integer")
            try:
                seconds = float(raw)
            except (TypeError, ValueError):
                return _failed("seconds must be an integer")
            if not seconds.is_integer() or not 1 <= int(seconds) <= 86400:
                return _failed("seconds must be between 1 and 86400")
            from diykey.orchestrator import settings
            if not os.path.exists(settings.settings_path(self.state_dir)):
                return _failed("no saved reporter configuration")
            current, err = settings.load(self.state_dir)
            if err or not current:
                return _failed(err or "no saved reporter configuration")
            cfg, err = settings.save(
                self.state_dir, endpoint=current["endpoint"],
                report_key=current["report_key"], control_key=current["control_key"],
                interval=int(seconds), ca=current["ca"],
                command_wait=current.get("command_wait"))
            if err:
                return _failed(err)
            return "succeeded", {"interval": cfg["interval"]}, "", None
        target = targets.detect(self.state_dir)
        if action == "settings.restart":
            return "succeeded", {"restart_requested": True}, "", (
                lambda: targets.restart(self.state_dir))
        raw = params.get("values")
        if isinstance(raw, str):
            try:
                values = json.loads(raw)
            except ValueError:
                return _failed("values must be a JSON object")
        elif isinstance(raw, dict):
            values = raw
        else:
            return _failed("values must be a JSON object")
        if not isinstance(values, dict):
            return _failed("values must be a JSON object")
        values = _without_blank_secrets(values)
        # These decide where pictures and audio go; only someone at the key may change them, so
        # the control key can't send camera pictures past the per-camera consent.
        blocked = sorted(set(values) & env_reference.LOCAL_ONLY)
        if blocked:
            return _failed("local_only: change these on the key's own web console: " + ", ".join(blocked))
        if not target["env_writable"]:
            return _failed(target["note"])
        try:
            # As the local console does: in Docker a cleared key must not come back from
            # the container's environment.
            changed, backup = envfile.write(target["env_file"], values,
                                            mark_cleared=target["kind"] == "docker")
        except envfile.EnvError as e:
            return _failed(str(e))
        except OSError as e:
            return _failed(f"cannot write the settings file: {e}")
        restart = bool(params.get("restart"))
        after = None
        if restart and changed:
            after = lambda: targets.restart(self.state_dir)
        result = {"changed": changed, "backup": backup,
                  "restart_requested": bool(restart and changed)}
        try:
            result["settings"] = _settings_snapshot(self.state_dir)
        except Exception as e:  # noqa: BLE001 - the write already succeeded
            log.warning("control: cannot build the settings snapshot: %s", e)
        return "succeeded", result, "", after


def run_loop(load_config, runner, stop, interval=5,
             timeout=client.DEFAULT_TIMEOUT, urlopen=None):
    """Poll until stop is set, reloading settings each cycle.

    load_config returns (config, error). A missing control key idles the loop;
    a malformed saved config logs its error until it is fixed in the web UI.
    """
    urlopen = urlopen or client.open_no_redirect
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
            wait_seconds = client.command_wait_seconds(cfg.get("command_wait"))
        except ValueError as e:
            log.warning("control: %s", e)
            stop.wait(interval)
            continue
        poll_url = cfg["commands_url"]
        poll_url += ("&" if "?" in poll_url else "?") + f"wait={wait_seconds}s"
        try:
            command = client.get_command(poll_url, cfg["control_key"],
                                         ca_file=cfg.get("ca"),
                                         timeout=max(timeout, wait_seconds + 5),
                                         urlopen=urlopen)
        except client.Unauthorized:
            log.warning("control: unauthorized; check the control key")
            stop.wait(300)
            continue
        except client.RateLimited as e:
            stop.wait(e.retry_after or interval)
            continue
        except Exception as e:  # noqa: BLE001 - network/TLS errors
            log.warning("control: poll: %s", e)
            stop.wait(_jitter(backoff))
            backoff = min(backoff * 2, 60)
            continue

        backoff = interval
        if command is None:
            continue
        try:
            runner.handle(command, post)
        except Exception:  # noqa: BLE001 - one bad command must not end the control loop
            log.exception("control: command handling failed")
