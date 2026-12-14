# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for targets/systemd.py (no systemd, no network)."""
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock


from diykey.core import state
from diykey.targets import systemd


def entry(**over):
    e = {
        "name": "main",
        "mode": "macvlan",
        "iface": "dk-main",
        "parent_iface": "enP3p49s0",
        "mac": "FCECDA000001",
        "mac_display": "FC:EC:DA:00:00:01",
        "device_id": "11111111-2222-3333-4444-555555555555",
        "hostname": "diy-key-main",
        "state_dir": "/srv/diy-key/instances/main",
        "netmode": "dhcp",
        "ip": "",
        "netmask": "",
        "gateway": "",
    }
    e.update(over)
    return e


class TestNames(unittest.TestCase):
    def test_unit_name(self):
        self.assertEqual(systemd._unit_name("main"),
                         "diy-key-instance-main.service")

    def test_mac_helpers(self):
        self.assertEqual(systemd._mac_with_colons("FCECDA000001"),
                         "FC:EC:DA:00:00:01")
        mac = systemd._random_mac()
        self.assertEqual(len(mac), 12)
        self.assertTrue(mac.startswith("FCECDA"))
        int(mac, 16)

    def test_state_dir_is_out_of_the_checkout(self):
        self.assertEqual(systemd.INSTANCES_DIR, "/var/lib/diy-key")


class TestBuildUnit(unittest.TestCase):
    def test_dhcp_macvlan_unit(self):
        unit = systemd._build_unit(entry())
        self.assertIn("[Unit]", unit)
        self.assertIn("Description=AI Key emulator instance 'main' (macvlan)", unit)
        self.assertIn("WorkingDirectory=" + systemd.PROJECT_DIR, unit)
        self.assertIn("ip link add link enP3p49s0 name dk-main "
                      "address FC:EC:DA:00:00:01 type macvlan mode bridge", unit)
        self.assertIn("dhclient -1", unit)
        self.assertIn("-cf /srv/diy-key/instances/main/dhclient.conf", unit)
        self.assertNotIn("--guid", unit)
        self.assertIn("--state-dir /srv/diy-key/instances/main", unit)
        self.assertIn("--mac FCECDA000001", unit)
        self.assertIn("--device-id 11111111-2222-3333-4444-555555555555", unit)
        self.assertIn("EnvironmentFile=-/srv/diy-key/instances/main/diykey.env", unit)
        self.assertIn("After=network-online.target postgresql.service", unit)
        self.assertIn("Restart=on-failure", unit)
        self.assertIn("RestartSec=5", unit)
        self.assertIn("KillMode=control-group", unit)
        self.assertIn("WantedBy=multi-user.target", unit)

    def test_old_entry_guid_is_not_passed_or_dropped(self):
        # Protect resolves the guid itself; an old registry entry's guid stays as it was.
        e = entry(guid="00000000-0000-4000-8000-000000000002")
        unit = systemd._build_unit(e)
        self.assertNotIn("--guid", unit)
        self.assertNotIn(e["guid"], unit)
        self.assertEqual(e["guid"], "00000000-0000-4000-8000-000000000002")

    def test_entry_without_guid_gets_none(self):
        e = entry()
        systemd._build_unit(e)
        self.assertNotIn("guid", e)

    def test_static_unit_uses_prefix(self):
        unit = systemd._build_unit(entry(
            netmode="static", ip="192.0.2.50", netmask="255.255.255.0"))
        self.assertIn("ip addr add 192.0.2.50/24 dev dk-main", unit)
        self.assertNotIn("dhclient", unit)

    def test_static_with_gateway(self):
        unit = systemd._build_unit(entry(
            netmode="static", ip="192.0.2.50", netmask="255.255.0.0",
            gateway="192.0.2.1"))
        self.assertIn("ip addr add 192.0.2.50/16 dev dk-main", unit)
        self.assertIn("ip route add default via 192.0.2.1 dev dk-main", unit)

    def test_paths_with_spaces_are_quoted(self):
        unit = systemd._build_unit(entry(state_dir="/srv/with space/x"))
        self.assertIn("'/srv/with space/x'", unit)

    def test_prepare_state_writes_dhclient_conf(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        systemd._prepare_state(entry(state_dir=d))
        with open(os.path.join(d, "dhclient.conf")) as f:
            self.assertEqual(f.read(), 'send host-name "diy-key-main";\n')

    def test_prepare_state_skips_static(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        systemd._prepare_state(entry(state_dir=d, netmode="static"))
        self.assertFalse(os.path.exists(os.path.join(d, "dhclient.conf")))


class TestRegistry(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)
        self._orig_dir = systemd.INSTANCES_DIR
        self._orig_reg = systemd.REGISTRY_PATH
        systemd.INSTANCES_DIR = self.d
        systemd.REGISTRY_PATH = os.path.join(self.d, "registry.json")
        self.addCleanup(self._restore)

    def _restore(self):
        systemd.INSTANCES_DIR = self._orig_dir
        systemd.REGISTRY_PATH = self._orig_reg

    def test_roundtrip(self):
        reg = {"main": entry()}
        systemd._save_registry(reg)
        self.assertEqual(systemd._load_registry(), reg)
        with open(systemd.REGISTRY_PATH) as f:
            self.assertEqual(json.load(f)["main"]["iface"], "dk-main")

    def test_missing_registry_is_empty(self):
        self.assertEqual(systemd._load_registry(), {})

    def test_corrupt_registry_fails_loudly(self):
        with open(systemd.REGISTRY_PATH, "w") as f:
            f.write("{oops")
        with self.assertRaises(RuntimeError):
            systemd._load_registry()


class TestGuards(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)
        self._orig_dir = systemd.INSTANCES_DIR
        self._orig_reg = systemd.REGISTRY_PATH
        systemd.INSTANCES_DIR = os.path.join(self.d, "instances")
        systemd.REGISTRY_PATH = os.path.join(self.d, "registry.json")
        self.addCleanup(self._restore)

    def _restore(self):
        systemd.INSTANCES_DIR = self._orig_dir
        systemd.REGISTRY_PATH = self._orig_reg

    def test_bad_name_rejected_before_any_side_effect(self):
        with self.assertRaises(systemd.InstanceError):
            systemd.create_instance("this-name-is-way-too-long")
        with self.assertRaises(systemd.InstanceError):
            systemd.create_instance("bad name")

    def test_destroy_unknown(self):
        with self.assertRaises(systemd.InstanceError):
            systemd.destroy_instance("nope")

    def test_destroy_physical_refused(self):
        systemd._save_registry({"phys": entry(mode="physical")})
        with self.assertRaises(systemd.InstanceError):
            systemd.destroy_instance("phys")

    def _destroy_with(self, state_dir, keep_state=False):
        os.makedirs(state_dir, exist_ok=True)
        marker = os.path.join(state_dir, "adopt_state.json")
        with open(marker, "w") as f:
            f.write("{}")
        systemd._save_registry({"main": entry(state_dir=state_dir)})
        with mock.patch.object(systemd, "_systemctl"), \
                mock.patch.object(systemd, "_unit_path",
                                  return_value=os.path.join(self.d, "unit.service")):
            systemd.destroy_instance("main", keep_state=keep_state)
        return marker

    def test_destroy_removes_owned_state(self):
        marker = self._destroy_with(os.path.join(self.d, "instances", "main"))
        self.assertFalse(os.path.exists(marker))

    def test_destroy_keeps_external_state(self):
        marker = self._destroy_with(os.path.join(self.d, "shared-state"))
        self.assertTrue(os.path.exists(marker))

    def test_destroy_keep_state_keeps_owned_state(self):
        marker = self._destroy_with(os.path.join(self.d, "instances", "main"), keep_state=True)
        self.assertTrue(os.path.exists(marker))
        self.assertNotIn("main", systemd._load_registry())

    def test_refresh_leaves_registry_guid_untouched(self):
        old = {"main": entry(guid="00000000-0000-4000-8000-000000000002", python="/opt/venv/bin/python")}
        systemd._save_registry(old)
        with mock.patch.object(systemd, "_systemctl"), \
                mock.patch.object(systemd, "_write_and_start_unit") as write:
            systemd.refresh_instance("main")
        self.assertEqual(systemd._load_registry(), old)
        self.assertNotIn("--guid", systemd._build_unit(write.call_args[0][0]))

    def _refresh_unit(self, reg_entry, unit_text=None, python=None):
        systemd._save_registry({"main": reg_entry})
        unit = os.path.join(self.d, "unit.service")
        if unit_text is not None:
            with open(unit, "w") as f:
                f.write(unit_text)
        with mock.patch.object(systemd, "_systemctl"), \
                mock.patch.object(systemd, "_unit_path", return_value=unit), \
                mock.patch.object(systemd, "_write_and_start_unit") as write:
            systemd.refresh_instance("main", python=python)
        return systemd._build_unit(write.call_args[0][0])

    def test_refresh_keeps_the_registered_interpreter(self):
        unit = self._refresh_unit(entry(python="/opt/diykey-venv/bin/python"))
        self.assertIn("ExecStart=/opt/diykey-venv/bin/python ", unit)
        self.assertNotIn(systemd.sys.executable + " ", unit.replace("/opt/diykey-venv/bin/python", ""))

    def test_refresh_reads_an_older_entry_interpreter_from_its_unit(self):
        old_unit = systemd._build_unit(entry(python="/opt/diykey venv/bin/python"))
        unit = self._refresh_unit(entry(), unit_text=old_unit)
        self.assertIn("ExecStart='/opt/diykey venv/bin/python' ", unit)
        self.assertEqual(systemd._load_registry()["main"]["python"], "/opt/diykey venv/bin/python")

    def test_refresh_takes_an_explicit_interpreter(self):
        unit = self._refresh_unit(entry(python="/opt/old/bin/python"), python="/opt/new/bin/python")
        self.assertIn("ExecStart=/opt/new/bin/python ", unit)
        self.assertEqual(systemd._load_registry()["main"]["python"], "/opt/new/bin/python")

    def test_refresh_without_any_record_uses_this_interpreter(self):
        unit = self._refresh_unit(entry())
        self.assertIn(f"ExecStart={systemd.shlex.quote(systemd.sys.executable)} ", unit)

    def test_refresh_does_not_mint_a_guid(self):
        systemd._save_registry({"main": entry()})
        with mock.patch.object(systemd, "_systemctl"), \
                mock.patch.object(systemd, "_write_and_start_unit"):
            systemd.refresh_instance("main")
        self.assertNotIn("guid", systemd._load_registry()["main"])


class TestCreateIdentity(unittest.TestCase):
    """create_instance is the migration path for an already-adopted device."""

    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)
        self._orig_dir = systemd.INSTANCES_DIR
        self._orig_reg = systemd.REGISTRY_PATH
        systemd.INSTANCES_DIR = os.path.join(self.d, "instances")
        systemd.REGISTRY_PATH = os.path.join(self.d, "registry.json")
        self.addCleanup(self._restore)
        self._patches = [
            mock.patch.object(systemd, "_iface_exists", return_value=True),
            mock.patch.object(systemd, "_write_and_start_unit"),
            mock.patch.object(systemd, "_get_ip_on_iface", return_value="192.0.2.9"),
            mock.patch.object(systemd.config, "load_config",
                              return_value=dict(systemd.config.DEFAULTS)),
        ]
        for p in self._patches:
            p.start()
            self.addCleanup(p.stop)

    def _restore(self):
        systemd.INSTANCES_DIR = self._orig_dir
        systemd.REGISTRY_PATH = self._orig_reg

    def test_reuses_supplied_identity_and_state(self):
        state = os.path.join(self.d, "kept-state")
        e = systemd.create_instance("main", parent_iface="eth0",
                                             mac="fc:ec:da:00:00:01", device_id="dev-1",
                                             state_dir=state)
        self.assertEqual(e["mac"], "FCECDA000001")
        self.assertEqual(e["mac_display"], "FC:EC:DA:00:00:01")
        self.assertEqual(e["device_id"], "dev-1")
        self.assertEqual(e["state_dir"], os.path.abspath(state))
        self.assertEqual(e["iface"], "dk-main")
        self.assertEqual(e["ip"], "192.0.2.9")

    def test_state_folder_is_private_and_interpreter_recorded(self):
        kept = os.path.join(self.d, "kept-state")
        os.makedirs(kept, mode=0o755)
        os.chmod(kept, 0o755)
        e = systemd.create_instance("main", parent_iface="eth0", state_dir=kept)
        self.assertEqual(os.stat(kept).st_mode & 0o777, 0o700)
        e2 = systemd.create_instance("two", parent_iface="eth0")
        self.assertEqual(os.stat(e2["state_dir"]).st_mode & 0o777, 0o700)
        self.assertEqual(e["python"], systemd.sys.executable)
        self.assertEqual(systemd._load_registry()["main"]["python"], systemd.sys.executable)

    def test_fresh_identity_defaults(self):
        e = systemd.create_instance("two", parent_iface="eth0")
        self.assertTrue(e["mac"].startswith(systemd.config.UBNT_OUI))
        self.assertEqual(len(e["mac"]), 12)
        self.assertEqual(len(e["device_id"]), 36)  # uuid4
        self.assertNotIn("guid", e)
        self.assertEqual(e["state_dir"],
                         os.path.join(systemd.INSTANCES_DIR, "two"))

    def test_invalid_mac_rejected(self):
        with self.assertRaises(systemd.InstanceError):
            systemd.create_instance("bad", parent_iface="eth0", mac="nope")

    def test_duplicate_rejected(self):
        systemd.create_instance("dup", parent_iface="eth0")
        with self.assertRaises(systemd.InstanceError):
            systemd.create_instance("dup", parent_iface="eth0")

    def test_inference_remote_writes_env(self):
        state = os.path.join(self.d, "remote")
        with mock.patch.object(systemd, "_inference_health", return_value=True):
            systemd._configure_inference(state, "remote=http://orch:8090", None)
        with open(os.path.join(state, "inference.env")) as f:
            env = f.read()
        self.assertIn("DIYKEY_MODELD_MODE=remote", env)
        self.assertIn("DIYKEY_MODELD_URL=http://orch:8090", env)
        self.assertEqual(os.stat(os.path.join(state, "inference.env")).st_mode & 0o777, 0o600)

    def test_inference_auto_reuses_a_daemon(self):
        state = os.path.join(self.d, "auto")
        with mock.patch.object(systemd, "_inference_health", return_value=True), \
                mock.patch.object(systemd, "_inference_token", return_value="secret"):
            systemd._configure_inference(state, "auto", None)
        with open(os.path.join(state, "inference.env")) as f:
            env = f.read()
        self.assertIn("DIYKEY_MODELD_MODE=auto", env)
        self.assertIn("DIYKEY_MODELD_URL=http://127.0.0.1:8090", env)
        self.assertIn("DIYKEY_MODELD_TOKEN=secret", env)


class TestStateMove(unittest.TestCase):
    """core/state.py: a pre-v2 folder inside the checkout moves once and is followed after."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = self.tmp.name
        self.legacy = os.path.join(root, "checkout", "stage1_http")
        self.legacy_instances = os.path.join(root, "checkout", "instances")
        self.state_root = os.path.join(root, "var-lib")
        for name, value in (("LEGACY_DEFAULT", self.legacy), ("LEGACY_INSTANCES", self.legacy_instances),
                            ("STATE_ROOT", self.state_root)):
            patcher = mock.patch.object(state, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(state, "default_dir", return_value=os.path.join(self.state_root, "default"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _adopted(self, path):
        os.makedirs(path)
        for name, text in (("adopt_state.json", '{"token": "t"}'), ("server.crt", "C"), ("server.key", "K")):
            with open(os.path.join(path, name), "w") as f:
                f.write(text)

    def test_moves_once_and_is_followed(self):
        self._adopted(self.legacy)
        new = state.settle(None)
        self.assertEqual(new, os.path.join(self.state_root, "default"))
        with open(os.path.join(new, "server.key")) as f:
            self.assertEqual(f.read(), "K")
        self.assertFalse(os.path.exists(os.path.join(self.legacy, "server.key")))
        # A unit that still names the old folder ends up in the new one.
        self.assertEqual(state.settle(self.legacy), new)
        self.assertEqual(state.current_default(), new)

    def test_instance_folder_goes_under_the_root(self):
        old = os.path.join(self.legacy_instances, "lab")
        self._adopted(old)
        with open(os.path.join(old, "diykey.env"), "w") as f:
            f.write("DIYKEY_FACE=0\n")
        new = state.settle(old)
        self.assertEqual(new, os.path.join(self.state_root, "lab"))
        # The old unit's EnvironmentFile still reads the settings, now through a link.
        with open(os.path.join(old, "diykey.env")) as f:
            self.assertEqual(f.read(), "DIYKEY_FACE=0\n")
        self.assertTrue(os.path.islink(os.path.join(old, "diykey.env")))

    def test_never_merges_into_existing_state(self):
        self._adopted(self.legacy)
        self._adopted(os.path.join(self.state_root, "default"))
        self.assertEqual(state.settle(None), os.path.abspath(self.legacy))
        self.assertTrue(os.path.exists(os.path.join(self.legacy, "server.key")))

    def test_a_fresh_key_starts_in_the_new_place(self):
        self.assertEqual(state.settle(None), os.path.join(self.state_root, "default"))

    def test_an_explicit_folder_elsewhere_is_used_as_given(self):
        other = os.path.join(self.tmp.name, "state")
        self.assertEqual(state.settle(other), other)

    def _registry_paths(self):
        return (mock.patch.object(systemd, "INSTANCES_DIR", self.state_root),
                mock.patch.object(systemd, "REGISTRY_PATH", os.path.join(self.state_root, "registry.json")))

    def test_the_registry_moves_but_loading_it_moves_no_state(self):
        old = os.path.join(self.legacy_instances, "lab")
        self._adopted(old)
        with open(os.path.join(self.legacy_instances, "registry.json"), "w") as f:
            json.dump({"lab": {"state_dir": old, "iface": "dk-lab"}}, f)
        p1, p2 = self._registry_paths()
        with p1, p2, mock.patch.object(systemd, "_is_active", return_value=True), \
                mock.patch.object(systemd, "_get_ip_on_iface", return_value=None):
            listed = systemd.list_instances()
            reg = systemd._load_registry()
        # The instance may be running from that folder: list leaves it where it is.
        self.assertEqual(listed[0]["state_dir"], old)
        self.assertEqual(reg["lab"]["state_dir"], old)
        self.assertTrue(os.path.exists(os.path.join(old, "server.key")))
        self.assertFalse(os.path.exists(os.path.join(self.state_root, "lab")))
        self.assertTrue(os.path.exists(os.path.join(self.legacy_instances, "registry.json.moved")))

    def test_registry_entries_follow_a_valid_note(self):
        old = os.path.join(self.legacy_instances, "lab")
        self._adopted(old)
        new = state.settle(old)
        p1, p2 = self._registry_paths()
        with p1, p2:
            systemd._save_registry({"lab": {"state_dir": old}})
            self.assertEqual(systemd._load_registry()["lab"]["state_dir"], new)

    def test_registry_entry_with_a_stale_note_keeps_its_path(self):
        old = os.path.join(self.legacy_instances, "lab")
        self._adopted(old)
        shutil.rmtree(state.settle(old))
        p1, p2 = self._registry_paths()
        with p1, p2, self.assertLogs("diykey.state", "ERROR"):
            systemd._save_registry({"lab": {"state_dir": old}})
            self.assertEqual(systemd._load_registry()["lab"]["state_dir"], old)

    def test_refresh_moves_the_state_with_the_instance_stopped(self):
        old = os.path.join(self.legacy_instances, "lab")
        self._adopted(old)
        calls = []

        def systemctl(*args):
            calls.append(args)
            if args[0] == "stop":
                self.assertTrue(os.path.exists(os.path.join(old, "server.key")))
            return mock.Mock(stdout="inactive\n")

        p1, p2 = self._registry_paths()
        with p1, p2, mock.patch.object(systemd, "_systemctl", side_effect=systemctl), \
                mock.patch.object(systemd, "_write_and_start_unit") as write:
            systemd._save_registry({"lab": entry(name="lab", state_dir=old, python="/opt/v/bin/python")})
            systemd.refresh_instance("lab")
            self.assertEqual(systemd._load_registry()["lab"]["state_dir"], os.path.join(self.state_root, "lab"))
        self.assertEqual(calls[0], ("stop", "diy-key-instance-lab.service"))
        self.assertEqual(write.call_args[0][0]["state_dir"], os.path.join(self.state_root, "lab"))
        self.assertTrue(os.path.exists(os.path.join(self.state_root, "lab", "server.key")))

    def test_refresh_does_not_move_state_it_cannot_stop(self):
        old = os.path.join(self.legacy_instances, "lab")
        self._adopted(old)
        p1, p2 = self._registry_paths()
        with p1, p2, mock.patch.object(systemd, "_systemctl", return_value=mock.Mock(stdout="active\n")), \
                mock.patch.object(systemd, "_write_and_start_unit"):
            systemd._save_registry({"lab": entry(name="lab", state_dir=old)})
            with self.assertRaises(systemd.InstanceError):
                systemd.refresh_instance("lab")
        self.assertTrue(os.path.exists(os.path.join(old, "server.key")))

    def test_a_failed_copy_leaves_the_old_folder_whole(self):
        old = os.path.join(self.legacy_instances, "lab")
        self._adopted(old)
        real = state._copy_file
        copies = []

        def flaky(src, dst):
            copies.append(src)
            if len(copies) == 2:
                raise OSError(28, "No space left on device")
            return real(src, dst)

        with mock.patch.object(state, "_copy_file", side_effect=flaky):
            self.assertEqual(state.settle(old), old)
        self.assertEqual(sorted(os.listdir(old)), ["adopt_state.json", "server.crt", "server.key"])
        # Neither the new folder nor a staging folder is left behind.
        self.assertEqual(os.listdir(self.state_root), [])
        # The next start tries again and succeeds.
        self.assertEqual(state.settle(old), os.path.join(self.state_root, "lab"))

    def test_a_failed_note_undoes_the_move(self):
        old = os.path.join(self.legacy_instances, "lab")
        self._adopted(old)
        with mock.patch.object(state, "_write_note", side_effect=PermissionError(13, "read-only")):
            self.assertEqual(state.settle(old), old)
        self.assertEqual(sorted(os.listdir(old)), ["adopt_state.json", "server.crt", "server.key"])
        self.assertFalse(os.path.exists(os.path.join(self.state_root, "lab")))

    def test_a_stale_note_is_not_followed(self):
        self._adopted(self.legacy)
        new = state.settle(None)
        shutil.rmtree(new)
        with self.assertLogs("diykey.state", "ERROR"):
            self.assertEqual(state.settle(None), os.path.abspath(self.legacy))
        with self.assertLogs("diykey.state", "ERROR"):
            self.assertEqual(state.current_default(), self.legacy)
        # An emptied target counts as gone too.
        os.makedirs(new)
        with self.assertLogs("diykey.state", "ERROR"):
            self.assertEqual(state.settle(self.legacy), os.path.abspath(self.legacy))

    def test_a_configured_but_never_adopted_folder_moves(self):
        old = os.path.join(self.legacy_instances, "lab")
        os.makedirs(old)
        with open(os.path.join(old, "diykey.env"), "w") as f:
            f.write("DIYKEY_FACE=0\n")
        new = state.settle(old)
        self.assertEqual(new, os.path.join(self.state_root, "lab"))
        with open(os.path.join(new, "diykey.env")) as f:
            self.assertEqual(f.read(), "DIYKEY_FACE=0\n")
        self.assertTrue(os.path.islink(os.path.join(old, "diykey.env")))
        self.assertEqual(state.settle(old), new)

    def test_everything_moves_and_dhclient_files_are_linked(self):
        old = os.path.join(self.legacy_instances, "lab")
        self._adopted(old)
        for name in ("dhclient.conf", "dhclient.leases", "runtime.json"):
            with open(os.path.join(old, name), "w") as f:
                f.write(name)
        os.makedirs(os.path.join(old, "clips", "cam"))
        with open(os.path.join(old, "clips", "cam", "a.mp4"), "w") as f:
            f.write("x")
        new = state.settle(old)
        self.assertEqual(sorted(os.listdir(new)), ["adopt_state.json", "clips", "dhclient.conf",
                                                   "dhclient.leases", "runtime.json", "server.crt",
                                                   "server.key"])
        self.assertEqual(os.stat(new).st_mode & 0o777, 0o700)
        self.assertTrue(os.path.exists(os.path.join(new, "clips", "cam", "a.mp4")))
        # The old unit's dhclient -cf/-lf still find their files.
        self.assertEqual(sorted(os.listdir(old)), ["MOVED.txt", "dhclient.conf", "dhclient.leases"])
        for name in ("dhclient.conf", "dhclient.leases"):
            self.assertTrue(os.path.islink(os.path.join(old, name)))
            with open(os.path.join(old, name)) as f:
                self.assertEqual(f.read(), name)

    def test_bytecode_cache_alone_is_no_state(self):
        os.makedirs(os.path.join(self.legacy, "__pycache__"))
        self.assertEqual(state.settle(None), os.path.join(self.state_root, "default"))
        self.assertFalse(os.path.exists(os.path.join(self.legacy, state.NOTE)))

    def test_moves_into_an_empty_new_folder(self):
        old = os.path.join(self.legacy_instances, "lab")
        self._adopted(old)
        os.makedirs(os.path.join(self.state_root, "lab"))
        self.assertEqual(state.settle(old), os.path.join(self.state_root, "lab"))
        self.assertTrue(os.path.exists(os.path.join(self.state_root, "lab", "server.key")))


class TestCli(unittest.TestCase):
    def test_unreadable_registry_says_to_use_sudo(self):
        with mock.patch.object(systemd, "_load_registry", side_effect=PermissionError(
                13, "Permission denied", "/var/lib/diy-key/registry.json")), \
                mock.patch.object(systemd.sys, "argv", ["instance_manager.py", "list"]):
            with self.assertRaises(SystemExit) as cm:
                systemd.main()
        self.assertIn("run it with sudo", str(cm.exception.code))
        self.assertIn("/var/lib/diy-key/registry.json", str(cm.exception.code))

    def test_permission_error_is_not_hidden_as_corruption(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        path = os.path.join(d, "registry.json")
        with open(path, "w") as f:
            f.write("{}")
        with mock.patch.object(systemd, "REGISTRY_PATH", path), \
                mock.patch("builtins.open", side_effect=PermissionError(13, "Permission denied", path)):
            with self.assertRaises(PermissionError):
                systemd._load_registry()

if __name__ == "__main__":
    unittest.main()
