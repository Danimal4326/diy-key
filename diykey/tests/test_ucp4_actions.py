# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Protect's ucp4 actions: getInfo, describe prompts, PostgreSQL password, support file and firmware update (protocol/ucp4/actions.py, flags.py, firmware_update.py)."""
import base64
import io
import json
import os
import shutil
import subprocess
import tarfile
import threading
import time
import unittest
from unittest import mock


from diykey.protocol.ucp4 import client as ucp4_client
from diykey.ai import speech_to_text
from diykey.ai import vlm_describe
from diykey.ai.handlers import describe as describe_handler
from diykey.protocol.ucp4 import actions
from diykey.protocol.ucp4 import firmware_update
from diykey.protocol.ucp4 import flags as feature_flags
from diykey.protocol.ucp4 import state as ucp4_state
from diykey.protocol.ucp4 import tasks as task_queue
from diykey.protocol.ucp4 import wire
from diykey.host import pg_access
from diykey.core import config

# The service environment must not leak into tests; each test sets what it needs.
for _key in [k for k in os.environ if k.startswith("DIYKEY_")]:
    os.environ.pop(_key, None)
from diykey.tests.ucp4_cases import _StateDirTest


class TestHandleAction(_StateDirTest):
    DEVICE = {
        "mac_nosep": "fcecdaaabbcc",
        "type": "UP-AI-KEY",
        "version": "2.2.6",
        "device_id": "00000000-0000-4000-8000-000000000001",
        "ip": "192.0.2.9",
    }

    def _call(self, action, body=None):
        return actions.handle_action({"action": action}, body or {}, dict(self.DEVICE))

    def test_get_info_shape(self):
        self._adopt()
        reply = actions.handle_action(
            {"action": "getInfo"}, {}, {**self.DEVICE, "console_host": "192.0.2.5"})
        self.assertEqual(reply["mac"], "fcecdaaabbcc")
        self.assertEqual(reply["type"], "UP-AI-KEY")
        self.assertEqual(reply["version"], "2.2.6")
        self.assertTrue(reply["adopted"])
        self.assertEqual(reply["deviceId"], "00000000-0000-4000-8000-000000000001")
        self.assertEqual(reply["connectionHost"], "192.0.2.5")
        self.assertEqual(reply["poeType"], "802.3bt")

    def test_get_info_has_no_guid(self):
        # Protect resolves the AI Key's product guid from UIDB when the device has none.
        self.assertNotIn("guid", self._call("getInfo"))

    def test_get_info_anonymous_device_id(self):
        # Protect's shared getInfo stores anonymousDeviceId from the reply; it must be the
        # same device ID discovery (TLV 0x20) and /api/info report.
        reply = self._call("getInfo")
        self.assertEqual(reply["anonymousDeviceId"], self.DEVICE["device_id"])
        self.assertEqual(reply["anonymousDeviceId"], reply["deviceId"])

    def test_get_info_adopted_is_live(self):
        reply = self._call("getInfo")
        self.assertFalse(reply["adopted"])
        self._adopt()
        self.assertTrue(self._call("getInfo")["adopted"])
        config.clear_adopt_state(self.d)
        self.assertFalse(self._call("getInfo")["adopted"])

    def test_network_status(self):
        self.assertEqual(self._call("networkStatus"),
                         {"ip": "192.0.2.9", "connected": True, "linkSpeedMbps": 1000})

    def test_disk_info(self):
        self.assertEqual(self._call("diskInfo"), {"storageSize": "256"})

    _FLAG_ENV = ("DIYKEY_PERSON_REID", "DIYKEY_FACE", "DIYKEY_LPR", "DIYKEY_FACE_ENHANCE", "DIYKEY_VLM",
                 "DIYKEY_CLIP", "DIYKEY_RAM_MODEL", "DIYKEY_DEEP_MODE")

    def _flags(self, **env):
        clean = {k: v for k, v in os.environ.items() if k not in self._FLAG_ENV}
        with mock.patch.dict(os.environ, {**clean, **env}, clear=True):
            return self._call("getInfo")["featureFlags"]

    def test_get_info_feature_flags_default_on(self):
        # A real key advertises its whole set; missing models fail tasks, so every capability
        # is on unless the operator turns it off.
        flags = self._flags()
        for name in ("supportFaceEnhancement", "supportRetroactiveProcessing",
                     "supportImageSearch", "supportRecognizeAnything", "supportFaceRecognition",
                     "supportLicensePlateRecognition", "supportAiSummary",
                     "supportPoseEstimation", "supportPersonReId"):
            self.assertEqual(flags[name], {"enabled": True, "version": "v1"}, name)
        self.assertFalse(flags["supportLocate"])
        self.assertEqual(flags["aiMode"], "basic")

    def test_get_info_feature_flags_env_override(self):
        flags = self._flags(DIYKEY_FACE="0", DIYKEY_LPR="off", DIYKEY_FACE_ENHANCE="false",
                            DIYKEY_CLIP="no", DIYKEY_VLM="0", DIYKEY_RAM_MODEL="",
                            DIYKEY_PERSON_REID="0")
        for name in ("supportFaceEnhancement", "supportRetroactiveProcessing",
                     "supportImageSearch", "supportRecognizeAnything", "supportFaceRecognition",
                     "supportLicensePlateRecognition", "supportAiSummary",
                     "supportPersonReId"):
            self.assertFalse(flags[name]["enabled"], name)
        # An explicit truthy value (or a configured model) keeps it on.
        flags = self._flags(DIYKEY_FACE="1", DIYKEY_LPR="true", DIYKEY_FACE_ENHANCE="yes",
                            DIYKEY_VLM="mlx", DIYKEY_CLIP="1", DIYKEY_RAM_MODEL="/m.onnx")
        for name in ("supportFaceEnhancement", "supportRetroactiveProcessing",
                     "supportImageSearch", "supportRecognizeAnything", "supportFaceRecognition",
                     "supportLicensePlateRecognition", "supportAiSummary"):
            self.assertTrue(flags[name]["enabled"], name)

    def test_feature_flags_unsupported_vlm_hides_summary(self):
        self.assertFalse(self._flags(DIYKEY_VLM="qwen2-vl")["supportAiSummary"]["enabled"])
        self.assertTrue(self._flags()["supportAiSummary"]["enabled"])

    def test_model_mode_reported_in_get_info(self):
        self.addCleanup(setattr, feature_flags, "_ai_mode", "basic")
        self._call("changeAiInferAgentSettings", {"modelMode": "deep"})
        # Not capable (no DIYKEY_DEEP_MODE): never echo a mode we can't run.
        self.assertEqual(self._call("getInfo")["featureFlags"]["aiMode"], "basic")
        flags = self._flags(DIYKEY_VLM="mlx", DIYKEY_DEEP_MODE="1")
        self.assertEqual(flags["aiMode"], "deep")

    def test_deep_mode_capability_needs_vlm_and_opt_in(self):
        for env, want in (({}, False), ({"DIYKEY_VLM": "mlx"}, False),
                          ({"DIYKEY_DEEP_MODE": "1"}, False),
                          ({"DIYKEY_VLM": "mlx", "DIYKEY_DEEP_MODE": "1"}, True)):
            flags = self._flags(**env)
            self.assertIs(flags["supportDeepMode"], want, env)
            self.assertIs(flags["supportVlm"], want, env)

    def test_openai_vlm_advertises_summary_and_deep_mode(self):
        flags = self._flags(DIYKEY_VLM="openai")
        self.assertTrue(flags["supportAiSummary"]["enabled"])
        self.assertFalse(flags["supportDeepMode"])
        flags = self._flags(DIYKEY_VLM="openai", DIYKEY_DEEP_MODE="1")
        self.assertTrue(flags["supportAiSummary"]["enabled"])
        self.assertIs(flags["supportDeepMode"], True)
        self.assertIs(flags["supportVlm"], True)

    def test_ai_settings_stored(self):
        # updateAiSettings sends these without modelMode (Protect M/288811:15-26).
        self.addCleanup(feature_flags._ai_settings.clear)
        self.assertFalse(feature_flags.ai_setting_enabled("enableFaceRecognize"))
        self.assertTrue(feature_flags.ai_setting_enabled("enableFaceRecognize", default=True))
        reply = self._call("changeAiInferAgentSettings", {
            "deepModeSupported": True, "enableFaceRecognize": True,
            "enableLprRecognize": False, "enableRAM": True, "region": "CA"})
        self.assertEqual(reply, {})
        self.assertTrue(feature_flags.ai_setting_enabled("enableFaceRecognize"))
        self.assertFalse(feature_flags.ai_setting_enabled("enableLprRecognize", default=True))
        self.assertEqual(feature_flags._ai_mode, "basic")
        self._call("changeAiInferAgentSettings", {"enableLprRecognize": True})
        self.assertTrue(feature_flags.ai_setting_enabled("enableLprRecognize"))
        self.assertTrue(feature_flags.ai_setting_enabled("enableFaceRecognize"))

    def test_change_password_without_pg_socket(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DIYKEY_PG_SOCKET", None)
            self.assertEqual(self._call("changeUserPassword", {"username": "ui", "passwordOld": "a", "passwordNew": "b"}), {})

    def test_pg_password_connects_as_cluster_owner(self):
        # Under the root daemon psql's default role would be "root", which doesn't exist.
        run = mock.Mock(return_value=mock.Mock(returncode=0, stderr=""))
        with mock.patch.dict(os.environ, {"DIYKEY_PG_SOCKET": "/pg", "DIYKEY_PG_USER": "owner"}), \
                mock.patch.object(shutil, "which", return_value=None), \
                mock.patch.object(subprocess, "run", run):
            actions._apply_pg_password("new")
        argv = run.call_args.args[0]
        self.assertEqual(argv[argv.index("-U") + 1], "owner")

    def test_pg_password_root_uses_runuser(self):
        # As root with runuser available, peer auth runs as the PG OS user; -U is neither
        # needed nor accepted there, so the argv must be runuser -u owner -- psql ...
        run = mock.Mock(return_value=mock.Mock(returncode=0, stderr=""))
        with mock.patch.dict(os.environ, {"DIYKEY_PG_SOCKET": "/pg", "DIYKEY_PG_USER": "owner"}), \
                mock.patch.object(os, "geteuid", return_value=0), \
                mock.patch.object(shutil, "which", return_value="/usr/sbin/runuser"), \
                mock.patch.object(subprocess, "run", run):
            actions._apply_pg_password("new")
        argv = run.call_args.args[0]
        self.assertEqual(argv[:4], ["/usr/sbin/runuser", "-u", "owner", "--"])
        self.assertNotIn("-U", argv)

    def test_pg_password_default_role_without_owner(self):
        run = mock.Mock(return_value=mock.Mock(returncode=0, stderr=""))
        env = {k: v for k, v in os.environ.items() if k != "DIYKEY_PG_USER"}
        env["DIYKEY_PG_SOCKET"] = "/pg"
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(subprocess, "run", run):
            actions._apply_pg_password("new")
        self.assertNotIn("-U", run.call_args.args[0])

    def test_task_queue_shape(self):
        with mock.patch.object(task_queue, "_task_stats", dict.fromkeys(
                ("queued", "queued_ram", "running", "running_ram", "dropped"), 0)):
            reply = self._call("getTaskQueueInfo")
        self.assertEqual(set(reply), {
            "UI_AUDIO_RAM", "UI_AUTO_FACE_ENHANCE", "UI_AUTO_RAM", "UI_AUTO_STT",
            "UI_MANUAL_FACE_ENHANCE", "UI_TASK_NUM", "UI_AUTO_FACE_RECOGNITION",
            "UI_AUTO_LPR_RECOGNITION", "UI_TASK_FAST_LANE"})
        self.assertTrue(all(v == 0 for v in reply.values()))

    def test_task_queue_reports_true_depth(self):
        stats = {"queued": 3, "queued_ram": 2, "running": 1, "running_ram": 1, "dropped": 0}
        with mock.patch.object(task_queue, "_task_stats", stats):
            reply = self._call("getTaskQueueInfo")
        self.assertEqual(reply["UI_TASK_NUM"], 4)
        self.assertEqual(reply["UI_AUTO_RAM"], 3)
        self.assertEqual(reply["UI_AUDIO_RAM"], 0)

    def test_task_queue_face_lpr_fast_lane(self):
        stats = {"queued": 3, "queued_ram": 3, "queued_face": 2, "running": 1, "running_ram": 1,
                 "running_face": 1, "running_lpr": 1, "dropped": 0}
        with mock.patch.object(task_queue, "_task_stats", stats), \
                mock.patch.object(task_queue, "_fast_lane", 2):
            reply = self._call("getTaskQueueInfo")
        self.assertEqual((reply["UI_AUTO_FACE_RECOGNITION"], reply["UI_AUTO_LPR_RECOGNITION"],
                          reply["UI_TASK_FAST_LANE"]), (3, 1, 2))

    def test_recognize_counts_face_group(self):
        submit = mock.Mock()
        body = {"personMeta": [{"ts": 1, "roi": {"coord": [1, 2, 3, 4]}}]}
        env = {"DIYKEY_FACE": "1"}
        feature_flags._ai_settings.update(enableFaceRecognize=True)
        self.addCleanup(feature_flags._ai_settings.clear)
        with mock.patch.dict(os.environ, env or {}), mock.patch.object(task_queue, "_submit_task", submit):
            actions.handle_action({"action": "recognizeKeyFrames"}, body,
                                      {"console_host": "h", "mac_nosep": "m"})
        self.assertEqual(submit.call_args.kwargs["extra_groups"], ("face",))

    def test_get_info_sysid_uptime_storage(self):
        reply = actions.handle_action(
            {"action": "getInfo"}, {}, {**self.DEVICE, "sysid": "0xa5f0"})
        self.assertEqual(reply["sysid"], "0xa5f0")
        self.assertEqual(reply["storageSize"], 256)
        self.assertIsInstance(reply["uptime"], int)
        self.assertGreaterEqual(reply["uptime"], 0)

    def test_system_metrics_flat_array(self):
        reply = self._call("systemMetrics")
        self.assertEqual([m["name"] for m in reply["systemMetrics"]], ["CPU", "GPU", "Memory"])
        for item in reply["systemMetrics"]:
            self.assertEqual(set(item), {"name", "value"})
            self.assertIsInstance(item["value"], (int, float))

    def test_system_metrics_ai_feature_tops(self):
        raw = {"cpu": {"load": 10.0}, "gpu": {"load": 0.0},
               "ram": {"totalKilobytes": 1000, "availableKilobytes": 500}}
        feature_flags._ai_settings.update({"enableRAM": True, "enableSTT": False,
                                         "enableLprRecognize": True,
                                         "enableFaceRecognize": False})
        self.addCleanup(feature_flags._ai_settings.clear)
        with mock.patch.object(actions, "collect_system_metrics", return_value=raw):
            reply = self._call("systemMetrics")
        self.assertEqual(reply["aiFeatureMetrics"], {
            "person-reverification": 1.1, "vehicle-reverification": 1.1,
            "animal-reverification": 1.1, "object-indexing": 7.5,
            "ai-summary": 12.5, "lpr-legacy": 1.2})

    def test_system_metrics_are_fractions(self):
        # aikey_monitor.py averages 1 s samples and sends avg/100 (CPU/GPU) and used/tot.
        raw = {"cpu": {"load": 25.0}, "gpu": {"load": None}, "npu": {"load": 90.0},
               "ram": {"totalKilobytes": 1000, "availableKilobytes": 250}}
        with mock.patch.object(actions, "collect_system_metrics", return_value=raw):
            metrics = {m["name"]: m["value"] for m in self._call("systemMetrics")["systemMetrics"]}
        self.assertEqual(metrics, {"CPU": 0.25, "GPU": 0.0, "Memory": 0.75})

    def test_system_metrics_prefers_averaged_memory(self):
        raw = {"cpu": {"load": 25.0}, "gpu": {"load": 0.0},
               "ram": {"totalKilobytes": 1000, "availableKilobytes": 100,
                       "usedFraction": 0.5}}
        with mock.patch.object(actions, "collect_system_metrics", return_value=raw):
            metrics = {m["name"]: m["value"] for m in self._call("systemMetrics")["systemMetrics"]}
        # total-available would be 0.9; the sampler's block average must win.
        self.assertEqual(metrics, {"CPU": 0.25, "GPU": 0.0, "Memory": 0.5})

    def test_ack_only_actions_reply_empty_and_log_once(self):
        actions._ack_only_logged.discard("sshService")
        self.addCleanup(actions._ack_only_logged.discard, "sshService")
        with self.assertLogs("diykey.ucp4", "INFO") as cm:
            self.assertEqual(self._call("sshService"), {})
            self.assertEqual(self._call("sshService"), {})
        self.assertEqual(sum("ack-only" in m for m in cm.output), 1)
        for action in actions.ACK_ONLY_ACTIONS:
            self.assertEqual(self._call(action), {}, action)
        self.assertNotIn("factoryReset", actions.ACK_ONLY_ACTIONS)
        self.assertNotIn("restoreDefault", actions.ACK_ONLY_ACTIONS)
        self.assertNotIn("reboot", actions.ACK_ONLY_ACTIONS)

    def test_speech_to_text_is_not_acknowledged(self):
        with mock.patch.dict(os.environ, {"DIYKEY_STT": "off"}), \
                self.assertRaises(actions.ActionError) as cm:
            self._call("speechToText", {"camera": "cam1"})
        self.assertEqual(cm.exception.code, actions.UNKNOWN_ACTION_CODE)

    def test_feature_flags_tts_follows_stt(self):
        self.assertEqual(self._flags()["supportStt"], {"enabled": False, "version": "v1"})
        # Protect 7.4.114 turns a missing supportStt on, so it must be sent even when off.
        self.assertEqual(self._flags()["supportStt"], {"enabled": False, "version": "v1"})
        self.assertFalse(self._flags(DIYKEY_STT="off")["supportStt"]["enabled"])
        url = "http://127.0.0.1:8001/v3/audio/transcriptions"
        on = self._flags(DIYKEY_STT="openai", DIYKEY_STT_URL=url)
        self.assertTrue(on["supportStt"]["enabled"])
        self.assertTrue(on["supportStt"]["enabled"])

    def test_feature_flags_tts_needs_a_server_url(self):
        # Accepted without a server, every speechToText task would wait out Protect's timeout.
        speech_to_text._warned.clear()
        self.addCleanup(speech_to_text._warned.clear)
        with self.assertLogs("diykey.stt", "WARNING") as logs:
            for url in ("", "127.0.0.1:8001/v3/audio/transcriptions"):
                for _ in range(2):
                    self.assertFalse(self._flags(DIYKEY_STT="openai", DIYKEY_STT_URL=url)
                                     ["supportStt"]["enabled"], url)
        self.assertEqual(len(logs.records), 2, logs.output)  # once per setting
        with mock.patch.dict(os.environ, {"DIYKEY_STT": "openai", "DIYKEY_STT_URL": ""}), \
                self.assertRaises(actions.ActionError) as cm:
            self._call("speechToText", {"camera": "cam1"})
        self.assertEqual(cm.exception.code, actions.UNKNOWN_ACTION_CODE)

    def test_reboot_requests_a_real_restart(self):
        device = {**self.DEVICE, "ws": mock.Mock()}
        with mock.patch.object(ucp4_state, "_request_restart") as restart:
            self.assertEqual(actions.handle_action({"action": "reboot"}, {}, device), {})
        restart.assert_called_once()

    def test_reboot_replies_before_the_socket_closes(self):
        ws = mock.Mock()
        device = {**self.DEVICE, "ws": ws}
        with mock.patch.object(threading, "Thread") as thread:
            self.assertEqual(actions.handle_action({"action": "reboot"}, {}, device), {})
        ws.close.assert_not_called()
        thread.return_value.start.assert_called_once()

    def test_unknown_action_is_an_error(self):
        with self.assertLogs("diykey.ucp4", "WARNING"), \
                self.assertRaises(actions.ActionError) as cm:
            self._call("playTts")
        self.assertEqual((cm.exception.code, cm.exception.message),
                         (-95, "Unknown action: playTts"))

    def test_consume_sends_error_head_for_unknown_action(self):
        sent = []
        frames = [wire.pack_message(
            {"type": "request", "action": "bogus", "id": "r1"}, {})]
        ws = mock.Mock(send=sent.append)
        ws.__iter__ = lambda self: iter(frames)
        with self.assertLogs("diykey.ucp4", "WARNING"):
            ucp4_client._consume(ws, dict(self.DEVICE))
        head, body = (r[2] for r in wire.unpack_all_records(sent[0]))
        self.assertEqual((head["id"], head["type"], head["errorCode"], head["error"]),
                         ("r1", "response", -95, "Unknown action: bogus"))
        self.assertEqual(body, {})

    def test_feature_flags_mtls_and_locate(self):
        flags = self._flags()
        self.assertEqual(flags["supportAiProcessorInternalMtls"], {"enabled": True, "version": "v1"})
        self.assertIs(flags["supportLocate"], False)


class TestVersionFromUpdateUri(unittest.TestCase):
    def test_version_from_path(self):
        self.assertEqual(firmware_update._version_from_update_uri(
            "https://h:7443/internal/update/rk3588/AI-Key/firmware/2.2.8/FCECDA000001"),
            "2.2.8")

    def test_version_from_query(self):
        self.assertEqual(firmware_update._version_from_update_uri(
            "https://h/x?version=2.2.9&mac=1"),
            "2.2.9")

    def test_empty_uri(self):
        self.assertIsNone(firmware_update._version_from_update_uri(""))


class TestUpdateFirmware(_StateDirTest):
    DEVICE = {
        "mac_nosep": "fcecdaaabbcc",
        "type": "UP-AI-KEY",
        "version": "2.2.6",
        "device_id": "00000000-0000-4000-8000-000000000001",
        "ip": "192.0.2.9",
    }

    def setUp(self):
        super().setUp()
        self.addCleanup(setattr, firmware_update, "_latest_fw", None)

    def _call(self, action, body=None):
        return actions.handle_action({"action": action}, body or {}, dict(self.DEVICE))

    def test_update_pins_version_without_ws(self):
        self.assertEqual(self._call("updateFirmware",
            {"uri": "https://h/internal/update/p/AI-Key/firmware/2.2.8/MAC"}), {})
        self.assertEqual(self._call("getInfo")["version"], "2.2.8")

    def test_simulate_update_restarts_the_service(self):
        ws = mock.Mock()
        with mock.patch.object(firmware_update, "FAKE_UPDATE_S", 0), \
                mock.patch.object(config, "pin_fw_version"), \
                mock.patch.object(ucp4_state, "_request_restart") as restart:
            firmware_update._simulate_update(ws, "2.2.8", {}, "mac")
        restart.assert_called_once()
        self.assertIs(restart.call_args.args[1], ws)

    def test_update_uses_latest_from_firmware_state(self):
        self._call("firmwareState", {"latestFirmwareVersion": "2.3.0"})
        self.assertEqual(self._call("updateFirmware",
            {"uri": "https://h/blob.bin"}), {})
        self.assertEqual(self._call("getInfo")["version"], "2.3.0")


class TestDescribePrompts(_StateDirTest):
    """changeDescribePrompts: the prompts are stored and their configHash is reported in
    getInfo, so Protect stops resending them."""
    DEVICE = TestUpdateFirmware.DEVICE
    HASH = "0123456789abcdef0123456789abcdef01234567"

    def _call(self, action, body=None):
        return actions.handle_action({"action": action}, body or {}, dict(self.DEVICE))

    @staticmethod
    def _b64(text):
        return base64.b64encode(text.encode("utf-8")).decode("ascii")

    SETTINGS = {"temperature": 0.2, "topK": 20, "topP": 0.8, "minP": 0.05,
                "repeatPenalty": 1, "presencePenalty": 0, "bboxMargin": 0.15}

    def _entry(self, who):
        return {"systemPrompt": self._b64(f"You describe {who}. Be brief."),
                "userPrompt": self._b64("Describe what ünïque things you see."),
                "describeSchema": self._b64('{"type": "object"}'), **self.SETTINGS}

    def _prompts(self):
        # Protect 7.3.74's layout (buildDescribeConfig): one entry per object type.
        return {t: self._entry(t) for t in ("person", "face", "face+person", "vehicle", "animal")}

    def _decoded(self, who):
        return {"systemPrompt": f"You describe {who}. Be brief.",
                "userPrompt": "Describe what ünïque things you see.",
                "describeSchema": '{"type": "object"}', **self.SETTINGS}

    def test_accepts_and_persists(self):
        prompts = self._prompts()
        self.assertEqual(self._call("changeDescribePrompts",
                                    {"describePrompts": prompts, "configHash": self.HASH}), {})
        record = config.read_describe_prompts(self.d)
        self.assertEqual(record["configHash"], self.HASH)
        self.assertEqual(record["describePrompts"], prompts)
        self.assertEqual(record["decoded"],
                         {t: self._decoded(t)
                          for t in ("person", "face", "face+person", "vehicle", "animal")})
        self.assertTrue(os.path.exists(os.path.join(self.d, "describe_prompts.json")))

    def test_get_info_reports_hash_only_when_stored(self):
        self.assertNotIn("describeConfigHash", self._call("getInfo")["featureFlags"])
        self._call("changeDescribePrompts",
                   {"describePrompts": self._prompts(), "configHash": self.HASH})
        self.assertEqual(self._call("getInfo")["featureFlags"]["describeConfigHash"], self.HASH)
        other = "f" * 40
        self._call("changeDescribePrompts", {"describePrompts": {}, "configHash": other})
        self.assertEqual(self._call("getInfo")["featureFlags"]["describeConfigHash"], other)

    def test_size_limit(self):
        # Compact JSON of {"p": "<k chars>"} is k + 8 bytes.
        limit = 64000  # Protect's maximum (module 796872)
        with self.assertLogs("diykey.ucp4", "WARNING"), \
                self.assertRaises(actions.ActionError) as cm:
            self._call("changeDescribePrompts",
                       {"describePrompts": {"p": "A" * (limit - 7)}, "configHash": self.HASH})
        self.assertEqual(cm.exception.code, -22)
        self.assertEqual(config.read_describe_prompts(self.d), {})
        self.assertNotIn("describeConfigHash", self._call("getInfo")["featureFlags"])
        self.assertEqual(self._call("changeDescribePrompts",
                                    {"describePrompts": {"p": "A" * (limit - 8)},
                                     "configHash": self.HASH}), {})
        self.assertEqual(self._call("getInfo")["featureFlags"]["describeConfigHash"], self.HASH)

    def test_missing_fields_are_refused(self):
        for body in ({"describePrompts": {}}, {"configHash": self.HASH},
                     {"describePrompts": {}, "configHash": 5}):
            with self.assertLogs("diykey.ucp4", "WARNING"), \
                    self.assertRaises(actions.ActionError) as cm:
                self._call("changeDescribePrompts", body)
            self.assertEqual(cm.exception.code, -22)
        self.assertEqual(config.read_describe_prompts(self.d), {})

    def test_hash_survives_restart(self):
        # A restart is a new process: nothing in memory, only the state dir. The file a
        # previous run wrote must be what getInfo reports, before any changeDescribePrompts.
        config.write_describe_prompts(self.d, {"configHash": self.HASH,
                                               "describePrompts": self._prompts()})
        self.assertEqual(self._call("getInfo")["featureFlags"]["describeConfigHash"], self.HASH)

    def test_store_failure_is_an_error_reply(self):
        disk_full = OSError(28, "No space left on device")
        with mock.patch.object(config, "write_describe_prompts",
                               side_effect=disk_full), \
                self.assertLogs("diykey.ucp4", "WARNING"), \
                self.assertRaises(actions.ActionError) as cm:
            self._call("changeDescribePrompts",
                       {"describePrompts": self._prompts(), "configHash": self.HASH})
        self.assertEqual(cm.exception.code, actions.IO_ERROR_CODE)
        self.assertNotIn("describeConfigHash", self._call("getInfo")["featureFlags"])

    def test_store_failure_keeps_the_connection(self):
        sent = []
        frames = [wire.pack_message(
            {"type": "request", "action": action, "id": rid}, body)
            for action, rid, body in (
                ("changeDescribePrompts", "r1",
                 {"describePrompts": self._prompts(), "configHash": self.HASH}),
                ("diskInfo", "r2", {}))]
        ws = mock.Mock(send=sent.append)
        ws.__iter__ = lambda self: iter(frames)
        with mock.patch.object(config, "write_describe_prompts",
                               side_effect=PermissionError(13, "Permission denied")), \
                self.assertLogs("diykey.ucp4", "WARNING"):
            ucp4_client._consume(ws, dict(self.DEVICE))
        heads = [wire.unpack_all_records(m)[0][2] for m in sent]
        self.assertEqual([(h["id"], h["errorCode"]) for h in heads],
                         [("r1", actions.IO_ERROR_CODE), ("r2", 0)])
        self.assertTrue(heads[0]["error"])

    def test_corrupt_store_reports_no_hash(self):
        with open(os.path.join(self.d, "describe_prompts.json"), "w") as f:
            f.write("{not json")
        self.assertNotIn("describeConfigHash", self._call("getInfo")["featureFlags"])

    def test_answered_without_unknown_action_error(self):
        self.assertIn("changeDescribePrompts", actions.HANDLED_ACTIONS)
        sent = []
        frames = [wire.pack_message(
            {"type": "request", "action": "changeDescribePrompts", "id": "r7"},
            {"describePrompts": self._prompts(), "configHash": self.HASH})]
        ws = mock.Mock(send=sent.append)
        ws.__iter__ = lambda self: iter(frames)
        ucp4_client._consume(ws, dict(self.DEVICE))
        head, body = (r[2] for r in wire.unpack_all_records(sent[0]))
        self.assertEqual((head["id"], head["errorCode"]), ("r7", 0))
        self.assertNotIn("error", head)
        self.assertEqual(body, {})

    def test_factory_reset_forgets_prompts(self):
        self._call("changeDescribePrompts", self._attr_body())
        self.addCleanup(actions._reset_pending.clear)
        actions._factory_reset("factoryReset")
        self.assertEqual(config.read_describe_prompts(self.d), {})
        self.assertNotIn("describeConfigHash", self._call("getInfo")["featureFlags"])

    @classmethod
    def _attr_body(cls):
        return {"configHash": "abc123", "describePrompts": {
            "person": {"systemPrompt": cls._b64("SYS person"),
                       "userPrompt": cls._b64("Describe PERSON"), "temperature": 0,
                       "bboxMargin": 0.15, "describeSchema": cls._b64("{}")},
            "vehicle": {"systemPrompt": cls._b64("SYS vehicle"),
                        "userPrompt": cls._b64("Describe VEHICLE"), "bboxMargin": 0.15}}}

    def test_attribute_reader_sees_decoded_prompts(self):
        self.assertEqual(describe_handler._describe_prompt_configs(), {})
        self._call("changeDescribePrompts", self._attr_body())
        prompts = describe_handler._describe_prompt_configs()
        self.assertEqual(prompts["person"]["systemPrompt"], "SYS person")
        self.assertEqual(prompts["vehicle"]["userPrompt"], "Describe VEHICLE")
        self.assertEqual(prompts["person"]["bboxMargin"], 0.15)

    def test_attribute_reader_accepts_decoded_only_layout(self):
        # Protect won't resend while the stored hash matches, so this file must keep working.
        decoded = {"person": {"systemPrompt": "SYS person", "userPrompt": "Describe PERSON"}}
        config.write_describe_prompts(self.d, {"configHash": self.HASH, "prompts": decoded})
        self.assertEqual(describe_handler._describe_prompt_configs(), decoded)
        self.assertEqual(self._call("getInfo")["featureFlags"]["describeConfigHash"], self.HASH)

    def _attrs(self, detections, env="1", main=None, box=None, prompts=None, deadline=None):
        import numpy as np
        if prompts is None:
            self._call("changeDescribePrompts", self._attr_body())
        else:
            config.write_describe_prompts(self.d, {"configHash": self.HASH, "decoded": prompts})
        tagger = mock.Mock()
        tagger.detect.return_value = detections
        img = np.zeros((200, 400, 3), dtype=np.uint8)
        with mock.patch.dict(os.environ, {"DIYKEY_DESCRIBE_ATTRS": env}), \
                mock.patch.object(vlm_describe, "attributes",
                                  return_value=["top:hoodie", "carry:box"]) as attrs:
            return describe_handler._attribute_labels(tagger, img, main, box, deadline=deadline), attrs

    @staticmethod
    def _decoded_prompts(*keys):
        return {k: {"systemPrompt": f"SYS {k}", "userPrompt": f"Describe {k}"} for k in keys}

    def test_face_session_falls_back_to_a_person_prompt(self):
        person = [("person", 0.9, (200, 40, 40, 100))]
        for keys, want in ((("face", "face+person", "person"), "SYS face"),
                           (("face+person", "person", "vehicle"), "SYS face+person"),
                           (("person", "vehicle"), "SYS person")):
            labels, attrs = self._attrs(person, main="face",
                                        prompts=self._decoded_prompts(*keys))
            self.assertEqual(labels, ["top:hoodie", "carry:box"], keys)
            self.assertEqual(attrs.call_args.args[1], want, keys)
            self.assertEqual(attrs.call_args.kwargs, {"kind": "face", "camera": None})
        labels, attrs = self._attrs(person, main="face",
                                    prompts=self._decoded_prompts("vehicle", "animal"))
        self.assertEqual(labels, [])
        attrs.assert_not_called()

    def test_prompt_without_text_is_skipped(self):
        prompts = self._decoded_prompts("person")
        prompts["face"] = {"systemPrompt": "", "userPrompt": "Describe face"}
        _labels, attrs = self._attrs([("person", 0.9, (200, 40, 40, 100))], main="face",
                                     prompts=prompts)
        self.assertEqual(attrs.call_args.args[1], "SYS person")

    def test_attributes_get_the_time_left(self):
        person = [("person", 0.9, (200, 40, 40, 100))]
        _labels, attrs = self._attrs(person, main="person", deadline=time.monotonic() + 10)
        self.assertAlmostEqual(attrs.call_args.kwargs["timeout"], 10, delta=1)

    def test_attributes_skipped_near_the_deadline(self):
        person = [("person", 0.9, (200, 40, 40, 100))]
        with self.assertLogs("diykey.ucp4", "INFO") as logs:
            labels, attrs = self._attrs(person, main="person", deadline=time.monotonic() + 1)
        self.assertEqual(labels, [])
        attrs.assert_not_called()
        self.assertTrue(any("skipped" in line for line in logs.output), logs.output)

    def test_person_prompt_on_largest_person_crop(self):
        labels, attrs = self._attrs([("car", 0.9, (0, 0, 300, 150)),
                                     ("person", 0.8, (100, 50, 20, 40)),
                                     ("person", 0.9, (200, 40, 40, 100))])
        self.assertEqual(labels, ["top:hoodie", "carry:box"])
        crop, system, user = attrs.call_args.args
        self.assertEqual((system, user), ("SYS person", "Describe PERSON"))
        self.assertEqual(attrs.call_args.kwargs, {"kind": "person", "camera": None})
        self.assertEqual(crop.shape[:2], (130, 52))  # 40x100 box + 15 % margin, clipped at 200

    def test_vehicle_prompt_without_person(self):
        _labels, attrs = self._attrs([("truck", 0.9, (10, 10, 100, 50))])
        self.assertEqual(attrs.call_args.args[1], "SYS vehicle")

    _CAR_AND_PERSON = [("car", 0.9, (10, 20, 100, 50)), ("person", 0.9, (200, 40, 40, 100))]

    def test_session_main_object_picks_the_prompt_and_box(self):
        # A person walking past a vehicle session must not get the person prompt.
        _labels, attrs = self._attrs(self._CAR_AND_PERSON, main="vehicle")
        crop, system, _user = attrs.call_args.args
        self.assertEqual((system, attrs.call_args.kwargs), ("SYS vehicle", {"kind": "vehicle", "camera": None}))
        self.assertEqual(crop.shape[:2], (65, 125))  # 100x50 car box + 15 % margin, clipped at 0
        _labels, attrs = self._attrs(self._CAR_AND_PERSON, main="person")
        self.assertEqual(attrs.call_args.args[1], "SYS person")
        self.assertEqual(attrs.call_args.args[0].shape[:2], (130, 52))

    def test_main_object_not_in_frame_gives_no_labels(self):
        labels, attrs = self._attrs([("person", 0.9, (200, 40, 40, 100))], main="vehicle")
        self.assertEqual(labels, [])
        attrs.assert_not_called()

    def test_request_box_is_cropped_without_the_detector(self):
        _labels, attrs = self._attrs(self._CAR_AND_PERSON, main="vehicle",
                                     box=(300.0, 100.0, 60.0, 40.0))
        self.assertEqual(attrs.call_args.args[0].shape[:2], (52, 78))  # 60x40 + 15 % margin

    def test_off_by_default_and_without_prompt(self):
        labels, attrs = self._attrs([("person", 0.9, (200, 40, 40, 100))], env="0")
        self.assertEqual(labels, [])
        attrs.assert_not_called()
        labels, attrs = self._attrs([("dog", 0.9, (200, 40, 40, 100))])  # no animal prompt
        self.assertEqual(labels, [])
        attrs.assert_not_called()


class TestPgPasswordPlan(unittest.TestCase):
    """changeUserPassword: the rotated password must reach psql, never argv."""

    def _plan(self, env, platform, euid=1000, which=None):
        clean = {k: v for k, v in os.environ.items() if not k.startswith("DIYKEY_PG")}
        clean.update(env)
        with mock.patch.dict(os.environ, clean, clear=True), \
                mock.patch.object(pg_access.sys, "platform", platform), \
                mock.patch.object(pg_access.os, "geteuid", return_value=euid), \
                mock.patch.object(pg_access.shutil, "which", side_effect=which):
            return actions._pg_password_plan("s3cret")

    def test_macos_instance_socket(self):
        cmd, sql = self._plan({"DIYKEY_PG_SOCKET": "/tmp/pg"}, "darwin", which=lambda n: None)
        self.assertEqual(cmd[0], "/opt/homebrew/opt/postgresql@17/bin/psql")
        self.assertEqual(cmd[cmd.index("-h") + 1], "/tmp/pg")
        self.assertIn("ALTER ROLE \"unifi-protect\" PASSWORD 's3cret'", sql)
        self.assertNotIn("s3cret", " ".join(cmd))  # ps would show it

    def test_linux_root_uses_the_system_socket_as_postgres(self):
        cmd, sql = self._plan({}, "linux", euid=0, which=lambda n: {
            "psql": "/usr/bin/psql", "runuser": "/usr/sbin/runuser"}.get(n))
        self.assertEqual(cmd[:4], ["/usr/sbin/runuser", "-u", "postgres", "--"])
        self.assertEqual(cmd[4], "/usr/bin/psql")
        self.assertEqual(cmd[cmd.index("-h") + 1], "/var/run/postgresql")
        self.assertIn("PASSWORD 's3cret'", sql)

    def test_no_postgres_configured(self):
        cmd, reason = self._plan({}, "darwin")
        self.assertIsNone(cmd)
        self.assertIn("DIYKEY_PG_SOCKET", reason)

    def test_psql_error_does_not_log_the_password(self):
        completed = mock.MagicMock(returncode=1,
                                   stderr="ERROR: ALTER ROLE ... PASSWORD 'not-a-real-password'")
        with mock.patch.object(actions, "_pg_password_plan",
                               return_value=(["psql"], "ALTER ROLE ...")), \
                mock.patch.object(subprocess, "run", return_value=completed), \
                mock.patch.object(ucp4_client.log, "warning") as warning, \
                mock.patch.object(ucp4_client.log, "info"):
            actions._apply_pg_password("not-a-real-password")
        rendered = " ".join(str(c) for c in warning.call_args_list)
        self.assertNotIn("not-a-real-password", rendered)

    def test_embedded_quote_is_doubled(self):
        with mock.patch.dict(os.environ, {"DIYKEY_PG_SOCKET": "/tmp/pg"}, clear=False), \
                mock.patch.object(pg_access.sys, "platform", "darwin"):
            _, sql = actions._pg_password_plan("a'b")
        self.assertIn("PASSWORD 'a''b'", sql)


class TestSupportInfo(unittest.TestCase):
    """getSupportInfo: Protect 7.3.74 accepts only a Buffer or string, never an object."""

    DEVICE = {"mac_nosep": "fcecdaaabbcc", "type": "UP-AI-KEY", "version": "2.2.6",
              "device_id": "d", "ip": "192.0.2.18", "sysid": "0xa5f0"}

    def _reply(self):
        with mock.patch.object(actions, "collect_system_metrics",
                               return_value={"cpu": {"load": 1.0}}):
            return actions.handle_action({"action": "getSupportInfo"}, {}, self.DEVICE)

    def test_reply_is_raw_bytes_not_an_object(self):
        reply = self._reply()
        self.assertIsInstance(reply, bytes)
        self.assertNotIn("getSupportInfo", actions.ACK_ONLY_ACTIONS)
        record = wire.pack_record(wire.RECORD_TYPE_BODY, reply)
        self.assertEqual(record[1], wire.RECORD_FORMAT_RAW)

    def test_archive_holds_the_diagnostics(self):
        with tarfile.open(fileobj=io.BytesIO(self._reply()), mode="r:gz") as tar:
            self.assertEqual(tar.getnames(), ["diy-key-support.json"])
            info = json.load(tar.extractfile("diy-key-support.json"))
        self.assertEqual(info["sysid"], "0xa5f0")
        self.assertIn("featureFlags", info)
        self.assertEqual(info["systemMetrics"], {"cpu": {"load": 1.0}})

    def test_secrets_are_redacted(self):
        with mock.patch.object(task_queue, "task_queue_stats",
                               return_value={"note": 'token: abcdefghijklmnop'}):
            reply = self._reply()
        with tarfile.open(fileobj=io.BytesIO(reply), mode="r:gz") as tar:
            text = tar.extractfile("diy-key-support.json").read().decode()
        self.assertNotIn("abcdefghijklmnop", text)


if __name__ == "__main__":
    unittest.main()
