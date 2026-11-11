# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for ucp4_client.py: wire framing, state and RPC handlers."""
import base64
import concurrent.futures
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import wave
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_ROOT, os.path.join(_ROOT, "stage3_wss")):
    if p not in sys.path:
        sys.path.insert(0, p)

import ucp4_client  # noqa: E402
import pg_access  # noqa: E402
from core import config  # noqa: E402

# The service environment must not leak into tests; each test sets what it needs.
for _key in [k for k in os.environ if k.startswith("DIYKEY_")]:
    os.environ.pop(_key, None)


class TestPackRecord(unittest.TestCase):
    def test_header_shape(self):
        rec = ucp4_client.pack_record(3, {"a": 1})
        rtype, rec_format, compressed, reserved, length = struct.unpack(">BBBBI", rec[:8])
        self.assertEqual((rtype, rec_format, compressed, reserved), (3, 1, 0, 0))
        self.assertEqual(length, len(rec) - 8)
        self.assertEqual(json.loads(rec[8:]), {"a": 1})

    def test_u32_length_survives_large_payload(self):
        payload = {"blob": "x" * 70000}
        rec = ucp4_client.pack_record(2, payload)
        self.assertEqual(struct.unpack(">I", rec[4:8])[0], len(rec) - 8)
        self.assertEqual(ucp4_client.unpack_all_records(rec)[0][2], payload)

    def test_raw_body_format(self):
        blob = bytes(range(256)) * 400
        rec = ucp4_client.pack_record(2, blob)
        rtype, rec_format, _c, _r, length = struct.unpack(">BBBBI", rec[:8])
        self.assertEqual((rtype, rec_format, length), (2, 3, len(blob)))
        self.assertEqual(rec[8:], blob)
        self.assertEqual(ucp4_client.unpack_all_records(rec)[0][2], {"_raw_bytes": blob})

    def test_pack_message_head_then_body(self):
        data = ucp4_client.pack_message({"h": 1}, {"b": 2})
        recs = ucp4_client.unpack_all_records(data)
        self.assertEqual([r[0] for r in recs], [1, 2])
        self.assertEqual([r[2] for r in recs], [{"h": 1}, {"b": 2}])


class TestUnpack(unittest.TestCase):
    def test_multiple_and_trailing(self):
        data = (ucp4_client.pack_record(1, {"x": "y"})
                + ucp4_client.pack_record(2, {"n": 42})
                + b"\x01\x02\x03")
        recs = ucp4_client.unpack_all_records(data)
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[1][2], {"n": 42})

    def test_non_json_payload_is_raw(self):
        body = b"not json"
        data = struct.pack(">BBBBI", 7, 1, 0, 0, len(body)) + body
        self.assertEqual(ucp4_client.unpack_all_records(data), [(7, 1, {"_raw": "not json"})])

    def test_empty(self):
        self.assertEqual(ucp4_client.unpack_all_records(b""), [])


class _StateDirTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)
        self._orig_state = ucp4_client.STATE_DIR
        self._orig_file = ucp4_client.ADOPT_STATE_FILE
        ucp4_client.STATE_DIR = self.d
        ucp4_client.ADOPT_STATE_FILE = os.path.join(self.d, "adopt_state.json")
        self.addCleanup(self._restore)

    def _restore(self):
        ucp4_client.STATE_DIR = self._orig_state
        ucp4_client.ADOPT_STATE_FILE = self._orig_file

    def _adopt(self, token="tok", extra=None):
        config.write_adopt_state(self.d, {"hosts": ["192.0.2.5:7442"], "token": token,
                                          **(extra or {})})


class TestHandleAction(_StateDirTest):
    DEVICE = {
        "mac_nosep": "fcecdaaabbcc",
        "type": "UP-AI-KEY",
        "version": "2.2.6",
        "device_id": "00000000-0000-4000-8000-000000000001",
        "ip": "192.0.2.9",
    }

    def _call(self, action, body=None):
        return ucp4_client.handle_action({"action": action}, body or {}, dict(self.DEVICE))

    def test_get_info_shape(self):
        self._adopt()
        reply = ucp4_client.handle_action(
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
                     "supportReverification", "supportPoseEstimation", "supportPersonReId"):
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
                     "supportReverification", "supportPersonReId"):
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
        self.addCleanup(setattr, ucp4_client, "_ai_mode", "basic")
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
        self.addCleanup(ucp4_client._ai_settings.clear)
        self.assertFalse(ucp4_client.ai_setting_enabled("enableFaceRecognize"))
        self.assertTrue(ucp4_client.ai_setting_enabled("enableFaceRecognize", default=True))
        reply = self._call("changeAiInferAgentSettings", {
            "deepModeSupported": True, "enableFaceRecognize": True,
            "enableLprRecognize": False, "enableRAM": True, "region": "CA"})
        self.assertEqual(reply, {})
        self.assertTrue(ucp4_client.ai_setting_enabled("enableFaceRecognize"))
        self.assertFalse(ucp4_client.ai_setting_enabled("enableLprRecognize", default=True))
        self.assertEqual(ucp4_client._ai_mode, "basic")
        self._call("changeAiInferAgentSettings", {"enableLprRecognize": True})
        self.assertTrue(ucp4_client.ai_setting_enabled("enableLprRecognize"))
        self.assertTrue(ucp4_client.ai_setting_enabled("enableFaceRecognize"))

    def test_change_password_without_pg_socket(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DIYKEY_PG_SOCKET", None)
            self.assertEqual(self._call("changeUserPassword", {"username": "ui", "passwordOld": "a", "passwordNew": "b"}), {})

    def test_pg_password_connects_as_cluster_owner(self):
        # Under the root daemon psql's default role would be "root", which doesn't exist.
        run = mock.Mock(return_value=mock.Mock(returncode=0, stderr=""))
        with mock.patch.dict(os.environ, {"DIYKEY_PG_SOCKET": "/pg", "DIYKEY_PG_USER": "owner"}), \
                mock.patch.object(ucp4_client.shutil, "which", return_value=None), \
                mock.patch.object(ucp4_client.subprocess, "run", run):
            ucp4_client._apply_pg_password("new")
        argv = run.call_args.args[0]
        self.assertEqual(argv[argv.index("-U") + 1], "owner")

    def test_pg_password_root_uses_runuser(self):
        # As root with runuser available, peer auth runs as the PG OS user; -U is neither
        # needed nor accepted there, so the argv must be runuser -u owner -- psql ...
        run = mock.Mock(return_value=mock.Mock(returncode=0, stderr=""))
        with mock.patch.dict(os.environ, {"DIYKEY_PG_SOCKET": "/pg", "DIYKEY_PG_USER": "owner"}), \
                mock.patch.object(ucp4_client.os, "geteuid", return_value=0), \
                mock.patch.object(ucp4_client.shutil, "which", return_value="/usr/sbin/runuser"), \
                mock.patch.object(ucp4_client.subprocess, "run", run):
            ucp4_client._apply_pg_password("new")
        argv = run.call_args.args[0]
        self.assertEqual(argv[:4], ["/usr/sbin/runuser", "-u", "owner", "--"])
        self.assertNotIn("-U", argv)

    def test_pg_password_default_role_without_owner(self):
        run = mock.Mock(return_value=mock.Mock(returncode=0, stderr=""))
        env = {k: v for k, v in os.environ.items() if k != "DIYKEY_PG_USER"}
        env["DIYKEY_PG_SOCKET"] = "/pg"
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(ucp4_client.subprocess, "run", run):
            ucp4_client._apply_pg_password("new")
        self.assertNotIn("-U", run.call_args.args[0])

    def test_task_queue_shape(self):
        with mock.patch.object(ucp4_client, "_task_stats", dict.fromkeys(
                ("queued", "queued_ram", "running", "running_ram", "dropped"), 0)):
            reply = self._call("getTaskQueueInfo")
        self.assertEqual(set(reply), {
            "UI_AUDIO_RAM", "UI_AUTO_FACE_ENHANCE", "UI_AUTO_RAM", "UI_AUTO_STT",
            "UI_MANUAL_FACE_ENHANCE", "UI_TASK_NUM", "UI_AUTO_FACE_RECOGNITION",
            "UI_AUTO_LPR_RECOGNITION", "UI_TASK_FAST_LANE"})
        self.assertTrue(all(v == 0 for v in reply.values()))

    def test_task_queue_reports_true_depth(self):
        stats = {"queued": 3, "queued_ram": 2, "running": 1, "running_ram": 1, "dropped": 0}
        with mock.patch.object(ucp4_client, "_task_stats", stats):
            reply = self._call("getTaskQueueInfo")
        self.assertEqual(reply["UI_TASK_NUM"], 4)
        self.assertEqual(reply["UI_AUTO_RAM"], 3)
        self.assertEqual(reply["UI_AUDIO_RAM"], 0)

    def test_task_queue_face_lpr_fast_lane(self):
        stats = {"queued": 3, "queued_ram": 3, "queued_face": 2, "running": 1, "running_ram": 1,
                 "running_face": 1, "running_lpr": 1, "dropped": 0}
        with mock.patch.object(ucp4_client, "_task_stats", stats), \
                mock.patch.object(ucp4_client, "_fast_lane", 2):
            reply = self._call("getTaskQueueInfo")
        self.assertEqual((reply["UI_AUTO_FACE_RECOGNITION"], reply["UI_AUTO_LPR_RECOGNITION"],
                          reply["UI_TASK_FAST_LANE"]), (3, 1, 2))

    def test_recognize_counts_face_group(self):
        submit = mock.Mock()
        body = {"personMeta": [{"ts": 1, "roi": {"coord": [1, 2, 3, 4]}}]}
        env = {"DIYKEY_FACE": "1"}
        ucp4_client._ai_settings.update(enableFaceRecognize=True)
        self.addCleanup(ucp4_client._ai_settings.clear)
        with mock.patch.dict(os.environ, env or {}), mock.patch.object(ucp4_client, "_submit_task", submit):
            ucp4_client.handle_action({"action": "recognizeKeyFrames"}, body,
                                      {"console_host": "h", "mac_nosep": "m"})
        self.assertEqual(submit.call_args.kwargs["extra_groups"], ("face",))

    def test_get_info_sysid_uptime_storage(self):
        reply = ucp4_client.handle_action(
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
        ucp4_client._ai_settings.update({"enableRAM": True, "enableSTT": False,
                                         "enableLprRecognize": True,
                                         "enableFaceRecognize": False})
        self.addCleanup(ucp4_client._ai_settings.clear)
        with mock.patch.object(ucp4_client, "collect_system_metrics", return_value=raw):
            reply = self._call("systemMetrics")
        self.assertEqual(reply["aiFeatureMetrics"], {
            "person-reverification": 1.1, "vehicle-reverification": 1.1,
            "animal-reverification": 1.1, "object-indexing": 7.5,
            "ai-summary": 12.5, "lpr-legacy": 1.2})

    def test_system_metrics_are_fractions(self):
        # aikey_monitor.py averages 1 s samples and sends avg/100 (CPU/GPU) and used/tot.
        raw = {"cpu": {"load": 25.0}, "gpu": {"load": None}, "npu": {"load": 90.0},
               "ram": {"totalKilobytes": 1000, "availableKilobytes": 250}}
        with mock.patch.object(ucp4_client, "collect_system_metrics", return_value=raw):
            metrics = {m["name"]: m["value"] for m in self._call("systemMetrics")["systemMetrics"]}
        self.assertEqual(metrics, {"CPU": 0.25, "GPU": 0.0, "Memory": 0.75})

    def test_system_metrics_prefers_averaged_memory(self):
        raw = {"cpu": {"load": 25.0}, "gpu": {"load": 0.0},
               "ram": {"totalKilobytes": 1000, "availableKilobytes": 100,
                       "usedFraction": 0.5}}
        with mock.patch.object(ucp4_client, "collect_system_metrics", return_value=raw):
            metrics = {m["name"]: m["value"] for m in self._call("systemMetrics")["systemMetrics"]}
        # total-available would be 0.9; the sampler's block average must win.
        self.assertEqual(metrics, {"CPU": 0.25, "GPU": 0.0, "Memory": 0.5})

    def test_ack_only_actions_reply_empty_and_log_once(self):
        ucp4_client._ack_only_logged.discard("sshService")
        self.addCleanup(ucp4_client._ack_only_logged.discard, "sshService")
        with self.assertLogs("ucp4-client", "INFO") as cm:
            self.assertEqual(self._call("sshService"), {})
            self.assertEqual(self._call("sshService"), {})
        self.assertEqual(sum("ack-only" in m for m in cm.output), 1)
        for action in ucp4_client.ACK_ONLY_ACTIONS:
            self.assertEqual(self._call(action), {}, action)
        self.assertNotIn("factoryReset", ucp4_client.ACK_ONLY_ACTIONS)
        self.assertNotIn("restoreDefault", ucp4_client.ACK_ONLY_ACTIONS)
        self.assertNotIn("reboot", ucp4_client.ACK_ONLY_ACTIONS)

    def test_speech_to_text_is_not_acknowledged(self):
        with mock.patch.dict(os.environ, {"DIYKEY_STT": "off"}), \
                self.assertRaises(ucp4_client.ActionError) as cm:
            self._call("speechToText", {"camera": "cam1"})
        self.assertEqual(cm.exception.code, ucp4_client.UNKNOWN_ACTION_CODE)

    def test_feature_flags_tts_follows_stt(self):
        self.assertEqual(self._flags()["supportTts"], {"enabled": False, "version": "v1"})
        self.assertFalse(self._flags(DIYKEY_STT="off")["supportTts"]["enabled"])
        url = "http://127.0.0.1:8001/v3/audio/transcriptions"
        self.assertTrue(self._flags(DIYKEY_STT="openai", DIYKEY_STT_URL=url)
                        ["supportTts"]["enabled"])

    def test_feature_flags_tts_needs_a_server_url(self):
        # Accepted without a server, every speechToText task would wait out Protect's timeout.
        ucp4_client.speech_to_text._warned.clear()
        self.addCleanup(ucp4_client.speech_to_text._warned.clear)
        with self.assertLogs("diykey.stt", "WARNING") as logs:
            for url in ("", "127.0.0.1:8001/v3/audio/transcriptions"):
                for _ in range(2):
                    self.assertFalse(self._flags(DIYKEY_STT="openai", DIYKEY_STT_URL=url)
                                     ["supportTts"]["enabled"], url)
        self.assertEqual(len(logs.records), 2, logs.output)  # once per setting
        with mock.patch.dict(os.environ, {"DIYKEY_STT": "openai", "DIYKEY_STT_URL": ""}), \
                self.assertRaises(ucp4_client.ActionError) as cm:
            self._call("speechToText", {"camera": "cam1"})
        self.assertEqual(cm.exception.code, ucp4_client.UNKNOWN_ACTION_CODE)

    def test_reboot_requests_a_real_restart(self):
        device = {**self.DEVICE, "ws": mock.Mock()}
        with mock.patch.object(ucp4_client, "_request_restart") as restart:
            self.assertEqual(ucp4_client.handle_action({"action": "reboot"}, {}, device), {})
        restart.assert_called_once()

    def test_reboot_replies_before_the_socket_closes(self):
        ws = mock.Mock()
        device = {**self.DEVICE, "ws": ws}
        with mock.patch.object(ucp4_client.threading, "Thread") as thread:
            self.assertEqual(ucp4_client.handle_action({"action": "reboot"}, {}, device), {})
        ws.close.assert_not_called()
        thread.return_value.start.assert_called_once()

    def test_unknown_action_is_an_error(self):
        with self.assertLogs("ucp4-client", "WARNING"), \
                self.assertRaises(ucp4_client.ActionError) as cm:
            self._call("playTts")
        self.assertEqual((cm.exception.code, cm.exception.message),
                         (-95, "Unknown action: playTts"))

    def test_consume_sends_error_head_for_unknown_action(self):
        sent = []
        frames = [ucp4_client.pack_message(
            {"type": "request", "action": "bogus", "id": "r1"}, {})]
        ws = mock.Mock(send=sent.append)
        ws.__iter__ = lambda self: iter(frames)
        with self.assertLogs("ucp4-client", "WARNING"):
            ucp4_client._consume(ws, dict(self.DEVICE))
        head, body = (r[2] for r in ucp4_client.unpack_all_records(sent[0]))
        self.assertEqual((head["id"], head["type"], head["errorCode"], head["error"]),
                         ("r1", "response", -95, "Unknown action: bogus"))
        self.assertEqual(body, {})

    def test_feature_flags_reverification_follows_ram_model(self):
        self.assertTrue(self._flags()["supportReverification"]["enabled"])
        self.assertTrue(self._flags(DIYKEY_RAM_MODEL="/m.onnx")["supportReverification"]["enabled"])
        self.assertFalse(self._flags(DIYKEY_RAM_MODEL="")["supportReverification"]["enabled"])

    def test_feature_flags_mtls_and_locate(self):
        flags = self._flags()
        self.assertEqual(flags["supportAiProcessorInternalMtls"], {"enabled": True, "version": "v1"})
        self.assertIs(flags["supportLocate"], False)


class TestTaskQueue(unittest.TestCase):
    """The bounded recognizeKeyFrames/RequestAI pool (replaces a thread per task)."""

    def setUp(self):
        self._orig = (ucp4_client._task_q, dict(ucp4_client._task_stats))
        ucp4_client._task_q = None
        for k in ucp4_client._task_stats:
            ucp4_client._task_stats[k] = 0
        self.addCleanup(self._restore)

    def _drain(self, *gates):
        # Release gated tasks and wait for the workers to finish them, so none outlives
        # the test and decrements the counters after _restore/the next setUp zeroed them.
        import time
        for g in gates:
            g.set()
        q = ucp4_client._task_q
        for _ in range(1000):
            st = ucp4_client.task_queue_stats()
            if (q is None or q.empty()) and st["queued"] <= 0 and st["running"] == 0:
                break
            time.sleep(0.01)

    def _restore(self):
        ucp4_client._task_q = self._orig[0]
        ucp4_client._task_stats.clear()
        ucp4_client._task_stats.update(self._orig[1])

    def _env(self, **kw):
        return mock.patch.dict(os.environ, {k: str(v) for k, v in kw.items()})

    def test_runs_in_order_and_counts_running(self):
        import threading
        gate, seen, started = threading.Event(), [], threading.Event()
        self.addCleanup(self._drain, gate)

        def task(n):
            started.set()
            gate.wait(5)
            seen.append(n)

        with self._env(DIYKEY_TASK_WORKERS=1, DIYKEY_TASK_QUEUE_MAX=10):
            ucp4_client._submit_task("recognizeKeyFrames", task, (1,), ram=True)
            self.assertTrue(started.wait(5))
            ucp4_client._submit_task("RequestAI", task, (2,))
            ucp4_client._submit_task("recognizeKeyFrames", task, (3,), ram=True)
            stats = ucp4_client.task_queue_stats()
            self.assertEqual((stats["running"], stats["running_ram"]), (1, 1))
            self.assertEqual((stats["queued"], stats["queued_ram"]), (2, 1))
            gate.set()
            for _ in range(500):
                if len(seen) == 3 and ucp4_client.task_queue_stats()["running"] == 0:
                    break
                import time
                time.sleep(0.01)
        self.assertEqual(seen, [1, 2, 3])
        self.assertEqual(ucp4_client.task_queue_stats()["queued"], 0)

    def test_full_queue_drops_with_warning(self):
        import threading
        gate, started = threading.Event(), threading.Event()
        self.addCleanup(self._drain, gate)

        def block():
            started.set()
            gate.wait(5)

        with self._env(DIYKEY_TASK_WORKERS=1, DIYKEY_TASK_QUEUE_MAX=2):
            ucp4_client._submit_task("RequestAI", block, ())
            self.assertTrue(started.wait(5))
            self.assertTrue(ucp4_client._submit_task("RequestAI", block, ()))
            self.assertTrue(ucp4_client._submit_task("RequestAI", block, ()))
            with self.assertLogs("ucp4-client", "WARNING") as cm:
                self.assertFalse(ucp4_client._submit_task("recognizeKeyFrames", block, (),
                                                          ram=True))
        self.assertIn("queue full", cm.output[0])
        stats = ucp4_client.task_queue_stats()
        self.assertEqual((stats["queued"], stats["queued_ram"], stats["dropped"]), (2, 0, 1))

    def test_stale_task_is_discarded(self):
        import queue
        q = queue.Queue()
        ran = []
        ucp4_client._task_stats.update(queued=1, queued_ram=1)
        q.put((ucp4_client.time.monotonic() - 1000, "recognizeKeyFrames",
               lambda: ran.append(1), (), True))

        def stop(*_a, **_k):
            raise SystemExit  # ends the worker loop once the queue is empty

        with self._env(DIYKEY_TASK_DROP_AGE_S=900), \
                mock.patch.object(q, "get", side_effect=[q.get_nowait(), SystemExit]), \
                self.assertLogs("ucp4-client", "WARNING") as cm:
            with self.assertRaises(SystemExit):
                ucp4_client._task_worker(q)
        self.assertEqual(ran, [])
        self.assertIn("dropped", cm.output[0])
        stats = ucp4_client.task_queue_stats()
        self.assertEqual((stats["queued"], stats["queued_ram"], stats["running"],
                          stats["dropped"]), (0, 0, 0, 1))

    def test_failing_task_does_not_kill_worker(self):
        import queue
        q = queue.Queue()
        ran = []
        ucp4_client._task_stats.update(queued=2)
        q.put((ucp4_client.time.monotonic(), "RequestAI", lambda: 1 / 0, (), False))
        q.put((ucp4_client.time.monotonic(), "RequestAI", lambda: ran.append(1), (), False))
        items = [q.get_nowait(), q.get_nowait(), SystemExit]
        with mock.patch.object(q, "get", side_effect=items), \
                self.assertLogs("ucp4-client", "ERROR"):
            with self.assertRaises(SystemExit):
                ucp4_client._task_worker(q)
        self.assertEqual(ran, [1])
        self.assertEqual(ucp4_client.task_queue_stats()["running"], 0)

    def test_completion_and_failure_counted_once_per_task(self):
        import queue
        q = queue.Queue()
        ucp4_client._task_stats.update(queued=3)
        now = ucp4_client.time.monotonic()
        q.put((now, "recognizeKeyFrames", lambda: None, (), ("ram", "face")))
        q.put((now, "RequestAI", lambda: 1 / 0, (), False))
        q.put((now, "speechToText", lambda: None, (), ("stt",)))
        items = [q.get_nowait(), q.get_nowait(), q.get_nowait(), SystemExit]
        stats = ucp4_client.task_queue_stats()
        self.assertEqual((stats["completed"], stats["failed"]), (0, 0))
        with mock.patch.object(q, "get", side_effect=items), \
                self.assertLogs("ucp4-client", "ERROR"):
            with self.assertRaises(SystemExit):
                ucp4_client._task_worker(q)
        stats = ucp4_client.task_queue_stats()
        self.assertEqual((stats["completed"], stats["failed"]), (2, 1))
        self.assertEqual((stats["completed_ram"], stats["completed_face"]), (1, 1))
        self.assertEqual(stats["completed_stt"], 1)
        for _ in range(3):
            again = ucp4_client.task_queue_stats()
        self.assertEqual((again["completed"], again["failed"]), (2, 1))

    def test_handle_action_queues_instead_of_threading(self):
        submit = mock.Mock(return_value=True)
        device = {"console_host": "192.0.2.5", "mac_nosep": "fcecdaaabbcc"}
        with mock.patch.object(ucp4_client, "_submit_task", submit):
            self.assertEqual(ucp4_client.handle_action(
                {"action": "recognizeKeyFrames"}, {"event": "e1"}, device), {})
            ucp4_client.handle_action({"action": "RequestAI"}, {"resUrl": "x"}, device)
        (kind1, fn1, _a1), kw1 = submit.call_args_list[0]
        self.assertEqual((kind1, fn1, kw1), ("recognizeKeyFrames",
                                             ucp4_client._handle_recognize, {"ram": True}))
        (kind2, fn2, _a2), kw2 = submit.call_args_list[1]
        self.assertEqual((kind2, fn2, kw2), ("RequestAI", ucp4_client._post_request_ai_result, {}))


class TestPostRecognizeResult(unittest.TestCase):
    """Protect rejects the whole multipart if any JSON part fails its schema or the eventIds
    differ (M/761379:343-375)."""

    def _post(self, **kw):
        post = mock.Mock(return_value=mock.Mock(status_code=200, text="{}"))
        with mock.patch.object(ucp4_client.requests, "post", post):
            ucp4_client._post_recognize_result("192.0.2.5", "fcecdaaabbcc",
                                               "/internal/aiprocessors/recognize-anything",
                                               "cam1", "ev1", **kw)
        return post

    def test_ram_result_posted(self):
        post = self._post(result={"cameraId": "cam1", "eventId": "ev1", "description": "a car"})
        files = post.call_args.kwargs["files"]
        self.assertEqual(set(files), {"ram"})
        name, data, ctype = files["ram"]
        self.assertEqual((name, ctype), ("ram.json", "application/json"))
        self.assertEqual(json.loads(data)["description"], "a car")
        self.assertTrue(post.call_args.args[0].startswith("https://192.0.2.5:7444/"))

    def test_no_placeholder_ram(self):
        # The old placeholder had no description and failed ramInferenceSchema (M/315148).
        post = self._post(parts={"face": {"cameraId": "cam1", "eventId": "ev1", "faces": []}})
        files = post.call_args.kwargs["files"]
        self.assertEqual(set(files), {"face"})

    def test_nothing_to_send_skips_post(self):
        post = self._post()
        post.assert_not_called()
        post = self._post(images={7: b"jpeg"})  # images alone reference nothing
        post.assert_not_called()

    def test_parts_and_images_share_event_id(self):
        post = self._post(result={"eventId": "ev1", "description": "d"},
                          parts={"face": {"eventId": "other"}, "lpr": {"plates": []}, "empty": None},
                          images={7: b"\xff\xd8jpeg", "8": b""})
        files = post.call_args.kwargs["files"]
        self.assertEqual(set(files), {"ram", "face", "lpr", "7"})
        for name in ("ram", "face", "lpr"):
            self.assertEqual(json.loads(files[name][1])["eventId"], "ev1", name)
        self.assertEqual(files["7"], ("7.jpg", b"\xff\xd8jpeg", "image/jpeg"))

    def test_caller_dict_not_mutated(self):
        face = {"eventId": "other"}
        self._post(parts={"face": face})
        self.assertEqual(face, {"eventId": "other"})

    def test_no_res_url(self):
        post = mock.Mock()
        with mock.patch.object(ucp4_client.requests, "post", post):
            ucp4_client._post_recognize_result("h", "m", None, "c", "e", {"description": "d"})
        post.assert_not_called()

    def _post_raising(self, *effects):
        post = mock.Mock(side_effect=list(effects))
        with mock.patch.object(ucp4_client.requests, "post", post), \
                mock.patch.object(ucp4_client.time, "sleep") as sleep, \
                self.assertLogs("ucp4-client", "INFO") as logs:
            ucp4_client._post_recognize_result("h", "m", "/r", "c", "e", {"description": "d"})
        return post, sleep, logs

    def test_long_read_timeout(self):
        post = self._post(result={"eventId": "ev1", "description": "d"})
        self.assertEqual(post.call_args.kwargs["timeout"], (10, 45))

    def test_connection_failure_retried_once(self):
        ok = mock.Mock(status_code=200, text="{}")
        post, sleep, _ = self._post_raising(ucp4_client.requests.ConnectionError("refused"), ok)
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(ucp4_client.RESULT_POST_RETRY_S)

    def test_connection_failure_gives_up_after_the_retry(self):
        err = ucp4_client.requests.ConnectTimeout("slow connect")
        post, _, logs = self._post_raising(err, err)
        self.assertEqual(post.call_count, 2)
        self.assertIn("failed", logs.output[-1])

    def test_read_timeout_not_resent(self):
        # Protect may have saved it and only been slow to answer: a second POST could save twice.
        post, sleep, _ = self._post_raising(ucp4_client.requests.ReadTimeout("slow save"))
        self.assertEqual(post.call_count, 1)
        sleep.assert_not_called()


class TestVersionFromUpdateUri(unittest.TestCase):
    def test_version_from_path(self):
        self.assertEqual(ucp4_client._version_from_update_uri(
            "https://h:7443/internal/update/rk3588/AI-Key/firmware/2.2.8/FCECDA000001"),
            "2.2.8")

    def test_version_from_query(self):
        self.assertEqual(ucp4_client._version_from_update_uri(
            "https://h/x?version=2.2.9&mac=1"),
            "2.2.9")

    def test_empty_uri(self):
        self.assertIsNone(ucp4_client._version_from_update_uri(""))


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
        self.addCleanup(setattr, ucp4_client, "_latest_fw", None)

    def _call(self, action, body=None):
        return ucp4_client.handle_action({"action": action}, body or {}, dict(self.DEVICE))

    def test_update_pins_version_without_ws(self):
        self.assertEqual(self._call("updateFirmware",
            {"uri": "https://h/internal/update/p/AI-Key/firmware/2.2.8/MAC"}), {})
        self.assertEqual(self._call("getInfo")["version"], "2.2.8")

    def test_simulate_update_restarts_the_service(self):
        ws = mock.Mock()
        with mock.patch.object(ucp4_client, "FAKE_UPDATE_S", 0), \
                mock.patch.object(ucp4_client.config, "pin_fw_version"), \
                mock.patch.object(ucp4_client, "_request_restart") as restart:
            ucp4_client._simulate_update(ws, "2.2.8", {}, "mac")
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
        return ucp4_client.handle_action({"action": action}, body or {}, dict(self.DEVICE))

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
        with self.assertLogs("ucp4-client", "WARNING"), \
                self.assertRaises(ucp4_client.ActionError) as cm:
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
            with self.assertLogs("ucp4-client", "WARNING"), \
                    self.assertRaises(ucp4_client.ActionError) as cm:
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
        with mock.patch.object(ucp4_client.config, "write_describe_prompts",
                               side_effect=disk_full), \
                self.assertLogs("ucp4-client", "WARNING"), \
                self.assertRaises(ucp4_client.ActionError) as cm:
            self._call("changeDescribePrompts",
                       {"describePrompts": self._prompts(), "configHash": self.HASH})
        self.assertEqual(cm.exception.code, ucp4_client.IO_ERROR_CODE)
        self.assertNotIn("describeConfigHash", self._call("getInfo")["featureFlags"])

    def test_store_failure_keeps_the_connection(self):
        sent = []
        frames = [ucp4_client.pack_message(
            {"type": "request", "action": action, "id": rid}, body)
            for action, rid, body in (
                ("changeDescribePrompts", "r1",
                 {"describePrompts": self._prompts(), "configHash": self.HASH}),
                ("diskInfo", "r2", {}))]
        ws = mock.Mock(send=sent.append)
        ws.__iter__ = lambda self: iter(frames)
        with mock.patch.object(ucp4_client.config, "write_describe_prompts",
                               side_effect=PermissionError(13, "Permission denied")), \
                self.assertLogs("ucp4-client", "WARNING"):
            ucp4_client._consume(ws, dict(self.DEVICE))
        heads = [ucp4_client.unpack_all_records(m)[0][2] for m in sent]
        self.assertEqual([(h["id"], h["errorCode"]) for h in heads],
                         [("r1", ucp4_client.IO_ERROR_CODE), ("r2", 0)])
        self.assertTrue(heads[0]["error"])

    def test_corrupt_store_reports_no_hash(self):
        with open(os.path.join(self.d, "describe_prompts.json"), "w") as f:
            f.write("{not json")
        self.assertNotIn("describeConfigHash", self._call("getInfo")["featureFlags"])

    def test_answered_without_unknown_action_error(self):
        self.assertIn("changeDescribePrompts", ucp4_client.HANDLED_ACTIONS)
        sent = []
        frames = [ucp4_client.pack_message(
            {"type": "request", "action": "changeDescribePrompts", "id": "r7"},
            {"describePrompts": self._prompts(), "configHash": self.HASH})]
        ws = mock.Mock(send=sent.append)
        ws.__iter__ = lambda self: iter(frames)
        ucp4_client._consume(ws, dict(self.DEVICE))
        head, body = (r[2] for r in ucp4_client.unpack_all_records(sent[0]))
        self.assertEqual((head["id"], head["errorCode"]), ("r7", 0))
        self.assertNotIn("error", head)
        self.assertEqual(body, {})

    def test_factory_reset_forgets_prompts(self):
        self._call("changeDescribePrompts", self._attr_body())
        self.addCleanup(ucp4_client._reset_pending.clear)
        ucp4_client._factory_reset("factoryReset")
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
        self.assertEqual(ucp4_client._describe_prompt_configs(), {})
        self._call("changeDescribePrompts", self._attr_body())
        prompts = ucp4_client._describe_prompt_configs()
        self.assertEqual(prompts["person"]["systemPrompt"], "SYS person")
        self.assertEqual(prompts["vehicle"]["userPrompt"], "Describe VEHICLE")
        self.assertEqual(prompts["person"]["bboxMargin"], 0.15)

    def test_attribute_reader_accepts_decoded_only_layout(self):
        # Protect won't resend while the stored hash matches, so this file must keep working.
        decoded = {"person": {"systemPrompt": "SYS person", "userPrompt": "Describe PERSON"}}
        config.write_describe_prompts(self.d, {"configHash": self.HASH, "prompts": decoded})
        self.assertEqual(ucp4_client._describe_prompt_configs(), decoded)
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
                mock.patch.object(ucp4_client.vlm_describe, "attributes",
                                  return_value=["top:hoodie", "carry:box"]) as attrs:
            return ucp4_client._attribute_labels(tagger, img, main, box, deadline=deadline), attrs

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
            self.assertEqual(attrs.call_args.kwargs, {"kind": "face"})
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
        with self.assertLogs("ucp4-client", "INFO") as logs:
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
        self.assertEqual(attrs.call_args.kwargs, {"kind": "person"})
        self.assertEqual(crop.shape[:2], (130, 52))  # 40x100 box + 15 % margin, clipped at 200

    def test_vehicle_prompt_without_person(self):
        _labels, attrs = self._attrs([("truck", 0.9, (10, 10, 100, 50))])
        self.assertEqual(attrs.call_args.args[1], "SYS vehicle")

    _CAR_AND_PERSON = [("car", 0.9, (10, 20, 100, 50)), ("person", 0.9, (200, 40, 40, 100))]

    def test_session_main_object_picks_the_prompt_and_box(self):
        # A person walking past a vehicle session must not get the person prompt.
        _labels, attrs = self._attrs(self._CAR_AND_PERSON, main="vehicle")
        crop, system, _user = attrs.call_args.args
        self.assertEqual((system, attrs.call_args.kwargs), ("SYS vehicle", {"kind": "vehicle"}))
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


class TestAdoptStateWait(_StateDirTest):
    def test_returns_existing_state(self):
        self._adopt()
        state = ucp4_client.wait_for_adopt_state(None, poll_interval=0.01, fallback_after=0.01)
        self.assertEqual(state["token"], "tok")

    def test_falls_back_when_adopted_without_hosts(self):
        config.write_adopt_state(self.d, {"token": "t"})
        state = ucp4_client.wait_for_adopt_state("192.0.2.5:7442", poll_interval=0.01,
                                                fallback_after=0.02)
        self.assertEqual(state, {"hosts": ["192.0.2.5:7442"], "token": None})

    def test_no_fallback_when_state_empty(self):
        config.clear_adopt_state(self.d)
        calls = []
        real_sleep = ucp4_client.time.sleep
        def sleep(t):
            calls.append(t)
            if len(calls) > 5:
                config.write_adopt_state(self.d,
                                         {"hosts": ["1.2.3.4:7442"], "token": "n"})
            real_sleep(0)
        with mock.patch.object(ucp4_client.time, "sleep", sleep):
            state = ucp4_client.wait_for_adopt_state("192.0.2.5:7442", poll_interval=0.01,
                                                    fallback_after=0.02)
        self.assertEqual(state["hosts"], ["1.2.3.4:7442"])

    def test_factory_reset_clears_state_and_closes(self):
        self._adopt()
        ucp4_client._used_tokens.add("tok")
        self.addCleanup(ucp4_client._reset_pending.clear)
        nl = mock.Mock()
        with mock.patch.object(ucp4_client, "_nl_ws", nl):
            for action in ("factoryReset", "restoreDefault"):
                self._adopt()
                self.assertEqual(ucp4_client.handle_action(
                    {"action": action}, {}, {}), {})
                self.assertFalse(config.is_adopted(self.d))
        self.assertEqual(ucp4_client._used_tokens, set())
        self.assertTrue(ucp4_client._reset_pending.is_set())
        nl.close.assert_called()

    def test_consume_closes_after_factory_reset_reply(self):
        self._adopt()
        sent = []
        ws = mock.MagicMock()
        ws.__iter__.return_value = iter([ucp4_client.pack_message(
            {"type": "request", "action": "factoryReset", "id": "r1"}, {})])
        ws.send.side_effect = sent.append
        ucp4_client._consume(ws, {})
        self.assertEqual(len(sent), 1)
        ws.close.assert_called_once()
        self.assertFalse(config.is_adopted(self.d))


class TestPgPasswordPlan(unittest.TestCase):
    """changeUserPassword: the rotated password must reach psql, never argv."""

    def _plan(self, env, platform, euid=1000, which=None):
        clean = {k: v for k, v in os.environ.items() if not k.startswith("DIYKEY_PG")}
        clean.update(env)
        with mock.patch.dict(os.environ, clean, clear=True), \
                mock.patch.object(pg_access.sys, "platform", platform), \
                mock.patch.object(pg_access.os, "geteuid", return_value=euid), \
                mock.patch.object(pg_access.shutil, "which", side_effect=which):
            return ucp4_client._pg_password_plan("s3cret")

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
        with mock.patch.object(ucp4_client, "_pg_password_plan",
                               return_value=(["psql"], "ALTER ROLE ...")), \
                mock.patch.object(ucp4_client.subprocess, "run", return_value=completed), \
                mock.patch.object(ucp4_client.log, "warning") as warning, \
                mock.patch.object(ucp4_client.log, "info"):
            ucp4_client._apply_pg_password("not-a-real-password")
        rendered = " ".join(str(c) for c in warning.call_args_list)
        self.assertNotIn("not-a-real-password", rendered)

    def test_embedded_quote_is_doubled(self):
        with mock.patch.dict(os.environ, {"DIYKEY_PG_SOCKET": "/tmp/pg"}, clear=False), \
                mock.patch.object(pg_access.sys, "platform", "darwin"):
            _, sql = ucp4_client._pg_password_plan("a'b")
        self.assertIn("PASSWORD 'a''b'", sql)


class _Stop(Exception):
    pass


class TestNoGuid(unittest.TestCase):
    """Protect resolves the AI Key's product guid from UIDB only for a device without one."""

    DEVICE = {"mac_nosep": "fcecdaaabbcc", "type": "UP-AI-KEY", "version": "2.2.6",
              "device_id": "d", "ip": "192.0.2.18", "sysid": "0xa5f0"}

    def test_connect_headers_have_no_guid(self):
        with mock.patch.object(ucp4_client, "build_ssl_context"), \
                mock.patch.object(ucp4_client, "connect", side_effect=_Stop) as connect:
            with self.assertRaises(_Stop):
                ucp4_client.run("192.0.2.1", 7442, "tok", True, dict(self.DEVICE))
        headers = connect.call_args.kwargs["additional_headers"]
        self.assertEqual(headers["X-Sysid"], "0xa5f0")
        self.assertNotIn("x-guid", {k.lower() for k in headers})

    def test_old_guid_flag_is_accepted(self):
        # Older systemd units and launchd plists still pass --guid.
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        for name in ("STATE_DIR", "ADOPT_STATE_FILE", "CERT_PATH", "KEY_PATH"):
            self.addCleanup(setattr, ucp4_client, name, getattr(ucp4_client, name))
        self.addCleanup(setattr, ucp4_client.clip_embed, "CACHE_DIR",
                        ucp4_client.clip_embed.CACHE_DIR)
        argv = ["ucp4_client.py", "--iface", "eth0", "--mac", "FC:EC:DA:00:00:01",
                "--state-dir", d, "--guid", "00000000-0000-4000-8000-000000000002"]
        with mock.patch.object(ucp4_client.config, "load_config_and_logging",
                               return_value=dict(config.DEFAULTS)), \
                mock.patch.object(ucp4_client.config, "resolve_ip", return_value="192.0.2.18"), \
                mock.patch.object(ucp4_client, "advanced_alarm_gaps", side_effect=_Stop), \
                mock.patch.object(ucp4_client.sys, "argv", argv):
            with self.assertRaises(_Stop):  # parsed past argparse, so --guid was accepted
                ucp4_client.main()


class TestSupportInfo(unittest.TestCase):
    """getSupportInfo: Protect 7.3.74 accepts only a Buffer or string, never an object."""

    DEVICE = {"mac_nosep": "fcecdaaabbcc", "type": "UP-AI-KEY", "version": "2.2.6",
              "device_id": "d", "ip": "192.0.2.18", "sysid": "0xa5f0"}

    def _reply(self):
        with mock.patch.object(ucp4_client, "collect_system_metrics",
                               return_value={"cpu": {"load": 1.0}}):
            return ucp4_client.handle_action({"action": "getSupportInfo"}, {}, self.DEVICE)

    def test_reply_is_raw_bytes_not_an_object(self):
        reply = self._reply()
        self.assertIsInstance(reply, bytes)
        self.assertNotIn("getSupportInfo", ucp4_client.ACK_ONLY_ACTIONS)
        record = ucp4_client.pack_record(ucp4_client.RECORD_TYPE_BODY, reply)
        self.assertEqual(record[1], ucp4_client.RECORD_FORMAT_RAW)

    def test_archive_holds_the_diagnostics(self):
        with tarfile.open(fileobj=io.BytesIO(self._reply()), mode="r:gz") as tar:
            self.assertEqual(tar.getnames(), ["diy-key-support.json"])
            info = json.load(tar.extractfile("diy-key-support.json"))
        self.assertEqual(info["sysid"], "0xa5f0")
        self.assertIn("featureFlags", info)
        self.assertEqual(info["systemMetrics"], {"cpu": {"load": 1.0}})

    def test_secrets_are_redacted(self):
        with mock.patch.object(ucp4_client, "task_queue_stats",
                               return_value={"note": 'token: abcdefghijklmnop'}):
            reply = self._reply()
        with tarfile.open(fileobj=io.BytesIO(reply), mode="r:gz") as tar:
            text = tar.extractfile("diy-key-support.json").read().decode()
        self.assertNotIn("abcdefghijklmnop", text)


class TestPsqlUsage(unittest.TestCase):
    """systemMetrics PsqlUsage: Protect trims the key's ramDetections at >= 0.8."""

    def setUp(self):
        self._reset()
        self.addCleanup(self._reset)

    @staticmethod
    def _reset():
        ucp4_client._psql_usage_state.update(value=None, extension=False, thread=None)

    def _usage(self, stdout="32000000000\n", rc=0, budget="64", cmd=(["psql"], None)):
        run = mock.Mock(return_value=mock.Mock(returncode=rc, stdout=stdout, stderr="x"))
        with mock.patch.dict(os.environ, {"DIYKEY_PSQL_BUDGET_GB": budget}), \
                mock.patch.object(ucp4_client.pg_access, "psql_cmd", return_value=cmd), \
                mock.patch.object(ucp4_client.subprocess, "run", run):
            return ucp4_client._sample_psql_usage(), run

    def test_used_bytes_over_budget(self):
        value, run = self._usage()
        self.assertEqual(value, 0.5)
        # Asked in Protect's database, size minus reusable free space (falls after VACUUM).
        sql = run.call_args.kwargs["input"]
        self.assertIn("pg_freespace", sql)
        self.assertIn("pg_database_size(current_database())", sql)
        self.assertEqual(run.call_args.kwargs["timeout"], ucp4_client.PSQL_USAGE_TIMEOUT)

    def test_extension_created_until_a_sample_succeeds(self):
        _, run = self._usage(rc=2)
        self.assertIn("CREATE EXTENSION", run.call_args.kwargs["input"])
        _, run = self._usage()
        self.assertIn("CREATE EXTENSION", run.call_args.kwargs["input"])
        _, run = self._usage()
        self.assertNotIn("CREATE EXTENSION", run.call_args.kwargs["input"])

    def test_runs_in_protects_database(self):
        cmd = mock.Mock(return_value=(["psql"], None))
        with mock.patch.object(ucp4_client.pg_access, "psql_cmd", cmd), \
                mock.patch.object(ucp4_client.subprocess, "run",
                                  return_value=mock.Mock(returncode=0, stdout="1\n", stderr="")):
            ucp4_client._sample_psql_usage()
        cmd.assert_called_once_with("unifi-protect")

    def test_last_line_is_the_value(self):
        # psql -q still prints nothing for CREATE EXTENSION, but tolerate a leading line.
        self.assertEqual(self._usage(stdout="CREATE EXTENSION\n16000000000\n")[0], 0.25)

    def test_capped_at_one(self):
        self.assertEqual(self._usage(stdout="900000000000\n")[0], 1.0)

    def test_none_without_postgres_or_budget(self):
        self.assertIsNone(self._usage(cmd=(None, "no DIYKEY_PG_SOCKET"))[0])
        self.assertIsNone(self._usage(budget="0")[0])
        self.assertIsNone(self._usage(rc=2)[0])
        self.assertIsNone(self._usage(stdout="")[0])

    def test_timeout_is_none(self):
        run = mock.Mock(side_effect=subprocess.TimeoutExpired("psql", 30))
        with mock.patch.object(ucp4_client.pg_access, "psql_cmd", return_value=(["psql"], None)), \
                mock.patch.object(ucp4_client.subprocess, "run", run):
            self.assertIsNone(ucp4_client._sample_psql_usage())

    def _run_sampler(self, sample, interval=0.01):
        """Start the sampler with ``sample`` patched in for its whole life."""
        patcher = mock.patch.object(ucp4_client, "_sample_psql_usage", sample)
        patcher.start()
        self.addCleanup(patcher.stop)
        stop = threading.Event()
        thread = ucp4_client.start_psql_usage_sampler(stop=stop, interval=interval)
        self.addCleanup(thread.join, 5)
        self.addCleanup(stop.set)
        return stop, thread

    def test_sampler_updates_the_cache(self):
        values = iter([0.3, None, 0.4])
        seen = []
        done = threading.Event()

        def sample():
            try:
                return next(values)
            except StopIteration:
                done.set()
                return 0.4
            finally:
                seen.append(ucp4_client._psql_usage())

        stop, thread = self._run_sampler(sample)
        self.assertTrue(done.wait(5))
        stop.set()
        thread.join(5)
        # Each sample replaces the last, a failed one included.
        self.assertEqual(seen[:3], [None, 0.3, None])
        self.assertEqual(ucp4_client._psql_usage(), 0.4)

    def test_sampler_starts_once(self):
        stop, first = self._run_sampler(mock.Mock(return_value=None), interval=60)
        self.assertIs(ucp4_client.start_psql_usage_sampler(stop=stop, interval=60), first)

    def test_system_metrics_never_runs_psql(self):
        run = mock.Mock(side_effect=AssertionError("psql on the reader thread"))
        with mock.patch.object(ucp4_client.subprocess, "run", run), \
                mock.patch.object(ucp4_client.pg_access, "psql_cmd", return_value=(["psql"], None)):
            reply = ucp4_client.handle_action({"action": "systemMetrics"}, {}, {})
        run.assert_not_called()
        self.assertNotIn("PsqlUsage", [m["name"] for m in reply["systemMetrics"]])

    def test_hanging_psql_does_not_block_the_reply(self):
        release = threading.Event()
        started = threading.Event()

        def hang():
            started.set()
            release.wait(10)
            return 0.5

        self._run_sampler(hang, interval=60)
        self.addCleanup(release.set)
        self.assertTrue(started.wait(5))
        t0 = time.monotonic()
        reply = ucp4_client.handle_action({"action": "systemMetrics"}, {}, {})
        self.assertLess(time.monotonic() - t0, 2)
        self.assertNotIn("PsqlUsage", [m["name"] for m in reply["systemMetrics"]])

    def _budget(self, env, disk_bytes=None):
        st = mock.Mock(f_frsize=4096, f_blocks=(disk_bytes or 0) // 4096)
        statvfs = (mock.Mock(return_value=st) if disk_bytes
                   else mock.Mock(side_effect=OSError("no disk")))
        clean = {k: v for k, v in os.environ.items() if k != "DIYKEY_PSQL_BUDGET_GB"}
        clean.update(env)
        with mock.patch.dict(os.environ, clean, clear=True), \
                mock.patch.object(ucp4_client.os, "statvfs", statvfs):
            return ucp4_client._psql_budget_bytes()

    def test_default_budget_is_a_quarter_of_the_disk(self):
        self.assertEqual(self._budget({}, disk_bytes=32 * 2**30), 8 * 2**30)

    def test_default_budget_is_capped(self):
        self.assertEqual(self._budget({}, disk_bytes=2 * 10**12), 32e9)
        self.assertEqual(self._budget({}), 32e9)  # disk size unknown

    def test_env_budget_wins(self):
        self.assertEqual(self._budget({"DIYKEY_PSQL_BUDGET_GB": "10"}, disk_bytes=32 * 2**30), 10e9)
        self.assertEqual(self._budget({"DIYKEY_PSQL_BUDGET_GB": "0"}, disk_bytes=32 * 2**30), 0)
        with self.assertLogs("ucp4-client", "WARNING"):
            self.assertEqual(self._budget({"DIYKEY_PSQL_BUDGET_GB": "lots"},
                                          disk_bytes=32 * 2**30), 8 * 2**30)

    def test_system_metrics_reports_it(self):
        with mock.patch.object(ucp4_client, "_psql_usage", return_value=0.81):
            reply = ucp4_client.handle_action({"action": "systemMetrics"}, {}, {})
        self.assertIn({"name": "PsqlUsage", "value": 0.81}, reply["systemMetrics"])


class TestTaggerConfig(unittest.TestCase):
    def test_missing_model_is_reported_once(self):
        clean = {k: v for k, v in os.environ.items() if k != "DIYKEY_RAM_MODEL"}
        with mock.patch.dict(os.environ, clean, clear=True), \
                mock.patch.object(ucp4_client, "_tagger_warned", False):
            with self.assertLogs("ucp4-client", level="WARNING") as logs:
                self.assertIsNone(ucp4_client._get_tagger())
                self.assertIsNone(ucp4_client._get_tagger())
        self.assertEqual(len([line for line in logs.output if "RAM tagging disabled" in line]), 1)


class TestSplitHostPort(unittest.TestCase):
    def test_with_port(self):
        self.assertEqual(ucp4_client._split_host_port("192.0.2.5:7442"), ("192.0.2.5", 7442))

    def test_default_port(self):
        self.assertEqual(ucp4_client._split_host_port("192.0.2.5"), ("192.0.2.5", 7442))


class _RecognizeTest(_StateDirTest):
    """recognizeKeyFrames with the clip fetch, ffmpeg and models mocked out."""
    START = 1_760_000_000_000

    def setUp(self):
        super().setUp()
        import cv2
        import numpy as np
        self.cv2, self.np = cv2, np
        self.addCleanup(ucp4_client._ai_settings.clear)
        self.extracted = []

        def extract(clip, start, moments):
            self.extracted.append((start, list(moments)))
            out = {}
            for ms in moments:
                path = os.path.join(self.d, f"{int(ms)}.jpg")
                cv2.imwrite(path, np.full((40, 60, 3), 100, np.uint8))
                out[int(ms)] = path
            return out

        self.post = mock.Mock(return_value=mock.Mock(status_code=200, text="{}"))
        for target, attr, value in (
                (ucp4_client.clip_fetch, "fetch_clip", mock.Mock(return_value="/x.mp4")),
                (ucp4_client.clip_fetch, "extract_frames", extract),
                (ucp4_client.clip_fetch, "prune", mock.Mock()),
                (ucp4_client, "_get_tagger", mock.Mock(return_value=None)),
                (ucp4_client.requests, "post", self.post)):
            p = mock.patch.object(target, attr, value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.dict(os.environ, {"DIYKEY_VLM_QUEUE": "0"})
        p.start()
        self.addCleanup(p.stop)

    def _body(self, **kw):
        s = self.START
        return {"camera": "cam1", "event": "ev1", "start": s, "end": s + 10000,
                "reqUrl": "/internal/aiprocessors/video/export?start=1&format=ubv",
                "resUrl": "/internal/aiprocessors/recognize-anything",
                "keyMoments": [s + 1000, s + 2000, s + 3000], "thumbnailMs": [s + 2000], **kw}

    def _run(self, body, env=None, settings=None, face=None, lpr=None):
        ucp4_client._ai_settings.update(settings or {})
        self.face = mock.Mock(return_value=face)
        self.lpr = mock.Mock(return_value=lpr)
        with mock.patch.dict(os.environ, env or {}), \
                mock.patch.object(ucp4_client.face_recog, "build_face_result", self.face), \
                mock.patch.object(ucp4_client.lpr, "build_lpr", self.lpr):
            ucp4_client._handle_recognize("192.0.2.5", "fcecdaaabbcc", body)

    def _files(self, n=0):
        return self.post.call_args_list[n].kwargs["files"]


class TestRecognizeTiming(_RecognizeTest):
    """One greppable "timing" line per event: long-running events can be found from the log."""

    def _timing(self, cm):
        lines = [r.getMessage() for r in cm.records if "timing ms" in r.getMessage()]
        self.assertEqual(len(lines), 1)
        return lines[0]

    def test_stages_that_ran_are_logged_with_the_queue_wait(self):
        ucp4_client._task_ctx.wait_ms = 1234
        self.addCleanup(delattr, ucp4_client._task_ctx, "wait_ms")
        with self.assertLogs(ucp4_client.log, "INFO") as cm:
            self._run(self._body())
        line = self._timing(cm)
        self.assertIn("event ev1: timing ms camera=cam1 ramType=None objects=- metas=- frames=3 "
                      "wait=1234 total=", line)
        for stage in ("clip=", "frames=", "load=", "post="):
            self.assertIn(stage, line)
        for stage in ("tags=", "face=", "summary="):  # no tagger, no metas, no postVLM here
            self.assertNotIn(stage, line)

    def test_says_what_kind_of_event_it_was(self):
        roi = {"coord": [1, 2, 3, 4], "objectType": "person", "trackerID": 1}
        face = {"coord": [1, 2, 3, 4], "objectType": "face", "trackerID": 2}
        body = self._body(ramType="video", roiMeta=[{"ts": self.START, "roi": [roi]}],
                          thumbnailMeta=[{"ts": self.START, "roi": [face]}],
                          personMeta=[{"ts": self.START, "roi": roi}])
        with self.assertLogs(ucp4_client.log, "INFO") as cm:
            self._run(body)
        self.assertIn("ramType=video objects=face,person metas=personMeta frames=", self._timing(cm))

    def test_logged_when_the_task_fails(self):
        ucp4_client.clip_fetch.fetch_clip.side_effect = RuntimeError("boom")
        with self.assertLogs(ucp4_client.log, "INFO") as cm, self.assertRaises(RuntimeError):
            self._run(self._body())
        self.assertNotIn("clip=", self._timing(cm))

    def test_tags_stage_breakdown_is_appended(self):
        ram = {"cameraId": "cam1", "eventId": "ev1", "description": "a car", "keyMomentsTags": []}

        def build(*a, **k):
            ucp4_client.ram_tagger._prof_add("crops", None)
            ucp4_client.ram_tagger._prof_add("ramplus", time.monotonic())
            return ram

        with mock.patch.object(ucp4_client, "_get_tagger", return_value=mock.Mock()), \
                mock.patch.object(ucp4_client.ram_tagger, "build_result", side_effect=build), \
                self.assertLogs(ucp4_client.log, "INFO") as cm:
            self._run(self._body())
        line = self._timing(cm)
        self.assertRegex(line, r" tags=\d+ .*crops=1 ramplus=\d+/1$")

    def test_worker_records_the_wait_before_running_the_task(self):
        seen, done = [], threading.Event()

        def task():
            seen.append(ucp4_client._task_ctx.wait_ms)
            done.set()

        self.assertTrue(ucp4_client._submit_task("timing-test", task, ()))
        self.assertTrue(done.wait(5))
        self.assertGreaterEqual(seen[0], 0)


class TestFootprint(unittest.TestCase):
    """Warm-up lines say what each model added (live 2026-11-10: 13 GB, 2 MB RSS)."""

    def test_footprint_is_this_process(self):
        mb = ucp4_client._footprint_mb()
        self.assertIsNotNone(mb)
        self.assertGreater(mb, 1)

    def test_note_shows_the_delta_and_total(self):
        with mock.patch.object(ucp4_client, "_footprint_mb", return_value=5200.0):
            self.assertEqual(ucp4_client._mem_note(3500.0), ", +1700 MB (process 5200 MB)")
            self.assertEqual(ucp4_client._mem_note(None), "")

    def test_warm_one_logs_it(self):
        with mock.patch.object(ucp4_client, "_footprint_mb", side_effect=[100.0, 400.0]), \
                self.assertLogs(ucp4_client.log, "INFO") as cm:
            ucp4_client._warm_one("CLIP", lambda: None)
        self.assertRegex(cm.output[0], r"CLIP warm-up took [0-9.]+ s, \+300 MB \(process 400 MB\)")


class TestPrefetch(_RecognizeTest):
    """Clip download + frame grabs start when the task arrives, on their own pool; the one
    task worker only runs the models (live 2026-11-10 08:40: 26.5 s queued behind a 39 s
    download)."""

    def _timing(self, cm):
        return next(r.getMessage() for r in cm.records if "timing ms" in r.getMessage())

    def test_prefetched_clip_and_frames_are_used(self):
        body = self._body()
        fut = concurrent.futures.Future()
        fut.set_result(ucp4_client._fetch_media("192.0.2.5", "fcecdaaabbcc", body))
        ucp4_client.clip_fetch.fetch_clip.reset_mock()
        n_extract = len(self.extracted)
        with self.assertLogs(ucp4_client.log, "INFO") as cm, \
                mock.patch.object(ucp4_client.face_recog, "build_face_result"), \
                mock.patch.object(ucp4_client.lpr, "build_lpr"):
            ucp4_client._handle_recognize("192.0.2.5", "fcecdaaabbcc", body, fut)
        ucp4_client.clip_fetch.fetch_clip.assert_not_called()
        self.assertEqual(len(self.extracted), n_extract)
        line = self._timing(cm)
        self.assertRegex(line, r"frames=3 wait=\d+ total=\d+ fetchwait=\d+ clip=\d+ frames=\d+")

    def test_failed_prefetch_fetches_again(self):
        fut = concurrent.futures.Future()
        fut.set_exception(RuntimeError("boom"))
        with self.assertLogs(ucp4_client.log, "INFO") as cm, \
                mock.patch.object(ucp4_client.face_recog, "build_face_result"), \
                mock.patch.object(ucp4_client.lpr, "build_lpr"):
            ucp4_client._handle_recognize("192.0.2.5", "fcecdaaabbcc", self._body(), fut)
        ucp4_client.clip_fetch.fetch_clip.assert_called_once()
        self.assertTrue(any("prefetch failed" in r.getMessage() for r in cm.records))
        self.assertIn("frames=3 wait=", self._timing(cm))

    def test_started_for_video_tasks_only(self):
        self.addCleanup(setattr, ucp4_client, "_prefetch_pool", None)
        fut = ucp4_client._start_prefetch("h", "m", self._body())
        self.assertEqual(len(fut.result(5)["frames"]), 3)
        self.assertIsNone(ucp4_client._start_prefetch("h", "m", self._body(ramType="image")))
        self.assertIsNone(ucp4_client._start_prefetch("h", "m", self._body(reqUrl=None)))
        with mock.patch.dict(os.environ, {"DIYKEY_PREFETCH_WORKERS": "0"}):
            self.assertIsNone(ucp4_client._start_prefetch("h", "m", self._body()))

    def test_full_queue_does_not_start_a_prefetch(self):
        with mock.patch.object(ucp4_client, "_start_prefetch") as start, \
                mock.patch.object(ucp4_client, "_submit_task", return_value=False) as submit:
            ucp4_client.handle_action({"action": "recognizeKeyFrames"}, self._body(),
                                      {"console_host": "h", "mac_nosep": "m"})
        start.assert_not_called()
        self.assertIsInstance(submit.call_args.args[2][3], ucp4_client._Prefetch)

    def test_admitted_task_starts_the_prefetch(self):
        fut = mock.Mock()
        with mock.patch.object(ucp4_client, "_start_prefetch", return_value=fut) as start, \
                mock.patch.object(ucp4_client, "_submit_task", return_value=True) as submit:
            ucp4_client.handle_action({"action": "recognizeKeyFrames"}, self._body(),
                                      {"console_host": "h", "mac_nosep": "m"})
        start.assert_called_once()
        holder = submit.call_args.args[2][3]
        self.assertIs(holder.result(), fut.result())


class TestSummaryQueue(_RecognizeTest):
    """Live 2026-11-09: a summary was half of each event on the only task worker."""

    def test_queued_after_the_tags_are_posted(self):
        with mock.patch.object(ucp4_client, "_submit_task", return_value=True) as submit, \
                mock.patch.object(ucp4_client, "_summary_queue", return_value="Q"), \
                mock.patch.object(ucp4_client, "_post_vlm_description") as post_vlm, \
                mock.patch.object(ucp4_client, "_post_recognize_result") as post_tags:
            self._run(self._body(postVLM=True), {"DIYKEY_VLM": "mlx", "DIYKEY_VLM_QUEUE": "1"})
        post_tags.assert_called_once()
        post_vlm.assert_not_called()
        self.assertEqual(submit.call_args.args[:2], ("summary", ucp4_client._run_summary))
        self.assertEqual(submit.call_args.kwargs["q"], "Q")

    def test_off_writes_it_on_the_main_worker(self):
        with mock.patch.object(ucp4_client, "_submit_task") as submit, \
                mock.patch.object(ucp4_client, "_post_vlm_description") as post_vlm:
            self._run(self._body(postVLM=True), {"DIYKEY_VLM": "mlx"})
        post_vlm.assert_called_once()
        submit.assert_not_called()

    def test_separate_from_the_main_queue(self):
        self.assertIsNot(ucp4_client._summary_queue(), ucp4_client._task_queue())

    def test_summary_has_its_own_timing_line_even_if_it_fails(self):
        with mock.patch.object(ucp4_client, "_post_vlm_description", side_effect=RuntimeError), \
                self.assertLogs(ucp4_client.log, "INFO") as cm, self.assertRaises(RuntimeError):
            ucp4_client._run_summary("h", "m", {"event": "e", "camera": "c"}, {}, None)
        self.assertIn("event e: timing ms summary camera=c wait=", cm.output[-1])


class TestWarmModels(unittest.TestCase):
    ALL = {"DIYKEY_FACE": "1", "DIYKEY_FACE_ENHANCE": "1", "DIYKEY_LPR": "1"}

    def _run(self, env, on=True, describe=None):
        order = []
        step = lambda name: mock.Mock(side_effect=lambda *a: order.append(name))
        c = ucp4_client
        infer = step("face")
        with mock.patch.dict(os.environ, env or {}), \
                mock.patch.object(c.clip_embed, "enabled", return_value=on), \
                mock.patch.object(c.clip_embed, "text_embed", step("clip")), \
                mock.patch.object(c.clip_embed, "label_matrix", step("labels")), \
                mock.patch.object(c.vlm_describe, "enabled", return_value=on), \
                mock.patch.object(c.vlm_describe, "describe", describe or step("vlm")), \
                mock.patch.object(c.speech_to_text, "enabled", return_value=on), \
                mock.patch.object(c.speech_to_text, "warm_up", step("stt")), \
                mock.patch.object(c.reid_model, "enabled", return_value=on), \
                mock.patch.object(c.reid_model, "embed", step("reid")), \
                mock.patch.object(c.face_recog._models, "infer_fn", return_value=infer), \
                mock.patch.object(c.face_enhance, "enhance", step("enhance")), \
                mock.patch.object(c.lpr, "lpr_available", return_value=True), \
                mock.patch.object(c.lpr, "_alpr_reader", step("lpr")), \
                mock.patch.object(c, "_warm_ram_plus", step("ram")):
            c._warm_models()
        return order

    def test_every_enabled_model_with_ram_plus_last(self):
        self.assertEqual(self._run(self.ALL),
                         ["clip", "labels", "vlm", "stt", "reid", "face", "enhance", "lpr",
                          "ram"])

    def test_face_lpr_warm_without_env(self):
        order = self._run({})
        for name in ("face", "enhance", "lpr"):
            self.assertIn(name, order)

    def test_disabled_models_are_skipped(self):
        env = {k: "0" for k in self.ALL}
        self.assertEqual(self._run(env, on=False), ["ram"])

    def test_one_failure_does_not_stop_the_rest(self):
        with self.assertLogs(ucp4_client.log, "WARNING") as cm:
            order = self._run(self.ALL, describe=mock.Mock(side_effect=RuntimeError("x")))
        self.assertIn("VLM warm-up failed", cm.output[0])
        self.assertEqual(order[-1], "ram")
        self.assertIn("reid", order)


class TestWarmRamPlus(unittest.TestCase):
    def test_runs_one_blank_frame_through_ram_plus(self):
        tagger = mock.Mock()
        tagger.plus.SIZE = 384
        with mock.patch.object(ucp4_client, "_get_tagger", return_value=tagger):
            ucp4_client._warm_ram_plus()
        tagger.plus.tags.assert_called_once()
        self.assertEqual(tagger.plus.tags.call_args.args[0].shape, (384, 384, 3))

    def test_nothing_without_ram_plus(self):
        for tagger in (None, mock.Mock(plus=None)):
            with mock.patch.object(ucp4_client, "_get_tagger", return_value=tagger):
                ucp4_client._warm_ram_plus()

    def test_failure_is_only_a_warning(self):
        with mock.patch.object(ucp4_client, "_get_tagger", side_effect=RuntimeError("x")), \
                self.assertLogs(ucp4_client.log, "WARNING"):
            ucp4_client._warm_ram_plus()


class TestRecognizeFaceLpr(_RecognizeTest):
    ON ={"DIYKEY_FACE": "1", "DIYKEY_LPR": "1"}
    BOTH = {"enableFaceRecognize": True, "enableLprRecognize": True}

    def _metas(self, offset=0):
        s = 0 if offset else self.START
        return {
            "personMeta": [{"ts": s + 2500, "roi": {"coord": [1, 2, 3, 4],
                                                    "objectType": "person", "trackerId": 5}}],
            "vehicleMeta": [{"ts": s + 1000, "roi": {"coord": [5, 6, 7, 8],
                                                     "objectType": "vehicle", "trackerId": 9}}],
        }

    def test_face_and_lpr_parts_and_images(self):
        face = ({"cameraId": "cam1", "eventId": "ev1", "faceSnapshots": []}, {"100005": b"F"})
        plate = ({"cameraId": "cam1", "eventId": "ev1", "lprSnapshots": []}, {"200009": b"P"})
        self._run(self._body(**self._metas()), self.ON, self.BOTH, face, plate)
        # personMeta ts is grabbed as well, but RAM moments stay Protect's own.
        start, moments = self.extracted[0]
        self.assertIn(self.START + 2500, moments)
        files = self._files()
        self.assertEqual(set(files), {"face", "lpr", "100005", "200009"})
        self.assertEqual(files["100005"], ("100005.jpg", b"F", "image/jpeg"))
        # Epoch-ms meta ts: frames keyed by the ts Protect sent, start_ms None so
        # clockBestWall is that same epoch ms (as RAM's keyMomentMs).
        args, kw = self.face.call_args
        # One decoded dict for both models.
        self.assertEqual(set(args[2]), {self.START + 2500, self.START + 1000})
        self.assertEqual(args[2][self.START + 2500].shape, (40, 60, 3))
        self.assertIsNone(kw["start_ms"])
        self.assertIs(self.lpr.call_args.args[2], args[2])

    def test_off_without_protect_setting(self):
        # Firmware drops the metas unless the enable flag is set (syswrapper.sh:2456-2482).
        self._run(self._body(**self._metas()), self.ON, {"enableLprRecognize": False})
        self.face.assert_not_called()
        self.lpr.assert_not_called()
        self.assertNotIn(self.START + 2500, self.extracted[0][1])

    def test_on_without_env(self):
        # Face/LPR default on, matching getInfo.featureFlags; env is an explicit off switch.
        self._run(self._body(**self._metas()), {}, self.BOTH)
        self.face.assert_called_once()
        self.lpr.assert_called_once()

    def test_off_without_env(self):
        self._run(self._body(**self._metas()), {"DIYKEY_FACE": "0", "DIYKEY_LPR": ""}, self.BOTH)
        self.face.assert_not_called()
        self.lpr.assert_not_called()

    def test_offset_ts_seeks_from_start(self):
        self._run(self._body(**self._metas(offset=True)), self.ON, self.BOTH)
        self.assertIn(self.START + 2500, self.extracted[0][1])
        args, kw = self.face.call_args
        self.assertEqual(set(args[2]), {2500, 1000})
        self.assertEqual(kw["start_ms"], self.START)

    def test_roi_array_is_flattened(self):
        metas = self._metas()
        metas["personMeta"][0]["roi"] = [metas["personMeta"][0]["roi"],
                                         {"coord": [9, 9, 9, 9], "objectType": "person",
                                          "trackerId": 6}]
        self._run(self._body(**metas), self.ON, self.BOTH)
        meta = self.face.call_args.args[3]
        self.assertEqual([m["roi"]["trackerId"] for m in meta], [5, 6])

    def _roi_body(self, ram_type="videoWithRecognition", **extra):
        s = self.START
        roi = [{"name": "a", "coord": [1, 2, 3, 4], "trackerID": 5, "trackerId": 5,
                "attributes": {"objectType": "person"}, "confidence": 90, "objectType": None},
               {"name": "b", "coord": [5, 6, 7, 8], "trackerId": 9, "objectType": "car"}]
        return self._body(ramType=ram_type, roiMeta=[{"ts": s + 2500, "roi": roi}], **extra)

    def test_roi_meta_derives_person_and_vehicle(self):
        with self.assertLogs("ucp4-client", "INFO") as cm:
            self._run(self._roi_body(), self.ON, self.BOTH)
        self.assertTrue(any("derived 1 person / 1 vehicle" in m for m in cm.output))
        self.assertEqual(self.face.call_args.args[3],
                         [{"ts": self.START + 2500,
                           "roi": {"coord": [1, 2, 3, 4], "objectType": "person",
                                   "trackerId": 5,
                                   "attributes": {"objectType": "person"},
                                   "confidence": 90}}])
        self.assertEqual(self.lpr.call_args.args[3][0]["roi"]["objectType"], "car")

    def test_roi_meta_ignored_for_plain_video(self):
        self._run(self._roi_body("video"), self.ON, self.BOTH)
        self.face.assert_not_called()
        self.lpr.assert_not_called()

    def test_video_with_recognition_ignores_enable_flags(self):
        # Live 2026-11-07 7.3.74: Legacy Camera Enhancement on, flags still False.
        off = {"enableFaceRecognize": False, "enableLprRecognize": False}
        self._run(self._roi_body(), self.ON, off)
        self.face.assert_called_once()
        self.lpr.assert_called_once()

    def test_video_with_recognition_still_needs_env_keys(self):
        self._run(self._roi_body(), {"DIYKEY_FACE": "0", "DIYKEY_LPR": "0"}, self.BOTH)
        self.face.assert_not_called()
        self.lpr.assert_not_called()

    def test_plain_video_respects_gates(self):
        self._run(self._body(**self._metas()), self.ON, {"enableFaceRecognize": False,
                                                         "enableLprRecognize": True})
        self.face.assert_not_called()
        self.lpr.assert_called_once()
        self._run(self._body(ramType="video", **self._metas()), self.ON,
                  {"enableFaceRecognize": False, "enableLprRecognize": False})
        self.assertEqual(self.face.call_count, 0)

    def test_explicit_person_meta_wins_over_roi_meta(self):
        metas = self._metas()
        metas["personMeta"][0]["roi"]["trackerId"] = 77
        self._run(self._roi_body(**metas), self.ON, self.BOTH)
        self.assertEqual(self.face.call_args.args[3][0]["roi"]["trackerId"], 77)
        # vehicleMeta also explicit here.
        self.assertEqual(self.lpr.call_args.args[3][0]["roi"]["trackerId"], 9)

    def _thumb(self, tid, otype="vehicle"):
        return {"ts": self.START + 1000,
                "roi": [{"name": "", "coord": [5, 6, 7, 8], "trackerId": tid, "confidence": 90,
                         "attributes": {"objectType": otype}, "objectType": otype}]}

    def test_plates_only_for_the_events_own_vehicle(self):
        # vehicleMeta also lists a parked vehicle; only the thumbnailMeta vehicle is the event's.
        metas = self._metas()
        metas["vehicleMeta"].append({"ts": self.START + 1000, "roi": {
            "coord": [50, 60, 70, 80], "objectType": "vehicle", "trackerId": 114}})
        with self.assertLogs("ucp4-client", "INFO") as cm:
            self._run(self._body(thumbnailMeta=[self._thumb(9)], **metas), self.ON, self.BOTH)
        self.assertEqual([m["roi"]["trackerId"] for m in self.lpr.call_args.args[3]], [9])
        self.assertTrue(any("skipped 1 other vehicle" in m for m in cm.output))

    def test_no_plates_when_the_event_has_no_vehicle(self):
        self._run(self._body(thumbnailMeta=[self._thumb(5, "person")], **self._metas()),
                  self.ON, self.BOTH)
        self.lpr.assert_not_called()
        self.face.assert_called_once()

    def test_all_vehicles_without_thumbnail_meta(self):
        self._run(self._body(**self._metas()), self.ON, self.BOTH)
        self.assertEqual([m["roi"]["trackerId"] for m in self.lpr.call_args.args[3]], [9])

    def test_model_failure_keeps_other_part(self):
        plate = ({"cameraId": "cam1", "eventId": "ev1", "lprSnapshots": []}, {})
        ucp4_client._ai_settings.update(self.BOTH)
        with mock.patch.dict(os.environ, self.ON), \
                mock.patch.object(ucp4_client.face_recog, "build_face_result",
                                  side_effect=RuntimeError("boom")), \
                mock.patch.object(ucp4_client.lpr, "build_lpr", return_value=plate), \
                self.assertLogs("ucp4-client", "WARNING"):
            ucp4_client._handle_recognize("192.0.2.5", "fcecdaaabbcc", self._body(**self._metas()))
        self.assertEqual(set(self._files()), {"lpr"})

    def test_image_collision_keeps_first(self):
        images = {"7": b"ram"}
        with self.assertLogs("ucp4-client", "WARNING") as cm:
            ucp4_client._merge_images(images, {7: b"face", 8: b"f8"}, "face", "ev1")
        self.assertEqual(images, {"7": b"ram", "8": b"f8"})
        self.assertIn("collides", cm.output[0])


class TestRecognizeFaceMeta(TestRecognizeFaceLpr):
    def test_face_meta_passed_and_frame_grabbed(self):
        s = self.START
        fm = [{"ts": s + 2600, "roi": [{"coord": [1, 1, 2, 2], "trackerId": 5}]}]
        face = ({"cameraId": "cam1", "eventId": "ev1", "faceSnapshots": []}, {})
        self._run(self._body(**self._metas(), faceMeta=fm), self.ON, self.BOTH, face)
        self.assertIn(s + 2600, self.extracted[0][1])
        got = self.face.call_args.kwargs["face_meta"]
        self.assertEqual(got, [{"ts": s + 2600, "roi": {"coord": [1, 1, 2, 2], "trackerId": 5}}])
        self.assertIn(s + 2600, self.face.call_args.args[2])  # frame decoded for that ts

    def test_no_face_meta_keyword_when_absent_or_unsupported(self):
        self._run(self._body(**self._metas()), self.ON, self.BOTH)
        self.assertNotIn("face_meta", self.face.call_args.kwargs)
        fm = [{"ts": self.START + 2600, "roi": {"coord": [1, 1, 2, 2]}}]
        calls = []

        def old(camera, event, frames, meta, start_ms=None):  # no face_meta keyword yet
            calls.append(meta)
            return None
        ucp4_client._ai_settings.update(self.BOTH)
        with mock.patch.dict(os.environ, self.ON), \
                mock.patch.object(ucp4_client.face_recog, "build_face_result", old), \
                mock.patch.object(ucp4_client.lpr, "build_lpr", mock.Mock(return_value=None)):
            ucp4_client._handle_recognize("192.0.2.5", "fcecdaaabbcc",
                                          self._body(**self._metas(), faceMeta=fm))
        self.assertEqual(len(calls), 1)


class TestTimeSync(unittest.TestCase):
    def setUp(self):
        ucp4_client._time_sync_pending.clear()
        ucp4_client._time_sync_warned = False

    def test_request_shape_and_offset(self):
        ws = mock.Mock()
        ucp4_client._send_time_sync(ws)
        head, body = [r[2] for r in ucp4_client.unpack_all_records(ws.send.call_args.args[0])]
        self.assertEqual((head["type"], head["action"]), ("request", "timeSync"))
        self.assertEqual(set(body), {"t0"})
        now = int(time.time() * 1000)
        resp = {"id": head["id"]}
        with self.assertLogs("ucp4-client", "INFO") as cm:  # Protect 5 s ahead
            self.assertTrue(ucp4_client._on_time_sync_response(
                resp, {"t0": body["t0"], "t1": now + 5000, "t2": now + 5000}))
        self.assertIn("5.0 s", cm.output[0])
        self.assertFalse(ucp4_client._time_sync_pending)

    def test_other_responses_fall_through(self):
        self.assertFalse(ucp4_client._on_time_sync_response({"id": "x"}, {}))


class TestRecognizePostVlm(_RecognizeTest):
    def test_description_posted_after_result(self):
        tagger = mock.Mock()
        ram = {"cameraId": "cam1", "eventId": "ev1", "description": "a car",
               "keyMomentsTags": []}
        with mock.patch.object(ucp4_client, "_get_tagger", return_value=tagger), \
                mock.patch.object(ucp4_client.ram_tagger, "build_result",
                                  return_value=ram), \
                mock.patch.object(ucp4_client.vlm_describe, "describe",
                                  return_value="A man walks a dog.") as describe:
            self._run(self._body(postVLM=True), {"DIYKEY_VLM": "mlx"})
        self.assertEqual(self.post.call_count, 2)
        self.assertIn("keyMomentsTags", json.loads(self._files(0)["ram"][1]))
        second = self._files(1)
        self.assertEqual(set(second), {"ram"})
        self.assertEqual(json.loads(second["ram"][1]),
                         {"cameraId": "cam1", "eventId": "ev1", "status": "success",
                          "description": "A man walks a dog."})
        describe.assert_called_once()

    def test_no_second_post_without_post_vlm_or_backend(self):
        with mock.patch.object(ucp4_client.vlm_describe, "describe") as describe:
            self._run(self._body(), {"DIYKEY_VLM": "mlx"})
            self._run(self._body(postVLM=True), {"DIYKEY_VLM": "off"})
        describe.assert_not_called()

    def test_frame_choice(self):
        frames = {1: "a", 2: "b", 3: "c", 4: "d"}
        self.assertEqual(ucp4_client._vlm_frame({"thumbnailMs": [9, 3], "keyMoments": [1]},
                                                frames), "c")
        self.assertEqual(ucp4_client._vlm_frame({"keyMoments": [4, 1, 2]}, frames), "a")
        self.assertIsNone(ucp4_client._vlm_frame({"keyMoments": [7]}, frames))

    def test_frame_with_highest_summed_confidence(self):
        frames = {1: "a", 2: "b", 3: "c"}
        meta = [{"ts": 1, "roi": [{"confidence": 90}]},
                {"ts": 2, "roi": [{"confidence": 60}, {"confidence": 50}]},
                {"ts": 3, "roi": [{"confidence": 95}]},
                {"ts": 9, "roi": [{"confidence": 99}]}]  # no frame for it
        self.assertEqual(ucp4_client._vlm_frame({"thumbnailMeta": meta}, frames), "b")

    def test_earliest_frame_wins_a_tie(self):
        frames = {1: "a", 2: "b"}
        meta = [{"ts": 2, "roi": [{"confidence": 80}]}, {"ts": 1, "roi": [{"confidence": 80}]}]
        self.assertEqual(ucp4_client._vlm_frame({"thumbnailMeta": meta}, frames), "a")


class TestVlmEventContext(_RecognizeTest):
    MS = 1_790_000_000_000

    def _frames(self, w=1000, h=1000):
        path = os.path.join(self.d, "still.png")
        img = self.np.full((h, w, 3), 50, self.np.uint8)
        self.cv2.imwrite(path, img)
        return {self.MS: path}

    def _meta(self, coord=(400, 400, 100, 100), otype="vehicle", key="thumbnailMeta", as_list=True):
        roi = {"coord": list(coord), "objectType": otype, "trackerID": 3}
        return {"camera": "c", "event": "e", "resUrl": "/r", "keyMoments": [self.MS],
                key: [{"ts": self.MS, "roi": [roi] if as_list else roi}]}

    def _summarise(self, body, frames=None, scene=None, env=None):
        with mock.patch.dict(os.environ, env or {}), \
                mock.patch.object(ucp4_client.vlm_describe, "describe",
                                  return_value="A car drives past.") as describe:
            ucp4_client._post_vlm_description("h", "m", body, frames or self._frames(), scene)
        return describe

    def test_describes_a_crop_three_times_the_box(self):
        describe = self._summarise(self._meta())
        img = describe.call_args.args[0]
        self.assertEqual(img.shape[:2], (300, 300))
        self.assertIn("moving vehicle", describe.call_args.kwargs["context"])
        self.assertIn("Ignore parked or stationary objects", describe.call_args.kwargs["context"])
        self.assertFalse(describe.call_args.kwargs["crop_top"])

    def test_crop_clamped_to_the_frame_and_below_the_timestamp(self):
        img = self.np.zeros((1000, 1000, 3), self.np.uint8)
        crop = ucp4_client._vlm_event_crop(img, [0, 20, 100, 100])
        self.assertEqual(crop.shape[:2], (120, 200))  # y: 100 (the band) to 220; x: 0 to 200

    def test_vehicle_at_the_edge_gets_a_tight_crop_and_keeps_the_band(self):
        img = self.np.zeros((1000, 1000, 3), self.np.uint8)
        crop = ucp4_client._vlm_event_crop(img, [0, 8, 212, 201], "truck")
        self.assertEqual(crop.shape[:2], (259, 265))  # 1.5x, y from 0, not from the band

    def test_person_at_the_edge_keeps_the_wide_crop(self):
        img = self.np.zeros((1000, 1000, 3), self.np.uint8)
        crop = ucp4_client._vlm_event_crop(img, [0, 8, 212, 201], "person")
        self.assertEqual(crop.shape[:2], (310, 424))  # 3x, y from the band at 100

    def test_vehicle_away_from_the_edge_keeps_the_wide_crop(self):
        img = self.np.zeros((1000, 1000, 3), self.np.uint8)
        crop = ucp4_client._vlm_event_crop(img, [400, 400, 100, 100], "vehicle")
        self.assertEqual(crop.shape[:2], (300, 300))

    def test_summary_of_an_edge_vehicle_uses_the_tight_crop(self):
        describe = self._summarise(self._meta(coord=(0, 8, 212, 201)))
        self.assertEqual(describe.call_args.args[0].shape[:2], (259, 265))

    def test_roi_meta_when_there_is_no_thumbnail_meta(self):
        describe = self._summarise(self._meta(key="roiMeta", as_list=False))
        self.assertEqual(describe.call_args.args[0].shape[:2], (300, 300))

    def test_prefers_a_person_then_the_largest(self):
        big = {"ts": self.MS, "coord": [0, 0, 500, 500], "objectType": "vehicle"}
        person = {"ts": self.MS, "coord": [0, 0, 10, 10], "objectType": "person"}
        small = {"ts": self.MS, "coord": [0, 0, 5, 5], "objectType": "person"}
        self.assertIs(ucp4_client._vlm_trigger([big, small, person], self.MS), person)
        self.assertIs(ucp4_client._vlm_trigger([big], self.MS), big)

    def test_only_boxes_on_the_key_frame(self):
        on = {"ts": self.MS, "coord": [0, 0, 10, 10], "objectType": "vehicle"}
        off = {"ts": self.MS + 1, "coord": [0, 0, 500, 500], "objectType": "person"}
        self.assertIs(ucp4_client._vlm_trigger([off, on], self.MS), on)
        self.assertIsNone(ucp4_client._vlm_trigger([off], self.MS))

    def test_edge_box_is_not_skipped(self):
        # The firmware has no edge rule: an edge box on the key frame is still described.
        edge = {"ts": self.MS, "coord": [0, 0, 900, 900], "objectType": "person"}
        self.assertIs(ucp4_client._vlm_trigger([edge], self.MS), edge)

    def test_person_context(self):
        describe = self._summarise(self._meta(otype="person"))
        self.assertIn("moving person", describe.call_args.kwargs["context"])
        self.assertIn("what they are doing", describe.call_args.kwargs["context"])

    def test_no_usable_box_keeps_the_whole_frame(self):
        body = self._meta()
        body["thumbnailMeta"][0]["roi"][0]["coord"] = [1, 2, 0, 0]
        describe = self._summarise(body)
        self.assertEqual(describe.call_args.args[0].shape[:2], (1000, 1000))
        self.assertEqual(describe.call_args.kwargs, {})

    def test_box_without_a_frame_keeps_the_whole_frame(self):
        body = self._meta()
        body["thumbnailMeta"][0]["ts"] = self.MS + 5
        describe = self._summarise(body)
        self.assertEqual(describe.call_args.kwargs, {})

    def test_setting_off_keeps_the_whole_frame(self):
        describe = self._summarise(self._meta(), env={"DIYKEY_VLM_EVENT_CONTEXT": "0"})
        self.assertEqual(describe.call_args.args[0].shape[:2], (1000, 1000))
        self.assertEqual(describe.call_args.kwargs, {})

    def test_whole_frame_fallback_names_what_to_ignore(self):
        scene = ucp4_client.scene_memory.EventScene()
        scene.ignore = ["the parked red car"]
        body = self._meta()
        del body["thumbnailMeta"]
        describe = self._summarise(body, scene=scene)
        self.assertIn("Ignore the parked red car", describe.call_args.kwargs["context"])

    def test_changes_go_in_the_description_only(self):
        scene = ucp4_client.scene_memory.EventScene()
        scene.changes = ["The parked car has moved."]
        scene.still = ["The person is still there."]
        self._summarise(self._meta(), scene=scene)
        body = json.loads(self.post.call_args.kwargs["files"]["ram"][1])
        self.assertEqual(body, {"cameraId": "c", "eventId": "e", "status": "success",
                                "description": "The parked car has moved. A car drives past. "
                                               "The person is still there."})


class TestSceneMemoryWiring(_RecognizeTest):
    def _tagged(self, env, **observe):
        tagger = mock.Mock()
        ram = {"cameraId": "cam1", "eventId": "ev1", "description": "Car detected.",
               "keyMomentsTags": [{"keyMomentMs": 1, "tags": [{"tag": "car", "confScore": 0.9}]}]}
        with mock.patch.object(ucp4_client, "_get_tagger", return_value=tagger), \
                mock.patch.object(ucp4_client.ram_tagger, "build_result", return_value=ram), \
                mock.patch.object(ucp4_client.scene_memory, "observe", **observe) as obs:
            self._run(self._body(), env)
        return obs

    def test_a_learned_scene_filters_the_upload(self):
        scene = ucp4_client.scene_memory.EventScene()
        scene.hide = {"vehicle"}
        self._tagged({}, return_value=scene)
        sent = json.loads(self._files(0)["ram"][1])
        self.assertEqual(sent["keyMomentsTags"][0]["tags"], [])
        self.assertEqual(sent["description"], "Motion detected.")

    def test_a_crash_in_scene_memory_still_uploads(self):
        with mock.patch.object(ucp4_client.scene_memory, "_observe",
                               side_effect=RuntimeError("boom")), \
                mock.patch.dict(os.environ, {"DIYKEY_SCENE_MEMORY": "1"}):
            tagger = mock.Mock()
            ram = {"cameraId": "cam1", "eventId": "ev1", "description": "Car detected.",
                   "keyMomentsTags": []}
            with mock.patch.object(ucp4_client, "_get_tagger", return_value=tagger), \
                    mock.patch.object(ucp4_client.ram_tagger, "build_result", return_value=ram), \
                    self.assertLogs("diykey.scene", "WARNING"):
                self._run(self._body(), {"DIYKEY_SCENE_MEMORY": "1"})
        self.assertEqual(json.loads(self._files(0)["ram"][1])["description"], "Car detected.")

    def test_off_by_default_the_upload_is_unchanged(self):
        tagger = mock.Mock()
        ram = {"cameraId": "cam1", "eventId": "ev1", "description": "Car detected.",
               "keyMomentsTags": []}
        with mock.patch.object(ucp4_client, "_get_tagger", return_value=tagger), \
                mock.patch.object(ucp4_client.ram_tagger, "build_result", return_value=ram):
            self._run(self._body(), {})
        tagger.detect.assert_not_called()
        self.assertEqual(json.loads(self._files(0)["ram"][1])["description"], "Car detected.")


class TestEnhanceImage(_StateDirTest):
    BODY = {"reqUrl": "/internal/aiprocessors/image/img1?type=face&camera=cam1"
                      "&smartDetectObject=obj1",
            "resUrl": "/internal/aiprocessors/image/enhanced", "imageId": "img1",
            "type": "face", "camera": "cam1", "smartDetectObject": "obj1"}

    def _run(self, env, body=None):
        def fetch(url, headers, cert, path):
            self.fetched = url
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(b"orig")
            return path

        post = mock.Mock(return_value=mock.Mock(status_code=200, text='{"bytes":3}'))
        self.enhance = mock.Mock(return_value=b"new")
        with mock.patch.dict(os.environ, env or {}), \
                mock.patch.object(ucp4_client.clip_fetch, "fetch_image", fetch), \
                mock.patch.object(ucp4_client.face_enhance, "enhance", self.enhance), \
                mock.patch.object(ucp4_client.requests, "post", post):
            ucp4_client._handle_enhance_image("192.0.2.5", "fcecdaaabbcc", body or self.BODY)
        return post

    def test_enhanced_upload(self):
        post = self._run({"DIYKEY_FACE_ENHANCE": "1"})
        self.assertEqual(self.fetched, "https://192.0.2.5:7444" + self.BODY["reqUrl"])
        self.enhance.assert_called_once_with(b"orig")
        url = post.call_args.args[0]
        self.assertEqual(url, "https://192.0.2.5:7444/internal/aiprocessors/image/enhanced")
        files = post.call_args.kwargs["files"]
        # syswrapper.sh upload_image: file, camera, type=face, smartDetectObject.
        self.assertEqual(files["file"], ("img1.jpg", b"new", "image/jpeg"))
        self.assertEqual(files["camera"], (None, "cam1"))
        self.assertEqual(files["type"], (None, "face", "text/plain"))
        self.assertEqual(files["smartDetectObject"], (None, "obj1", "text/plain"))
        self.assertEqual(post.call_args.kwargs["headers"]["x-ident"], "FCECDAAABBCC")
        self.assertEqual(os.listdir(os.path.join(self.d, "clips", "enhance")), [])

    def test_enhanced_without_env(self):
        post = self._run({})
        self.enhance.assert_called_once_with(b"orig")
        self.assertEqual(post.call_args.kwargs["files"]["file"][1], b"new")

    def test_original_when_enhance_off(self):
        post = self._run({"DIYKEY_FACE_ENHANCE": "0"})
        self.enhance.assert_not_called()
        self.assertEqual(post.call_args.kwargs["files"]["file"][1], b"orig")

    def test_no_smart_detect_object(self):
        # Protect 400s without it (M/761379:150-170): don't fetch or post.
        with self.assertLogs("ucp4-client", "WARNING"):
            post = self._run({}, {**self.BODY, "smartDetectObject": None})
        post.assert_not_called()

    def test_action_queued_and_counted(self):
        submit = mock.Mock(return_value=True)
        device = {"console_host": "192.0.2.5", "mac_nosep": "fcecdaaabbcc"}
        with mock.patch.object(ucp4_client, "_submit_task", submit):
            self.assertEqual(ucp4_client.handle_action({"action": "enhanceImage"}, self.BODY,
                                                       device), {})
        (kind, fn, args), kw = submit.call_args
        self.assertEqual((kind, fn, kw), ("enhanceImage", ucp4_client._handle_enhance_image,
                                          {"group": "enhance"}))
        stats = {"queued": 3, "queued_ram": 1, "queued_enhance": 2, "running": 1,
                 "running_ram": 0, "running_enhance": 1, "dropped": 0}
        with mock.patch.object(ucp4_client, "_task_stats", stats):
            reply = ucp4_client.handle_action({"action": "getTaskQueueInfo"}, {}, device)
        self.assertEqual((reply["UI_MANUAL_FACE_ENHANCE"], reply["UI_AUTO_RAM"],
                          reply["UI_TASK_NUM"]), (3, 1, 4))


class TestSpeechToText(_StateDirTest):
    DEVICE = {"console_host": "192.0.2.1", "mac_nosep": "fcecdaaabbcc"}
    START, END = 1_764_000_000_000, 1_764_000_010_000
    BODY = {"camera": "cam1", "event": "ev1", "channel": 0, "start": START, "end": END,
            "type": "rotating", "format": "mp4", "skipVideo": True, "createEvent": False,
            "reqUrl": "/internal/aiprocessors/video/export?camera=cam1&event=ev1&start="
                      f"{START}&end={END}&format=mp4&skipVideo=true",
            "resUrl": "/internal/aiprocessors/speech-to-text"}
    ON = {"DIYKEY_STT": "openai", "DIYKEY_STT_URL": "http://127.0.0.1:8001/v3/audio/transcriptions",
          "DIYKEY_STT_MODEL": "whisper"}

    def setUp(self):
        super().setUp()
        ucp4_client._stt_refused_logged.clear()

    def _action(self, env, body=None):
        submit = mock.Mock(return_value=True)
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(ucp4_client, "_submit_task", submit):
            reply = ucp4_client.handle_action({"action": "speechToText"}, body or self.BODY,
                                              dict(self.DEVICE))
        return reply, submit

    def test_disabled_refused(self):
        with self.assertRaises(ucp4_client.ActionError) as cm, \
                self.assertLogs("ucp4-client", "WARNING"):
            self._action({"DIYKEY_STT": "0"})
        self.assertEqual(cm.exception.code, -95)

    def test_camera_outside_allow_list_refused_before_fetch(self):
        fetch = mock.Mock()
        env = {**self.ON, "DIYKEY_STT_CAMERAS": "other1,other2"}
        with mock.patch.object(ucp4_client.clip_fetch, "fetch_clip", fetch), \
                self.assertLogs("ucp4-client", "WARNING") as logs:
            for _ in range(2):
                with self.assertRaises(ucp4_client.ActionError) as cm:
                    self._action(env)
                self.assertNotEqual(cm.exception.code, 0)
        self.assertEqual(len(logs.records), 1, logs.output)  # once per camera
        fetch.assert_not_called()

    def test_allowed_is_acked_and_queued(self):
        reply, submit = self._action({**self.ON, "DIYKEY_STT_CAMERAS": "CAM1"})
        self.assertEqual(reply, {})
        (kind, fn, args), kw = submit.call_args
        self.assertEqual((kind, fn, kw), ("speechToText", ucp4_client._handle_speech_to_text,
                                          {"group": "stt"}))
        self.assertEqual(args, ("192.0.2.1", "fcecdaaabbcc", self.BODY))

    def _run(self, segments, env=None, clip_start=None, fetch_ok=True, error=None):
        def fetch(url, headers, cert, clips_dir, event_id):
            self.fetched = (url, headers, clips_dir)
            if not fetch_ok:
                return None
            os.makedirs(clips_dir, exist_ok=True)
            path = os.path.join(clips_dir, f"{event_id}.mp4")
            open(path, "wb").close()
            if clip_start is not None:
                with open(path + ".start", "w") as f:
                    f.write(str(clip_start))
            return path

        def to_wav(src, dst):
            with wave.open(dst, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(b"\x00\x10" * 1600)
            return True

        post = mock.Mock(return_value=mock.Mock(status_code=200, text='{"stt":1}'))
        transcribe = mock.Mock(return_value=segments, side_effect=error)
        stt = ucp4_client.speech_to_text
        with mock.patch.dict(os.environ, env or self.ON), \
                mock.patch.object(ucp4_client.clip_fetch, "fetch_clip", fetch), \
                mock.patch.object(stt, "to_wav", to_wav), \
                mock.patch.object(stt, "transcribe", transcribe), \
                mock.patch.object(ucp4_client.requests, "post", post), \
                self.assertLogs("ucp4-client", "INFO") as self.logs:
            ucp4_client._handle_speech_to_text("192.0.2.1", "fcecdaaabbcc", self.BODY)
        return post

    def test_transcript_posted_in_epoch_ms_clamped_to_window(self):
        # The export started 2 s before the window (x-start-timestamp, saved by fetch_clip).
        segs = [{"start": 0.0, "end": 3.0, "text": " Hello there."},
                {"start": 3.0, "end": 7.5, "text": " Who is it?"},
                {"start": 7.5, "end": 14.0, "text": " Bye."}]
        post = self._run(segs, clip_start=self.START - 2000)
        url, headers, clips_dir = self.fetched
        self.assertEqual(url, "https://192.0.2.1:7444" + self.BODY["reqUrl"])
        self.assertEqual(headers["x-ident"], "FCECDAAABBCC")
        self.assertEqual(post.call_args.args[0],
                         "https://192.0.2.1:7444/internal/aiprocessors/speech-to-text")
        self.assertEqual(post.call_args.kwargs["headers"]["x-type"], "UP-AI-KEY")
        S = self.START
        self.assertEqual(post.call_args.kwargs["json"], {
            "camera": "cam1", "event": "ev1", "stt": [
                {"startMs": S, "endMs": S + 1000, "text": "Hello there."},
                {"startMs": S + 1000, "endMs": S + 5500, "text": "Who is it?"},
                {"startMs": S + 5500, "endMs": self.END, "text": "Bye."}]})
        self.assertEqual(os.listdir(clips_dir), [])
        line = "\n".join(self.logs.output)
        self.assertIn("3 segments", line)
        self.assertNotIn("Hello", line)  # no transcript at INFO

    def test_request_start_without_export_start(self):
        post = self._run([{"start": 1.0, "end": 2.0, "text": "Hi"}])
        self.assertEqual(post.call_args.kwargs["json"]["stt"],
                         [{"startMs": self.START + 1000, "endMs": self.START + 2000,
                           "text": "Hi"}])

    def test_empty_transcript_posts_empty_list(self):
        post = self._run([{"start": 0.0, "end": 10.0, "text": " . "}])
        self.assertEqual(post.call_args.kwargs["json"]["stt"], [])

    def test_failures_post_nothing(self):
        post = self._run([], fetch_ok=False)
        post.assert_not_called()
        post = self._run(None, error=RuntimeError("HTTP 500"))
        post.assert_not_called()
        self.assertIn("HTTP 500", "\n".join(self.logs.output))

    def test_queue_info_counts_stt(self):
        stats = {"queued": 2, "queued_stt": 1, "running": 1, "running_stt": 1}
        with mock.patch.object(ucp4_client, "_task_stats", stats):
            reply = ucp4_client.handle_action({"action": "getTaskQueueInfo"}, {}, self.DEVICE)
        self.assertEqual((reply["UI_AUTO_STT"], reply["UI_TASK_NUM"]), (2, 3))


class TestEnhanceGroupCounting(unittest.TestCase):
    def test_worker_counts_group(self):
        import queue
        orig = dict(ucp4_client._task_stats)
        self.addCleanup(lambda: (ucp4_client._task_stats.clear(),
                                 ucp4_client._task_stats.update(orig)))
        for k in ucp4_client._task_stats:
            ucp4_client._task_stats[k] = 0
        ucp4_client._task_stats.update(queued=1, queued_enhance=1)
        seen = []
        q = queue.Queue()
        q.put((ucp4_client.time.monotonic(), "enhanceImage",
               lambda: seen.append(dict(ucp4_client._task_stats)), (), "enhance"))
        with mock.patch.object(q, "get", side_effect=[q.get_nowait(), SystemExit]):
            with self.assertRaises(SystemExit):
                ucp4_client._task_worker(q)
        self.assertEqual((seen[0]["running_enhance"], seen[0]["queued_enhance"]), (1, 0))
        self.assertEqual(ucp4_client._task_stats["running_enhance"], 0)


class TestOnDemandSummary(_StateDirTest):
    TS = 1_760_000_005_000
    TASK = {"targetUri": ":7968/on_demand_inference", "timeoutMs": 15000,
            "resUrl": "https://192.0.2.5:7444/camera-upload/tok",
            "payload": {"cameraId": "cam1", "eventId": "u1", "timestamp": TS,
                        "videoUrl": "/internal/aiprocessors/video/export?camera=cam1"
                                    f"&start={TS - 5000}&end={TS + 5000}&format=ubv"}}

    def _run(self, env, describe="A dog runs."):
        import cv2
        import numpy as np
        self.extracted = []

        def extract(clip, start, moments):
            self.extracted.append((start, list(moments)))
            path = os.path.join(self.d, "f.jpg")
            cv2.imwrite(path, np.zeros((20, 20, 3), np.uint8))
            return {int(moments[0]): path}

        post = mock.Mock(return_value=mock.Mock(status_code=200, text="{}"))
        self.fetch = mock.Mock(return_value="/x.mp4")
        with mock.patch.dict(os.environ, env or {}), \
                mock.patch.object(ucp4_client.clip_fetch, "fetch_clip", self.fetch), \
                mock.patch.object(ucp4_client.clip_fetch, "extract_frames", extract), \
                mock.patch.object(ucp4_client.clip_fetch, "prune", mock.Mock()), \
                mock.patch.object(ucp4_client.vlm_describe, "describe", return_value=describe), \
                mock.patch.object(ucp4_client.requests, "post", post):
            ucp4_client._on_demand_summary("192.0.2.5", "fcecdaaabbcc", self.TASK)
        return post

    def test_description_json(self):
        post = self._run({"DIYKEY_VLM": "mlx"})
        self.assertIn("format=mp4", self.fetch.call_args.args[0])
        self.assertEqual(self.extracted, [(self.TS - 5000, [self.TS])])
        self.assertEqual(post.call_args.args[0], self.TASK["resUrl"])
        # camera-upload resolves only on exactly application/json (M/854445:82-90).
        self.assertEqual(post.call_args.kwargs["headers"]["Content-Type"], "application/json")
        self.assertEqual(json.loads(post.call_args.kwargs["data"]), {"description": "A dog runs."})

    def test_error_when_off_or_empty(self):
        post = self._run({"DIYKEY_VLM": "off"})
        self.fetch.assert_not_called()
        self.assertIn("error", json.loads(post.call_args.kwargs["data"]))
        post = self._run({"DIYKEY_VLM": "mlx"}, describe=None)
        self.assertEqual(json.loads(post.call_args.kwargs["data"]), {"error": "no description"})

    def test_offset_timestamp(self):
        self.assertEqual(ucp4_client._on_demand_frame_ms(self.TS, 0), self.TS)
        self.assertEqual(ucp4_client._on_demand_frame_ms(5000, self.TS - 5000), self.TS)

    def test_runs_on_own_thread_not_queue(self):
        submit, thread = mock.Mock(), mock.Mock()
        device = {"console_host": "192.0.2.5", "mac_nosep": "fcecdaaabbcc"}
        with mock.patch.object(ucp4_client, "_submit_task", submit), \
                mock.patch.object(ucp4_client.threading, "Thread", thread):
            self.assertEqual(ucp4_client.handle_action({"action": "RequestAI"}, self.TASK,
                                                       device), {})
        submit.assert_not_called()
        self.assertIs(thread.call_args.kwargs["target"], ucp4_client._fast_lane_run)
        self.assertIs(thread.call_args.kwargs["args"][0], ucp4_client._on_demand_summary)
        thread.return_value.start.assert_called_once()

    def test_fast_lane_counted_while_running(self):
        seen = []
        ucp4_client._fast_lane_run(lambda: seen.append(ucp4_client._fast_lane_count()))
        self.assertEqual((seen, ucp4_client._fast_lane_count()), ([1], 0))


class TestFastReverification(_StateDirTest):
    """fastReverification (aikey-fw syswrapper.sh:3324-3640) with downloads and model mocked."""
    URL = "/internal/aiprocessors/video/export?start=1&end=2"
    META = [{"ts": 1000, "roi": [{"objectType": "person", "trackerID": 7,
                                  "coord": [0, 0, 500, 500], "confidence": 80}]},
            {"ts": 2000, "roi": [{"objectType": "person", "trackerID": 7,
                                  "coord": [0, 0, 500, 500], "confidence": 80}]}]

    def setUp(self):
        super().setUp()
        self.post = mock.Mock(return_value=mock.Mock(status_code=200, text="{}"))
        self.fetched = []

        def fetch_image(url, headers, cert, path):
            self.fetched.append(url)
            if url.endswith("bad"):
                return None
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(b"jpg")
            return path

        self.tagger = object()
        self.verify = mock.Mock(side_effect=lambda t, frames, params: {
            "cameraId": params["camera"], "eventId": params["event"], "status": "success",
            "inferMs": 5, "verificationResults": [{"thumbnailMs": ts} for ts in frames]})
        for target, attr, value in (
                (ucp4_client.clip_fetch, "fetch_image", fetch_image),
                (ucp4_client.clip_fetch, "prune", mock.Mock()),
                (ucp4_client, "_get_tagger", mock.Mock(return_value=self.tagger)),
                (ucp4_client.second_verifier, "verify", self.verify),
                (ucp4_client.requests, "post", self.post)):
            p = mock.patch.object(target, attr, value)
            p.start()
            self.addCleanup(p.stop)

    def _body(self, **kw):
        return {"camera": "cam1", "event": "ev1", "start": 500, "end": 2500,
                "reqUrl": ["/internal/aiprocessors/image/a", "/internal/aiprocessors/image/b"],
                "resUrl": "/internal/aiprocessors/reverification", "ramType": "fastReverification",
                "thumbnailMs": [1000, 2000], "thumbnailMeta": self.META, **kw}

    def _run(self, body):
        ucp4_client._handle_fast_reverification("192.0.2.5", "fcecdaaabbcc", body)

    def test_image_mode_posts_reverification_field(self):
        self._run(self._body())
        self.assertEqual(self.fetched, ["https://192.0.2.5:7444/internal/aiprocessors/image/a",
                                        "https://192.0.2.5:7444/internal/aiprocessors/image/b"])
        self.assertEqual(sorted(self.verify.call_args.args[1]), [1000, 2000])
        self.assertEqual(self.verify.call_args.args[2]["score_threshold"], 0.8)
        self.assertEqual(self.post.call_args.args[0],
                         "https://192.0.2.5:7444/internal/aiprocessors/reverification")
        kw = self.post.call_args.kwargs
        self.assertEqual(kw["headers"], {"x-ident": "FCECDAAABBCC", "x-type": "UP-AI-KEY",
                                         "x-sysid": "0xa5f0"})
        self.assertEqual(list(kw["files"]), ["reverification"])
        name, payload, ctype = kw["files"]["reverification"]
        self.assertEqual(ctype, "application/json")
        self.assertEqual(json.loads(payload)["eventId"], "ev1")
        self.assertIn("cert", kw)

    def test_failed_download_and_missing_meta_are_skipped(self):
        body = self._body(reqUrl=["/x/bad", "/x/ok"])
        self._run(body)
        self.assertEqual(sorted(self.verify.call_args.args[1]), [2000])
        self._run(self._body(thumbnailMeta=self.META[:1]))
        self.assertEqual(sorted(self.verify.call_args.args[1]), [1000])

    def test_length_mismatch_aborts_without_post(self):
        with self.assertLogs("ucp4-client", "WARNING"):
            self._run(self._body(reqUrl=["/x/a"]))
        self.post.assert_not_called()

    def test_video_mode_extracts_frames(self):
        def extract(clip, start, moments):
            self.extract_args = (clip, start, moments)
            return {}
        with mock.patch.object(ucp4_client.clip_fetch, "fetch_clip",
                               mock.Mock(return_value="/x.mp4")) as fc, \
                mock.patch.object(ucp4_client.clip_fetch, "extract_frames", extract):
            self._run(self._body(reqUrl=self.URL))
        self.assertEqual(self.extract_args, ("/x.mp4", 500, [1000, 2000]))
        self.assertTrue(fc.call_args.args[0].startswith("https://192.0.2.5:7444/internal/"))
        self.post.assert_called_once()

    def test_placeholder_without_detector(self):
        with mock.patch.object(ucp4_client, "_get_tagger", return_value=None):
            self._run(self._body())
        result = json.loads(self.post.call_args.kwargs["files"]["reverification"][1])
        self.assertEqual({r["modelRunStatus"] for r in result["verificationResults"]},
                         {"skipped"})
        self.verify.assert_not_called()

    def test_action_queued_through_task_pool(self):
        submit = mock.Mock(return_value=True)
        device = {"console_host": "192.0.2.5", "mac_nosep": "fcecdaaabbcc"}
        with mock.patch.object(ucp4_client, "_submit_task", submit):
            self.assertEqual(ucp4_client.handle_action({"action": "fastReverification"},
                                                       self._body(), device), {})
        self.assertEqual(submit.call_args.args[:2],
                         ("fastReverification", ucp4_client._handle_fast_reverification))


class TestEnhanceImageGroup(_StateDirTest):
    BODY = {"reqUrl": "/internal/aiprocessors/recognition/face/groups/g1/image?t=5",
            "resUrl": "/internal/aiprocessors/image/enhanced-group",
            "smartDetectObjectGroup": "g1", "imageUpdatedAt": 1760000000000}

    def _run(self, env, body=None):
        def fetch(url, headers, cert, path):
            self.fetched = url
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(b"orig")
            return path

        post = mock.Mock(return_value=mock.Mock(status_code=200, text="{}"))
        with mock.patch.dict(os.environ, env or {}), \
                mock.patch.object(ucp4_client.clip_fetch, "fetch_image", fetch), \
                mock.patch.object(ucp4_client.face_enhance, "enhance",
                                  mock.Mock(return_value=b"new")), \
                mock.patch.object(ucp4_client.requests, "post", post):
            ucp4_client._handle_enhance_image_group("192.0.2.5", "fcecdaaabbcc",
                                                    body or self.BODY)
        return post

    def test_upload_fields_follow_firmware(self):
        post = self._run({"DIYKEY_FACE_ENHANCE": "1"})
        self.assertEqual(post.call_args.args[0],
                         "https://192.0.2.5:7444/internal/aiprocessors/image/enhanced-group")
        files = post.call_args.kwargs["files"]
        # syswrapper.sh upload_image_group: file, imageUpdatedAt, type=face, group; no camera.
        self.assertEqual(files["file"][1], b"new")
        self.assertEqual(files["imageUpdatedAt"], (None, "1760000000000"))
        self.assertEqual(files["type"], (None, "face", "text/plain"))
        self.assertEqual(files["smartDetectObjectGroup"], (None, "g1", "text/plain"))
        self.assertNotIn("camera", files)

    def test_original_when_enhance_off(self):
        self.assertEqual(self._run({"DIYKEY_FACE_ENHANCE": "0"})
                         .call_args.kwargs["files"]["file"][1], b"orig")

    def test_missing_group_or_resurl_is_skipped(self):
        for bad in ({**self.BODY, "smartDetectObjectGroup": None},
                    {**self.BODY, "resUrl": None}):
            with self.assertLogs("ucp4-client", "WARNING"):
                self._run({}, bad).assert_not_called()

    def test_action_queued_counted_and_not_ack_only(self):
        self.assertNotIn("enhanceImageGroup", ucp4_client.ACK_ONLY_ACTIONS)
        submit = mock.Mock(return_value=True)
        device = {"console_host": "192.0.2.5", "mac_nosep": "fcecdaaabbcc"}
        with mock.patch.object(ucp4_client, "_submit_task", submit):
            ucp4_client.handle_action({"action": "enhanceImageGroup"}, self.BODY, device)
        (kind, fn, _args), kw = submit.call_args
        self.assertEqual((kind, fn, kw), ("enhanceImageGroup",
                                          ucp4_client._handle_enhance_image_group,
                                          {"group": "enhance"}))


class TestDeepDescribe(_StateDirTest):
    TASK = {"targetUri": ":7968/describe", "timeoutMs": 30000,
            "resUrl": "/internal/aiprocessors/descriptions/t1",
            "payload": {"camera": "cam1", "event": "ev1", "pass": "close",
                        "promptProfile": "session-v1",
                        "videos": [{"reqUrl": "/internal/aiprocessors/video/export?camera=cam1"
                                              "&start=1000&end=9000&format=ubv",
                                    "objects": [{"ts": 2000}, {"ts": 4000}, {"ts": 3000}]}]}}

    def _run(self, task=None, text="A person walks.", env=None, tags=None, vec=None,
             clip="/c.mp4", frame=True, version=None, vlm=True, detections=(), describe=None,
             received=None, shape=(4, 4, 3)):
        import numpy as np
        post = mock.Mock(return_value=mock.Mock(status_code=200, text="{}"))
        tagger = mock.Mock()
        tagger.tag_frame.return_value = [{"tag": t} for t in tags or []]
        tagger.detect.return_value = list(detections)
        with mock.patch.dict(os.environ, env or {}), \
                mock.patch.object(ucp4_client.clip_fetch, "fetch_clip",
                                  mock.Mock(return_value=clip)) as fc, \
                mock.patch.object(ucp4_client.clip_fetch, "extract_frames",
                                  mock.Mock(return_value={3000: "/f.jpg"})) as ef, \
                mock.patch.object(ucp4_client.clip_fetch, "prune"), \
                mock.patch("cv2.imread", return_value=np.zeros(shape, "uint8")
                           if frame else None), \
                mock.patch.object(ucp4_client.vlm_describe, "enabled", return_value=vlm), \
                mock.patch.object(ucp4_client.vlm_describe, "describe",
                                  describe or mock.Mock(return_value=text)) as self.describe, \
                mock.patch.object(ucp4_client, "_get_tagger",
                                  mock.Mock(return_value=tagger if tags is not None else None)), \
                mock.patch.object(ucp4_client.e5_embed, "passage_embed",
                                  mock.Mock(return_value=vec)) as self.passage, \
                mock.patch.object(ucp4_client.requests, "post", post):
            ucp4_client._handle_describe("192.0.2.5", "fcecdaaabbcc", task or self.TASK,
                                         **({"version": version} if version else {}),
                                         **({"received": received} if received is not None
                                            else {}))
        self.fetch_clip, self.extract = fc, ef
        return post

    def test_vehicle_colour_not_from_frame_tags(self):
        # The frame's "white sedan" may be a parked car; this frame's car crop is IR (no colour).
        post = self._run(tags=["car", "white sedan"], detections=[("car", 0.8, (0, 0, 4, 4))])
        self.assertEqual(post.call_args.kwargs["json"]["labels"], ["vehicleType:car"])

    _WHITE_CAR = [{"tags": [{"tag": "white", "confScore": 0.8},
                            {"tag": "vehicle", "confScore": 0.9}]}]

    def _task(self, *object_types, images=False):
        import copy
        task = copy.deepcopy(self.TASK)
        objs = [{"ts": 3000, "objectType": t} for t in object_types]
        if images:
            task["payload"]["images"] = objs
            task["payload"]["videos"][0]["objects"] = [{"ts": 3000}]
        else:
            task["payload"]["videos"][0]["objects"] = objs
        return task

    def _labels(self, task, attrs=(), tags=("car", "sedan")):
        with mock.patch.object(ucp4_client.ram_tagger, "vehicle_crop_objects",
                               return_value=self._WHITE_CAR) as crop, \
                mock.patch.object(ucp4_client, "_attribute_labels", return_value=list(attrs)):
            body = self._run(task=task, tags=list(tags)).call_args.kwargs["json"]
        return body.get("labels"), crop

    def test_main_object_ranking(self):
        main = ucp4_client._describe_main_object
        self.assertEqual(main(self._task("vehicle", "person")["payload"]), "person")
        self.assertEqual(main(self._task("car", "face")["payload"]), "face")
        self.assertEqual(main(self._task("animal", "car")["payload"]), "vehicle")
        self.assertEqual(main(self._task("vehicle", "person", images=True)["payload"]), "person")
        self.assertIsNone(main(self.TASK["payload"]))
        self.assertIsNone(main({"videos": [None, {"objects": [None]}], "images": None}))

    def test_crop_colour_only_for_a_vehicle_session(self):
        labels, crop = self._labels(self._task("vehicle"))
        self.assertEqual(labels, ["vehicleType:car", "color:white"])
        for task in (self._task("person", "vehicle"), self._task("vehicle", "face"),
                     self._task("vehicle", "person", images=True)):
            labels, crop = self._labels(task, tags=["car", "white sedan", "man"])
            self.assertFalse(any(x.startswith("color:") for x in labels), labels)
            crop.assert_not_called()

    def test_crop_colour_without_object_types_follows_the_frame(self):
        labels, _crop = self._labels(self.TASK)
        self.assertEqual(labels, ["vehicleType:car", "color:white"])
        labels, crop = self._labels(self.TASK, tags=["car", "sedan", "person"])
        self.assertNotIn("color:white", labels)
        crop.assert_not_called()

    def test_vehicle_session_frame_and_box_come_from_the_request(self):
        # Overall middle object is the animal at 2000; the vehicle (main object) is at 3000.
        task = self._task()
        task["payload"]["videos"][0]["objects"] = [
            {"ts": 1500, "objectType": "animal", "coord": [0, 0, 100, 100]},
            {"ts": 2000, "objectType": "animal", "coord": [0, 0, 100, 100]},
            {"ts": 3000, "objectType": "vehicle", "coord": [250, 0, 500, 1000]}]
        with mock.patch.object(ucp4_client.ram_tagger, "vehicle_crop_objects",
                               return_value=self._WHITE_CAR) as crop, \
                mock.patch.object(ucp4_client, "_attribute_labels", return_value=[]) as attrs:
            self._run(task=task, tags=["car"])
        self.assertEqual(self.extract.call_args.args[2], [3000])
        box = (1.0, 0.0, 2.0, 4.0)  # coord on the 4x4 frame
        self.assertEqual(crop.call_args.args[2], box)
        self.assertEqual(attrs.call_args.args[2:], ("vehicle", box))

    def test_no_request_box_without_object_types(self):
        with mock.patch.object(ucp4_client, "_attribute_labels", return_value=[]) as attrs:
            self._run(tags=["car"])
        self.assertEqual(attrs.call_args.args[2:], (None, None))
        self.assertEqual(self.extract.call_args.args[2], [3000])

    def test_bad_request_coord_is_no_box(self):
        import numpy as np
        img = np.zeros((10, 20, 3), "uint8")
        for coord in (None, [1, 2], ["x", 0, 1, 1], [0, 0, 0, 5], "abcd"):
            self.assertIsNone(ucp4_client._request_box(coord, img), coord)
        self.assertEqual(ucp4_client._request_box([500, 100, 250, 500], img),
                         (10.0, 1.0, 5.0, 5.0))

    def test_crop_colour_replaces_the_vlm_colour(self):
        labels, _crop = self._labels(self._task("vehicle"),
                                     attrs=["bodyStyle:pickup", "color:gray"])
        self.assertEqual(labels, ["bodyStyle:pickup", "vehicleType:car", "color:white"])

    def test_vlm_colour_kept_without_a_crop_colour(self):
        labels, _crop = self._labels(self._task("person", "vehicle"),
                                     attrs=["gender:male", "color:gray"])
        self.assertIn("color:gray", labels)
        self.assertEqual(ucp4_client._merge_describe_labels(["vehicleType:car"], ["color:gray"]),
                         ["color:gray", "vehicleType:car"])
        self.assertEqual(ucp4_client._merge_describe_labels(None, ["color:gray"]), ["color:gray"])

    def test_merge_keeps_clothing_colours(self):
        self.assertEqual(ucp4_client._merge_describe_labels(
            ["color:white", "upperClothingColor:red"],
            ["Color:gray", "upperClothingColor:blue", "lowerClothingColor:black"]),
            ["upperClothingColor:blue", "lowerClothingColor:black", "color:white",
             "upperClothingColor:red"])

    _MIXED_TAGS = ("car", "suv", "man", "red shirt", "backpack", "dog")

    def test_vehicle_session_keeps_only_vehicle_tag_labels(self):
        labels, _crop = self._labels(self._task("vehicle", "animal"), tags=self._MIXED_TAGS)
        self.assertEqual(labels, ["vehicleType:suv", "color:white"])

    def test_person_session_drops_vehicle_tag_labels(self):
        for main in ("person", "face"):
            labels, _crop = self._labels(self._task(main, "vehicle", "animal"),
                                         tags=self._MIXED_TAGS)
            self.assertEqual(labels, ["gender:male", "upperClothingColor:red",
                                      "clothingType:shirt", "accessory:backpack"], main)

    def test_animal_session_keeps_only_species(self):
        labels, _crop = self._labels(self._task("animal"), tags=self._MIXED_TAGS)
        self.assertEqual(labels, ["species:dog"])

    def test_tag_labels_of_every_family_without_object_types(self):
        labels, _crop = self._labels(self.TASK, tags=self._MIXED_TAGS)
        self.assertEqual(labels, ["vehicleType:suv", "gender:male", "upperClothingColor:red",
                                  "clothingType:shirt", "accessory:backpack", "species:dog",
                                  "color:white"])

    def test_vlm_vehicle_type_replaces_the_tag_one(self):
        labels, _crop = self._labels(self._task("vehicle"), attrs=["vehicleType:truck"],
                                     tags=["car", "suv"])
        self.assertEqual(labels, ["vehicleType:truck", "color:white"])
        # Namespaces the VLM did not answer keep the tagger's labels.
        labels, _crop = self._labels(self._task("person"), attrs=["gender:female"],
                                     tags=["person", "man", "red shirt"])
        self.assertEqual(labels, ["gender:female", "upperClothingColor:red",
                                  "clothingType:shirt"])

    def test_vlm_value_does_not_replace_tags_without_a_main_object(self):
        self.assertEqual(ucp4_client._merge_describe_labels(["vehicleType:suv"],
                                                            ["vehicleType:truck"]),
                         ["vehicleType:truck", "vehicleType:suv"])
        # Clothing colours are not single-valued (a coat over a shirt).
        self.assertEqual(ucp4_client._merge_describe_labels(
            ["vehicleType:suv", "upperClothingColor:red"],
            ["vehicleType:truck", "upperClothingColor:blue"], "person"),
            ["vehicleType:truck", "upperClothingColor:blue", "upperClothingColor:red"])

    def test_describes_middle_object_frame(self):
        # Bare tags are dropped by Protect's sanitizeSessionLabels; only key:value labels go.
        post = self._run(tags=["person", "man", "red shirt", "night"], version="2.2.8")
        self.assertEqual(post.call_args.args[0],
                         "https://192.0.2.5:7444/internal/aiprocessors/descriptions/t1")
        self.assertEqual(self.extract.call_args.args[1:], (1000, [3000]))  # median ts
        self.assertIn("format=mp4", self.fetch_clip.call_args.args[0])
        body = post.call_args.kwargs["json"]
        self.assertEqual(body, {"camera": "cam1", "event": "ev1", "pass": "close",
                                "description": "A person walks.", "model": "diykey-vlm",
                                "version": "2.2.8",
                                "labels": ["gender:male", "upperClothingColor:red",
                                           "clothingType:shirt"]})

    def test_desc_embedding_is_the_e5_passage_vector(self):
        # Session search ranks smartDetectSessionsSearch.descEmbedding vector(384).
        body = self._run(env={"DIYKEY_E5_MODEL": "/m/e5"}, vec=[0.5] * 384,
                         text="A person walks.").call_args.kwargs["json"]
        self.assertEqual(body["descEmbedding"], [0.5] * 384)
        self.passage.assert_called_once_with("A person walks.")

    def test_desc_embedding_needs_e5(self):
        with mock.patch.dict(os.environ, {"DIYKEY_E5_MODEL": ""}):
            for env in ({}, {"DIYKEY_DESC_EMBED": "1"}, {"DIYKEY_CLIP": "1",
                                                         "DIYKEY_DESC_EMBED": "1"}):
                body = self._run(env=env, vec=[0.5] * 384).call_args.kwargs["json"]
                self.assertNotIn("descEmbedding", body)
                self.passage.assert_not_called()

    def test_desc_embedding_can_be_turned_off(self):
        body = self._run(env={"DIYKEY_E5_MODEL": "/m/e5", "DIYKEY_DESC_EMBED": "0"},
                         vec=[0.5] * 384).call_args.kwargs["json"]
        self.assertNotIn("descEmbedding", body)

    def test_desc_embedding_wrong_dimension_or_failure_is_omitted(self):
        env = {"DIYKEY_E5_MODEL": "/m/e5"}
        self.assertNotIn("descEmbedding",
                         self._run(env=env, vec=[0.5] * 768).call_args.kwargs["json"])
        self.assertNotIn("descEmbedding", self._run(env=env, vec=None).call_args.kwargs["json"])

    def test_images_variant_and_failure_reports_empty_description(self):
        task = {**self.TASK, "payload": {"camera": "cam1", "event": "ev1", "pass": "open",
                                         "images": [{"reqUrl": "/internal/aiprocessors/image/i1",
                                                     "thumbnailId": "i1"}]}}
        import numpy as np
        fetched = []

        def fetch(url, headers, cert, path):
            fetched.append(url)
            return path

        with mock.patch.object(ucp4_client.clip_fetch, "fetch_image", fetch):
            post = self._run(task=task)
        self.assertEqual(fetched, ["https://192.0.2.5:7444/internal/aiprocessors/image/i1"])
        self.assertEqual(post.call_args.kwargs["json"]["description"], "A person walks.")
        # No frame -> empty description + failed: Protect completes the task for a retry.
        body = self._run(frame=False, clip=None).call_args.kwargs["json"]
        self.assertEqual(body["description"], "")
        self.assertTrue(body["failed"])
        body = self._run(text=None).call_args.kwargs["json"]
        self.assertEqual((body["description"], body["failed"][0]["reason"]),
                         ("", "no description"))

    IMAGES_TASK = {**TASK, "payload": {"camera": "cam1", "event": "ev1", "pass": "open",
                                       "images": [{"reqUrl": "/internal/aiprocessors/image/i1",
                                                   "thumbnailId": "i1", "objectId": "o1"},
                                                  {"reqUrl": "/internal/aiprocessors/image/i2",
                                                   "thumbnailId": "i2", "objectId": "o2"},
                                                  {"reqUrl": "/internal/aiprocessors/image/i3",
                                                   "thumbnailId": "i3"}]}}

    def test_failed_echoes_request_image_object_ids(self):
        # An image without an objectId is left out rather than sent as null.
        with mock.patch.object(ucp4_client.clip_fetch, "fetch_image",
                               mock.Mock(return_value=None)):
            body = self._run(task=self.IMAGES_TASK, frame=False).call_args.kwargs["json"]
        self.assertEqual(body["description"], "")
        self.assertEqual(body["failed"], [{"objectId": "o1", "reason": "no frame"},
                                          {"objectId": "o2", "reason": "no frame"}])
        body = self._run(task=self.IMAGES_TASK, vlm=False).call_args.kwargs["json"]
        self.assertEqual([f.get("objectId") for f in body["failed"]], ["o1", "o2"])
        self.assertTrue(all(f["reason"] for f in body["failed"]))

    def test_failed_without_image_object_ids_keeps_reason_only(self):
        # videos variant: no objectId to echo.
        body = self._run(text=None).call_args.kwargs["json"]
        self.assertEqual(body["failed"], [{"reason": "no description"}])

    # Deadline: just under Protect's own describe task timeout, from the task's arrival.

    def _clocked(self, at_describe, **kw):
        """_run with a fake clock: 0 when the task arrives, ``at_describe`` from the summary
        call on."""
        clock = [0.0]

        def describe(img, **kwargs):
            clock[0] = at_describe
            return "A person walks."

        fake_time = mock.Mock(wraps=time)
        fake_time.monotonic.side_effect = lambda: clock[0]
        with mock.patch.object(ucp4_client, "time", fake_time):
            post = self._run(describe=mock.Mock(side_effect=describe), received=0.0, **kw)
        return post.call_args.kwargs["json"]

    def _at(self, now, **kw):
        """_run with the clock stopped at ``now`` and the task arrived at 0."""
        fake_time = mock.Mock(wraps=time)
        fake_time.monotonic.return_value = now
        with mock.patch.object(ucp4_client, "time", fake_time):
            return self._run(received=0.0, **kw).call_args.kwargs["json"]

    def test_deadline_is_under_protects_describe_timeout(self):
        self.assertLess(ucp4_client.DESCRIBE_DEADLINE_S, 180)

    def test_summary_gets_its_own_limit_or_the_time_left(self):
        self._at(1.0)
        self.assertEqual(self.describe.call_args.kwargs["timeout"],
                         ucp4_client.vlm_describe.OPENAI_TIMEOUT_S)
        self._at(1.0, env={"DIYKEY_VLM_TIMEOUT": "60"})
        self.assertEqual(self.describe.call_args.kwargs["timeout"], 60.0)
        self._at(ucp4_client.DESCRIBE_DEADLINE_S - 5)  # a slow frame fetch or a long queue
        self.assertEqual(self.describe.call_args.kwargs["timeout"], 5.0)

    def test_describe_that_waited_in_the_queue_is_still_described(self):
        body = self._at(40.0)
        self.assertEqual(body["description"], "A person walks.")
        self.assertNotIn("failed", body)

    def test_out_of_time_posts_a_failure_without_describing(self):
        for now, env in ((ucp4_client.DESCRIBE_DEADLINE_S - 1, {}),
                         (40.0, {"DIYKEY_DESCRIBE_DEADLINE_S": "30"})):
            body = self._at(now, env=env)
            self.describe.assert_not_called()
            self.assertEqual((body["description"], body["failed"]),
                             ("", [{"reason": "out of time"}]), env)

    def test_deadline_setting(self):
        ucp4_client._describe_deadline_warned.clear()
        self.addCleanup(ucp4_client._describe_deadline_warned.clear)
        deadline = ucp4_client._describe_deadline_s
        self.assertEqual(deadline({}), ucp4_client.DESCRIBE_DEADLINE_S)
        self.assertEqual(deadline({"DIYKEY_DESCRIBE_DEADLINE_S": "600"}), 600.0)
        for bad in ("soon", "0", "-5", "9", "1801"):
            with self.assertLogs("ucp4-client", "WARNING"):
                self.assertEqual(deadline({"DIYKEY_DESCRIBE_DEADLINE_S": bad}),
                                 ucp4_client.DESCRIBE_DEADLINE_S, bad)
        with self.assertNoLogs("ucp4-client", "WARNING"):  # once per value
            deadline({"DIYKEY_DESCRIBE_DEADLINE_S": "soon"})

    def _person_attrs_task(self):
        task = self._task()
        task["payload"]["videos"][0]["objects"] = [
            {"ts": 3000, "objectType": "person", "coord": [250, 0, 500, 1000]}]
        config.write_describe_prompts(self.d, {"configHash": "h", "decoded": {
            "person": {"systemPrompt": "SYS person", "userPrompt": "Describe person"}}})
        return task

    def test_attributes_share_the_deadline_with_the_summary(self):
        task = self._person_attrs_task()
        with mock.patch.object(ucp4_client.vlm_describe, "attributes",
                               return_value=["gender:female"]) as attrs:
            body = self._clocked(60.0, task=task, env={"DIYKEY_DESCRIBE_ATTRS": "1"},
                                 shape=(100, 100, 3))
        self.assertEqual(attrs.call_args.kwargs["timeout"],
                         ucp4_client.DESCRIBE_DEADLINE_S - 60.0)
        self.assertEqual(body["labels"], ["gender:female"])

    def test_slow_summary_skips_the_attributes(self):
        task = self._person_attrs_task()
        with mock.patch.object(ucp4_client.vlm_describe, "attributes",
                               return_value=["gender:female"]) as attrs:
            body = self._clocked(ucp4_client.DESCRIBE_DEADLINE_S - 1, task=task,
                                 env={"DIYKEY_DESCRIBE_ATTRS": "1"}, shape=(100, 100, 3))
        attrs.assert_not_called()
        self.assertEqual(body["description"], "A person walks.")
        self.assertNotIn("labels", body)

    # Malformed requests still get their failure POST.

    def test_null_and_malformed_entries_are_skipped(self):
        task = self._task()
        task["payload"]["videos"] = [None, "x", {"reqUrl": None, "objects": [{"ts": 1}]},
                                     {"reqUrl": self.TASK["payload"]["videos"][0]["reqUrl"],
                                      "objects": [None, {"ts": "soon"}, {"ts": True},
                                                  {"ts": 3000}, 7]}]
        task["payload"]["images"] = [None, 5]
        body = self._run(task=task).call_args.kwargs["json"]
        self.assertEqual(body["description"], "A person walks.")
        self.assertEqual(self.extract.call_args.args[1:], (1000, [3000]))

    def test_non_list_entries_are_no_frame(self):
        for payload in ({"videos": {"reqUrl": "x"}, "images": None},
                        {"videos": [{"reqUrl": "/v?start=abc", "objects": [{"ts": 3000}]}],
                         "images": "nope"},
                        {"videos": [{"reqUrl": "/v?start=1000", "objects": 3}]}):
            task = {**self.TASK, "payload": {"camera": "cam1", "event": "ev1", **payload}}
            body = self._run(task=task).call_args.kwargs["json"]
            self.assertEqual((body["description"], body["failed"]),
                             ("", [{"reason": "no frame"}]), payload)

    def test_frame_error_still_posts_the_failure(self):
        with mock.patch.object(ucp4_client, "_describe_frame",
                               side_effect=RuntimeError("bad request")), \
                self.assertLogs("ucp4-client", "WARNING"):
            body = self._run(task=self.IMAGES_TASK).call_args.kwargs["json"]
        self.assertEqual(body["description"], "")
        self.assertEqual(body["failed"], [{"objectId": "o1", "reason": "no frame"},
                                          {"objectId": "o2", "reason": "no frame"}])

    def test_labels_error_still_posts_the_description(self):
        with mock.patch.object(ucp4_client, "_attribute_labels",
                               side_effect=RuntimeError("detector")), \
                self.assertLogs("ucp4-client", "WARNING"):
            body = self._run(tags=["person"]).call_args.kwargs["json"]
        self.assertEqual(body["description"], "A person walks.")
        self.assertNotIn("labels", body)

    def _fetched_images(self, images):
        task = {**self.TASK, "payload": {"camera": "cam1", "event": "ev1", "pass": "open",
                                         "images": images}}
        fetched = []

        def fetch(url, headers, cert, path):
            fetched.append(url.rsplit("/", 1)[-1])
            return path

        with mock.patch.object(ucp4_client.clip_fetch, "fetch_image", fetch):
            self._run(task=task)
        return fetched

    def test_image_fallback_takes_the_main_object(self):
        def image(i, kind):
            return {"reqUrl": f"/internal/aiprocessors/image/{i}", "objectId": i,
                    "objectType": kind}
        # person outranks vehicle, so the person's image is described, not the first one.
        self.assertEqual(self._fetched_images([image("i1", "vehicle"), image("i2", "person")]),
                         ["i2"])
        self.assertEqual(self._fetched_images([image("i1", "car"), image("i2", "animal")]),
                         ["i1"])
        self.assertEqual(self._fetched_images([{"reqUrl": "/internal/aiprocessors/image/i1"},
                                               {"reqUrl": "/internal/aiprocessors/image/i2"}]),
                         ["i1"])

    def test_version_is_a_string_on_success_and_failure(self):
        # Protect only accepts a string here.
        self.assertEqual(self._run(version="2.2.8").call_args.kwargs["json"]["version"],
                         "2.2.8")
        body = self._run(text=None, version="2.2.8").call_args.kwargs["json"]
        self.assertEqual((body["version"], body["description"]), ("2.2.8", ""))
        self.assertNotIn("version", self._run().call_args.kwargs["json"])

    def test_dispatch_passes_reported_firmware_version(self):
        submit = mock.Mock(return_value=True)
        device = {"console_host": "192.0.2.1", "mac_nosep": "fcecdaaabbcc",
                  "version": "2.2.8"}
        with mock.patch.object(ucp4_client, "_submit_task", submit), \
                mock.patch.object(ucp4_client.config, "pinned_fw_version",
                                  return_value=None):
            t0 = time.monotonic()
            ucp4_client.handle_action({"action": "RequestAI"}, self.TASK, device)
        args = submit.call_args.args[2]
        self.assertEqual(args[:4], ("192.0.2.1", "fcecdaaabbcc", self.TASK, "2.2.8"))
        # When the task arrived: the describe deadline counts from it.
        self.assertTrue(t0 <= args[4] <= time.monotonic(), args[4])

    def test_action_dispatch(self):
        submit = mock.Mock(return_value=True)
        device = {"console_host": "192.0.2.5", "mac_nosep": "fcecdaaabbcc", "version": "2.2.8"}
        with mock.patch.object(ucp4_client, "_submit_task", submit):
            ucp4_client.handle_action({"action": "RequestAI"}, self.TASK, device)
            ucp4_client.handle_action(
                {"action": "RequestAI"},
                {"targetUri": ":7445/generate-embeddings", "resUrl": "/x"}, device)
        self.assertEqual([c.args[0] for c in submit.call_args_list],
                         ["describe", "generateEmbeddings"])


class TestGenerateEmbeddings(unittest.TestCase):
    def test_reports_failed_without_a_reid_model(self):
        post = mock.Mock(return_value=mock.Mock(status_code=200, text="{}"))
        task = {"targetUri": ":7445/generate-embeddings",
                "resUrl": "/internal/aiprocessors/embeddings/t9",
                "payload": {"camera": "cam1", "event": "ev1",
                            "images": [{"objectId": "o1", "thumbnailId": "i1"}]}}
        with mock.patch.object(ucp4_client.requests, "post", post):
            ucp4_client._handle_generate_embeddings("192.0.2.5", "fcecdaaabbcc", task)
        self.assertEqual(post.call_args.args[0],
                         "https://192.0.2.5:7444/internal/aiprocessors/embeddings/t9")
        body = post.call_args.kwargs["json"]
        self.assertEqual(body["embeddings"], [])
        self.assertEqual(body["failed"], [{"objectId": "o1", "reason": "no re-ID model"}])


class TestReidEmbed(unittest.TestCase):
    def _task(self):
        return {"resUrl": "/internal/aiprocessors/embeddings/t9",
                "payload": {"camera": "cam1", "event": "ev1",
                            "images": [{"objectId": "o1", "reqUrl": "/internal/aiprocessors/image/i1"},
                                       {"objectId": "o2", "reqUrl": "/internal/aiprocessors/image/i2"}]}}

    def test_handler_reply_shape(self):
        post = mock.Mock(return_value=mock.Mock(status_code=200, text="{}"))
        vecs = iter([[0.1] * 512, None])
        with mock.patch.dict(os.environ, {"DIYKEY_REID_MODEL": "/m.pth"}), \
                mock.patch.object(ucp4_client, "STATE_DIR", "/tmp/x"), \
                mock.patch.object(ucp4_client.clip_fetch, "fetch_image", return_value="/tmp/x.jpg"), \
                mock.patch("cv2.imread", return_value=object()), \
                mock.patch.object(ucp4_client.reid_model, "embed_raw", lambda _i: next(vecs)), \
                mock.patch.object(ucp4_client.requests, "post", post):
            ucp4_client._handle_generate_embeddings("192.0.2.5", "fcecdaaabbcc", self._task())
        body = post.call_args.kwargs["json"]
        self.assertEqual(len(body["embeddings"]), 1)
        e = body["embeddings"][0]
        self.assertEqual((e["objectId"], e["dim"], len(e["reidEmbed"])), ("o1", 512, 512))
        self.assertEqual(body["failed"], [{"objectId": "o2", "reason": "embed failed"}])


class TestRoiShapes(unittest.TestCase):
    """thumbnailMeta.roi is one object in Protect's schema; some paths send a list."""

    def test_video_objects_accepts_one_roi_object(self):
        import numpy as np
        body = {"thumbnailMeta": [{"ts": 1000,
                                   "roi": {"coord": [10, 10, 50, 50], "trackerID": 7}}]}
        with mock.patch("cv2.imread", return_value=np.zeros((100, 100, 3), np.uint8)):
            objs = ucp4_client._video_objects(body, {1000: "f.jpg"})
        self.assertEqual([o["trackerID"] for o in objs], [7])

    def test_placeholder_accepts_one_roi_object(self):
        out = ucp4_client._second_verifier_result({
            "camera": "c", "event": "e",
            "thumbnailMeta": [{"ts": 1, "roi": {"objectType": "person", "trackerID": 7}}]})
        self.assertEqual(out["verificationResults"][0]["trackerID"], 7)

    def test_placeholder_keeps_the_cameras_confidence(self):
        out = ucp4_client._second_verifier_result({
            "thumbnailMeta": [{"ts": 1, "roi": {"objectType": "person", "trackerID": 7,
                                                "confidence": 64}},
                              {"ts": 2, "roi": {"objectType": "vehicle", "trackerID": 8}}]})
        rows = out["verificationResults"]
        self.assertEqual([r["detectionConfidence"] for r in rows], [0.64, 0.0])
        self.assertEqual([r["detectedAs"] for r in rows], ["person", "vehicle"])

    def test_second_verifier_accepts_one_roi_object(self):
        out = ucp4_client.second_verifier.verify(None, {}, {
            "event": "e",
            "thumbnailMeta": [{"ts": 1, "roi": {"objectType": "person", "trackerID": 7}}]})
        self.assertEqual(out["verificationResults"][0]["trackerID"], 7)

    def test_legacy_body_types_derive_a_vehicle(self):
        for otype in ("suv", "van", "bicycle", "pickup truck"):
            body = {"ramType": "videoWithRecognition",
                    "roiMeta": [{"ts": 1, "roi": [{"coord": [1, 2, 3, 4],
                                                   "objectType": otype, "trackerId": 9}]}]}
            derived = ucp4_client._roi_derived_metas(body)
            self.assertEqual(derived["vehicle"][0]["roi"]["objectType"], otype)


class TestVerifyWindow(unittest.TestCase):
    def test_covering_export_is_unchanged(self):
        url = "/proxy/protect/api/video/export?camera=c&start=1000&end=9000"
        self.assertEqual(ucp4_client._verify_window(url, [2000, 5000]), (url, 1000))

    def test_zero_length_export_is_widened(self):
        # One thumbnail: Protect's export has start == end.
        url, start = ucp4_client._verify_window("/x/export?camera=c&start=1000&end=1000", [5750])
        self.assertEqual(start, 3750)
        self.assertIn("start=3750", url)
        self.assertIn("end=7750", url)
        self.assertIn("camera=c", url)

    def test_export_without_times_is_unchanged(self):
        self.assertEqual(ucp4_client._verify_window("/x/export?camera=c", [5]), ("/x/export?camera=c", 5))


class TestRequestAiUrl(unittest.TestCase):
    def test_posts_a_relative_resurl_on_the_console(self):
        post = mock.Mock(return_value=mock.Mock(status_code=200, text="{}"))
        body = {"resUrl": "/internal/aiprocessors/reverify",
                "targetUri": ":7444/v1/models/second_verifier_mlabel/inference",
                "payload": {"action": "classify", "params": {}}}
        with mock.patch.object(ucp4_client.requests, "post", post), \
                mock.patch.object(ucp4_client, "_verify_from_clip", return_value=None):
            ucp4_client._post_request_ai_result("192.0.2.5", "fec", body)
        self.assertEqual(post.call_args.args[0],
                         "https://192.0.2.5:7444/internal/aiprocessors/reverify")

    def test_verify_from_clip_uses_the_console_host(self):
        with mock.patch.object(ucp4_client, "STATE_DIR", "/tmp/x"), \
                mock.patch.object(ucp4_client, "_get_tagger", return_value=object()), \
                mock.patch.object(ucp4_client.clip_fetch, "fetch_clip",
                                  return_value=None) as fetch:
            self.assertIsNone(ucp4_client._verify_from_clip(
                {"event": "e", "reqUrl": "/internal/x?start=1",
                 "thumbnailMeta": [{"ts": 1, "roi": {"objectType": "person", "trackerID": 7}}]},
                "fec", "192.0.2.5"))
        self.assertEqual(fetch.call_args.args[0],
                         "https://192.0.2.5:7444/internal/x?start=1&format=mp4")


class TestRequestAiModels(unittest.TestCase):
    def _post(self, target, params=None):
        post = mock.Mock(return_value=mock.Mock(status_code=200, text="{}"))
        body = {"resUrl": "/internal/aiprocessors/x", "targetUri": target,
                "payload": {"action": "classify", "params": params or {}}}
        with mock.patch.object(ucp4_client.requests, "post", post), \
                mock.patch.object(ucp4_client, "_verify_from_clip", return_value=None):
            ucp4_client._post_request_ai_result("192.0.2.5", "fec", body)
        return post.call_args.kwargs["json"]

    def test_ppe_mlabel_uses_the_verifier_schema(self):
        out = self._post(":7788/v1/models/ppe_mlabel/inference", {
            "thumbnailMeta": [{"ts": 1, "roi": {"objectType": "person", "trackerID": 7}}]})
        self.assertEqual(out["model"], "ppe_mlabel")
        self.assertEqual(out["result"]["verificationResults"][0]["trackerID"], 7)

    def test_unhandled_model_reports_an_error(self):
        out = self._post(":7788/v1/models/foo/inference")
        self.assertIn("error", out["result"])

    def test_search_reranking_reports_unsupported(self):
        out = self._post(":7445/search-reranking")
        self.assertIn("error", out["result"])


class TestSegmentImage(unittest.TestCase):
    def test_posts_results(self):
        task = {"resUrl": "/internal/aiprocessors/segments",
                "payload": {"imageUrl": "/internal/image/i1"}}
        post = mock.Mock(return_value=mock.Mock(status_code=200, text="{}"))
        with mock.patch.object(ucp4_client, "_get_tagger", return_value=object()), \
                mock.patch.object(ucp4_client.reid_model, "enabled", return_value=True), \
                mock.patch.object(ucp4_client, "STATE_DIR", "/tmp/x"), \
                mock.patch.object(ucp4_client.clip_fetch, "fetch_image", return_value=True), \
                mock.patch("cv2.imread", return_value=object()), \
                mock.patch.object(ucp4_client, "_segment_results",
                                  return_value=[{"bbox": [0, 0, 1, 1]}]), \
                mock.patch.object(ucp4_client.requests, "post", post):
            ucp4_client._segment_image("192.0.2.5", "fec", task)
        self.assertEqual(post.call_args.kwargs["json"],
                         {"results": [{"bbox": [0, 0, 1, 1]}]})
        self.assertEqual(post.call_args.args[0],
                         "https://192.0.2.5:7444/internal/aiprocessors/segments")

    def test_no_model_reports_an_error(self):
        task = {"resUrl": "/x", "payload": {"imageUrl": "/i"}}
        post = mock.Mock(return_value=mock.Mock(status_code=200, text="{}"))
        with mock.patch.object(ucp4_client, "_get_tagger", return_value=None), \
                mock.patch.object(ucp4_client.requests, "post", post):
            ucp4_client._segment_image("192.0.2.5", "fec", task)
        self.assertEqual(post.call_args.kwargs["json"], {"error": "no re-ID model"})


class TestNlSearchLoop(unittest.TestCase):
    """The loop hands its console host to the reply, which IMAGE_SEARCH needs for imgUri."""

    def test_reply_gets_the_console_host(self):
        frame = ucp4_client.pack_message({"action": "IMAGE_SEARCH", "id": "r1", "type": "request"},
                                         {"imgUri": "/internal/image/i1"})
        ws = mock.MagicMock()
        ws.__enter__.return_value = ws
        ws.__iter__.return_value = iter([frame])
        seen = {}

        def reply(head, body, device_info):
            seen.update(device_info)
            return {"imgEmbed": [0.0] * 768}

        class Stop(BaseException):
            pass

        with mock.patch.object(ucp4_client, "_console_host", return_value="192.0.2.1"), \
                mock.patch.object(ucp4_client.config, "is_adopted", return_value=True), \
                mock.patch.object(ucp4_client, "connect", return_value=ws), \
                mock.patch.object(ucp4_client, "build_ssl_context"), \
                mock.patch.object(ucp4_client, "_nl_search_reply", side_effect=reply), \
                mock.patch.object(ucp4_client.time, "sleep", side_effect=Stop):
            with self.assertRaises(Stop):
                ucp4_client._nl_search_loop("192.0.2.1:7442", {"mac_nosep": "fcecda000001"})
        self.assertEqual(seen.get("console_host"), "192.0.2.1")
        ws.send.assert_called_once()


class TestNlSearchReply(unittest.TestCase):
    def test_nl_parse_e5_versioned_model_unavailable_sends_empty_vector(self):
        with mock.patch.dict(os.environ, {"DIYKEY_E5_MODEL": "/m/e5"}), \
                mock.patch.object(ucp4_client.nl_search, "parse") as clip_parse, \
                mock.patch.object(ucp4_client.e5_embed, "query_embed",
                                  mock.Mock(return_value=None)):
            reply = ucp4_client._nl_search_reply(
                {"action": "NL_PARSE"},
                {"querySentence": "bird", "model": "multilingual-e5-small@1"}, {})
        self.assertEqual((reply["model"], reply["txtEmbed"]), ("multilingual-e5-small", []))
        clip_parse.assert_not_called()

    def test_image_search_absolutises_img_uri(self):
        resp = mock.Mock(status_code=200, content=b"")
        device = {"mac_nosep": "fec", "console_host": "192.0.2.5"}
        with mock.patch.object(ucp4_client.requests, "get", return_value=resp) as get, \
                mock.patch.object(ucp4_client.nl_search, "image_search",
                                  return_value={"imgEmbed": []}), \
                mock.patch("cv2.imdecode", return_value=None):
            reply = ucp4_client._nl_search_reply(
                {"action": "IMAGE_SEARCH"}, {"imgUri": "/internal/image/i1"}, device)
        self.assertEqual(reply, {"imgEmbed": []})
        self.assertEqual(get.call_args.args[0],
                         "https://192.0.2.5:7444/internal/image/i1")

    def test_nl_parse_failure_keeps_required_fields(self):
        # Protect 7.3.74's schema requires keyTags and txtEmbed even when the parse fails.
        with mock.patch.object(ucp4_client.nl_search, "parse", side_effect=RuntimeError("boom")):
            reply = ucp4_client._nl_search_reply(
                {"action": "NL_PARSE"}, {"querySentence": "red car"}, {})
        self.assertEqual(reply["keyTags"], [])
        self.assertIsInstance(reply["txtEmbed"], list)
        self.assertEqual(reply["model"], "clip-ViT-L-14")

    def test_nl_parse_failure_still_sends_the_clip_embedding(self):
        # A cached or alarm-rule copy of the failure reply should still match by vector.
        vec = [0.5] * 768
        with mock.patch.object(ucp4_client.nl_search, "parse", side_effect=RuntimeError("boom")), \
                mock.patch.object(ucp4_client.nl_search.clip_embed, "text_embed",
                                  return_value=vec) as embed:
            reply = ucp4_client._nl_search_reply(
                {"action": "NL_PARSE"}, {"querySentence": "Red  Car"}, {})
        self.assertEqual(reply["txtEmbed"], vec)
        embed.assert_called_once_with("red car")

    def test_session_search_parse_gets_the_e5_vector(self):
        # encodeSessionSearchQuery: model must match and txtEmbed must be 384 long.
        vec = [0.1] * 384
        with mock.patch.dict(os.environ, {"DIYKEY_E5_MODEL": "/m/e5"}), \
                mock.patch.object(ucp4_client.nl_search.e5_embed, "query_embed",
                                  return_value=vec) as embed, \
                mock.patch.object(ucp4_client.nl_search, "parse") as clip_parse:
            reply = ucp4_client._nl_search_reply(
                {"action": "NL_PARSE"},
                {"querySentence": "a man with a dog", "model": "multilingual-e5-small"}, {})
        self.assertEqual(reply, {"keyTags": [], "objectTypes": [], "txtEmbed": vec,
                                 "model": "multilingual-e5-small", "dim": 384})
        embed.assert_called_once_with("a man with a dog")
        clip_parse.assert_not_called()

    def test_session_search_parse_without_e5_is_unchanged(self):
        # Protect then logs the model mismatch and returns no sessions, as before.
        with mock.patch.dict(os.environ, {"DIYKEY_E5_MODEL": ""}), \
                mock.patch.object(ucp4_client.nl_search, "parse",
                                  return_value={"keyTags": [], "txtEmbed": [],
                                                "model": "clip-ViT-L-14"}) as clip_parse:
            reply = ucp4_client._nl_search_reply(
                {"action": "NL_PARSE"},
                {"querySentence": "dog", "model": "multilingual-e5-small"}, {})
        self.assertEqual(reply["model"], "clip-ViT-L-14")
        clip_parse.assert_called_once_with("dog")

    def test_find_anything_parse_stays_on_clip_with_e5_on(self):
        with mock.patch.dict(os.environ, {"DIYKEY_E5_MODEL": "/m/e5"}), \
                mock.patch.object(ucp4_client.nl_search.e5_embed, "query_embed") as embed, \
                mock.patch.object(ucp4_client.nl_search, "parse",
                                  return_value={"keyTags": [], "txtEmbed": [],
                                                "model": "clip-ViT-L-14"}) as clip_parse:
            for model in ("clip-ViT-L-14", None):
                ucp4_client._nl_search_reply({"action": "NL_PARSE"},
                                             {"querySentence": "dog", "model": model}, {})
        self.assertEqual(clip_parse.call_count, 2)
        embed.assert_not_called()

    def test_session_search_parse_failure_reads_as_no_vector(self):
        with mock.patch.dict(os.environ, {"DIYKEY_E5_MODEL": "/m/e5"}), \
                mock.patch.object(ucp4_client.nl_search.e5_embed, "query_embed",
                                  side_effect=RuntimeError("bad model")):
            reply = ucp4_client._nl_search_reply(
                {"action": "NL_PARSE"},
                {"querySentence": "dog", "model": "multilingual-e5-small"}, {})
        self.assertEqual((reply["model"], reply["txtEmbed"], reply["keyTags"]),
                         ("multilingual-e5-small", [], []))

    def test_nl_parse_failure_survives_a_clip_failure(self):
        with mock.patch.object(ucp4_client.nl_search, "parse", side_effect=RuntimeError("boom")), \
                mock.patch.object(ucp4_client.nl_search.clip_embed, "text_embed",
                                  side_effect=RuntimeError("no gpu")):
            reply = ucp4_client._nl_search_reply(
                {"action": "NL_PARSE"}, {"querySentence": "car"}, {})
        self.assertEqual(reply["txtEmbed"], [])


class TestReplyLog(unittest.TestCase):
    """The reply line a log reader counts error replies from (census.py reads action=(\\S+))."""

    def _replied(self, action, device=None):
        frames = [ucp4_client.pack_message({"type": "request", "action": action, "id": "r1"}, {})]
        ws = mock.Mock(send=lambda _b: None)
        ws.__iter__ = lambda self: iter(frames)
        with self.assertLogs("ucp4-client", "INFO") as cm, \
                mock.patch.object(ucp4_client, "collect_system_metrics", return_value={}):
            ucp4_client._consume(ws, device or {})
        return [m.split(":", 2)[2] for m in cm.output if ">>> replied" in m]

    def test_success_has_error_code_zero(self):
        self.assertEqual(self._replied("locate"),
                         [">>> replied to action=locate id=r1 errorCode=0 body={}"])

    def test_error_reply_carries_its_code(self):
        self.assertEqual(self._replied("bogus"),
                         [">>> replied to action=bogus id=r1 errorCode=-95 body={}"])

    def test_binary_body_is_logged_as_a_size(self):
        [line] = self._replied("getSupportInfo", dict(TestSupportInfo.DEVICE))
        self.assertRegex(line, r"^>>> replied to action=getSupportInfo id=r1 errorCode=0 "
                               r"body=<\d+ bytes>$")


class TestResultPostLog(unittest.TestCase):
    def setUp(self):
        self.post = mock.Mock(return_value=mock.Mock(status_code=200, text="ok"))
        p = mock.patch.object(ucp4_client.requests, "post", self.post)
        p.start()
        self.addCleanup(p.stop)

    def _info(self, fn, *args):
        with self.assertLogs("ucp4-client", "INFO") as cm:
            fn("192.0.2.5", "fcecdaaabbcc", *args)
        return [m.split(":", 2)[2] for m in cm.output if "POST" in m]

    def test_recognize(self):
        lines = self._info(ucp4_client._post_recognize_result,
                           "/internal/aiprocessors/recognize-anything", "cam1", "ev1",
                           {"description": "a person"})
        self.assertEqual(lines, ["recognizeKeyFrames task=- event=ev1: POST "
                                 "https://192.0.2.5:7444/internal/aiprocessors/recognize-anything"
                                 " [ram] -> 200: ok"])

    def test_describe_takes_the_task_from_res_url(self):
        task = {"resUrl": "/internal/aiprocessors/descriptions/t1",
                "payload": {"camera": "cam1", "event": "ev1", "pass": "close"}}
        with mock.patch.object(ucp4_client, "STATE_DIR", "/tmp/x"), \
                mock.patch.object(ucp4_client.vlm_describe, "enabled", return_value=False):
            lines = self._info(ucp4_client._handle_describe, task)
        self.assertEqual(lines, ["describe task=t1 event=ev1 pass=close: POST "
                                 "https://192.0.2.5:7444/internal/aiprocessors/descriptions/t1"
                                 " -> 200: ok"])

    def test_embeddings_takes_the_task_from_res_url(self):
        task = {"resUrl": "/internal/aiprocessors/embeddings/t9",
                "payload": {"camera": "cam1", "event": "ev1",
                            "images": [{"objectId": "o1", "thumbnailId": "i1"}]}}
        with mock.patch.object(ucp4_client.reid_model, "enabled", return_value=False):
            lines = self._info(ucp4_client._handle_generate_embeddings, task)
        self.assertEqual(lines, ["generateEmbeddings task=t9 event=ev1: 0 embedded, 1 failed: "
                                 "POST https://192.0.2.5:7444/internal/aiprocessors/embeddings/t9"
                                 " -> 200"])

    def test_request_ai_names_the_event_of_its_params(self):
        task = {"resUrl": "/internal/aiprocessors/x",
                "targetUri": ":7788/v1/models/second_verifier_mlabel/inference",
                "payload": {"action": "classify", "params": {"event": "ev1"}}}
        with mock.patch.object(ucp4_client, "_verify_from_clip", return_value=None):
            [line] = self._info(ucp4_client._post_request_ai_result, task)
        self.assertTrue(line.startswith("RequestAI second_verifier_mlabel task=- event=ev1: "
                                        "POST "), line)
        self.assertTrue(line.endswith("(body keys=['action', 'inference_time_ms', 'model', "
                                      "'result'], rows=0)"), line)

    def test_failed_post_keeps_the_ids(self):
        self.post.side_effect = ucp4_client.requests.ConnectionError("down")
        with self.assertLogs("ucp4-client", "WARNING") as cm:
            ucp4_client._post_recognize_result("192.0.2.5", "fec", "/r", "cam1", "ev1",
                                               {"description": "a person"})
        self.assertIn("recognizeKeyFrames task=- event=ev1: POST https://192.0.2.5:7444/r failed",
                      cm.output[0])

    def test_task_id_ignores_a_query_string(self):
        self.assertEqual(ucp4_client._result_ids("/internal/aiprocessors/embeddings/t9?x=1", "e"),
                         "task=t9 event=e")
        self.assertEqual(ucp4_client._result_ids("/internal/aiprocessors/image/enhanced"),
                         "task=- event=-")


if __name__ == "__main__":
    unittest.main()
