# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""recognizeKeyFrames: timing, prefetch, faces, plates and scene memory (ai/handlers/recognize.py)."""
import concurrent.futures
import json
import os
import threading
import time
import unittest
from unittest import mock


from diykey.protocol.ucp4 import client as ucp4_client
from diykey.ai import clip_fetch
from diykey.ai import face_recog
from diykey.ai import lpr as lpr_module
from diykey.ai import plate_frames
from diykey.ai import ram_tagger
from diykey.ai import reid_model
from diykey.ai import scene_memory
from diykey.ai import vlm_describe
from diykey.ai.handlers import common as handler_common
from diykey.ai.handlers import describe as describe_handler
from diykey.ai.handlers import recognize
from diykey.ai.handlers import recognize_post
from diykey.ai.handlers import warmup
from diykey.host import runtime_snapshot
from diykey.protocol.ucp4 import actions
from diykey.protocol.ucp4 import flags as feature_flags
from diykey.protocol.ucp4 import state as ucp4_state
from diykey.protocol.ucp4 import task_meta
from diykey.protocol.ucp4 import tasks as task_queue
import requests

# The service environment must not leak into tests; each test sets what it needs.
for _key in [k for k in os.environ if k.startswith("DIYKEY_")]:
    os.environ.pop(_key, None)
from diykey.tests.ucp4_cases import _RecognizeTest


class TestPostRecognizeResult(unittest.TestCase):
    """Protect rejects the whole multipart if any JSON part fails its schema or the eventIds
    differ (M/761379:343-375)."""

    def _post(self, **kw):
        post = mock.Mock(return_value=mock.Mock(status_code=200, text="{}"))
        with mock.patch.object(requests, "post", post):
            recognize._post_recognize_result("192.0.2.5", "fcecdaaabbcc",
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
        with mock.patch.object(requests, "post", post):
            recognize._post_recognize_result("h", "m", None, "c", "e", {"description": "d"})
        post.assert_not_called()

    def _post_raising(self, *effects):
        post = mock.Mock(side_effect=list(effects))
        with mock.patch.object(requests, "post", post), \
                mock.patch.object(recognize_post.time, "sleep") as sleep, \
                self.assertLogs("diykey.ucp4", "INFO") as logs:
            recognize._post_recognize_result("h", "m", "/r", "c", "e", {"description": "d"})
        return post, sleep, logs

    def test_long_read_timeout(self):
        post = self._post(result={"eventId": "ev1", "description": "d"})
        self.assertEqual(post.call_args.kwargs["timeout"], (10, 45))

    def test_connection_failure_retried_once(self):
        ok = mock.Mock(status_code=200, text="{}")
        post, sleep, _ = self._post_raising(requests.ConnectionError("refused"), ok)
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(recognize_post.RESULT_POST_RETRY_S)

    def test_connection_failure_gives_up_after_the_retry(self):
        err = requests.ConnectTimeout("slow connect")
        post, _, logs = self._post_raising(err, err)
        self.assertEqual(post.call_count, 2)
        self.assertIn("failed", logs.output[-1])

    def test_read_timeout_not_resent(self):
        # Protect may have saved it and only been slow to answer: a second POST could save twice.
        post, sleep, _ = self._post_raising(requests.ReadTimeout("slow save"))
        self.assertEqual(post.call_count, 1)
        sleep.assert_not_called()


class TestRecognizeTiming(_RecognizeTest):
    """One greppable "timing" line per event: long-running events can be found from the log."""

    def _timing(self, cm):
        lines = [r.getMessage() for r in cm.records if "timing ms" in r.getMessage()]
        self.assertEqual(len(lines), 1)
        return lines[0]

    def test_stages_that_ran_are_logged_with_the_queue_wait(self):
        task_queue._task_ctx.wait_ms = 1234
        self.addCleanup(delattr, task_queue._task_ctx, "wait_ms")
        with self.assertLogs(ucp4_client.log, "INFO") as cm:
            self._run(self._body())
        line = self._timing(cm)
        self.assertIn("event ev1: timing ms camera=cam1 ramType=None objects=- metas=- frames=3 "
                      "wait=1234 total=", line)
        for stage in ("clip=", "frames=", "load=", "post="):
            self.assertIn(stage, line)
        for stage in ("tags=", "face=", "summary="):  # no tagger, no metas, no postVLM here
            self.assertNotIn(stage, line)

    def test_feeds_the_web_ui_stage_window(self):
        window = runtime_snapshot.StageWindow("recognizeKeyFrames")
        task_queue._task_ctx.wait_ms = 50
        self.addCleanup(delattr, task_queue._task_ctx, "wait_ms")
        with mock.patch.object(recognize, "_recognize_stages", window):
            self._run(self._body())
        out = window.summary()
        self.assertEqual(out["count"], 1)
        self.assertEqual(out["wait_ms"]["last"], 50)
        self.assertIn("post", [row["name"] for row in out["rows"]])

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
        clip_fetch.fetch_clip.side_effect = RuntimeError("boom")
        with self.assertLogs(ucp4_client.log, "INFO") as cm, self.assertRaises(RuntimeError):
            self._run(self._body())
        self.assertNotIn("clip=", self._timing(cm))

    def test_tags_stage_breakdown_is_appended(self):
        ram = {"cameraId": "cam1", "eventId": "ev1", "description": "a car", "keyMomentsTags": []}

        def build(*a, **k):
            ram_tagger._prof_add("crops", None)
            ram_tagger._prof_add("ramplus", time.monotonic())
            return ram

        with mock.patch.object(warmup, "_get_tagger", return_value=mock.Mock()), \
                mock.patch.object(ram_tagger, "build_result", side_effect=build), \
                self.assertLogs(ucp4_client.log, "INFO") as cm:
            self._run(self._body())
        line = self._timing(cm)
        self.assertRegex(line, r" tags=\d+ .*crops=1 ramplus=\d+/1$")

    def test_worker_records_the_wait_before_running_the_task(self):
        seen, done = [], threading.Event()

        def task():
            seen.append(task_queue._task_ctx.wait_ms)
            done.set()

        self.assertTrue(task_queue._submit_task("timing-test", task, ()))
        self.assertTrue(done.wait(5))
        self.assertGreaterEqual(seen[0], 0)


class TestPrefetch(_RecognizeTest):
    """Clip download + frame grabs start when the task arrives, on their own pool; the one
    task worker only runs the models (live 2026-11-10 08:40: 26.5 s queued behind a 39 s
    download)."""

    def _timing(self, cm):
        return next(r.getMessage() for r in cm.records if "timing ms" in r.getMessage())

    def test_prefetched_clip_and_frames_are_used(self):
        body = self._body()
        fut = concurrent.futures.Future()
        fut.set_result(recognize._fetch_media("192.0.2.5", "fcecdaaabbcc", body))
        clip_fetch.fetch_clip.reset_mock()
        n_extract = len(self.extracted)
        with self.assertLogs(ucp4_client.log, "INFO") as cm, \
                mock.patch.object(face_recog, "build_face_result"), \
                mock.patch.object(lpr_module, "build_lpr"):
            recognize._handle_recognize("192.0.2.5", "fcecdaaabbcc", body, fut)
        clip_fetch.fetch_clip.assert_not_called()
        self.assertEqual(len(self.extracted), n_extract)
        line = self._timing(cm)
        self.assertRegex(line, r"frames=3 wait=\d+ total=\d+ fetchwait=\d+ clip=\d+ frames=\d+")

    def test_failed_prefetch_fetches_again(self):
        fut = concurrent.futures.Future()
        fut.set_exception(RuntimeError("boom"))
        with self.assertLogs(ucp4_client.log, "INFO") as cm, \
                mock.patch.object(face_recog, "build_face_result"), \
                mock.patch.object(lpr_module, "build_lpr"):
            recognize._handle_recognize("192.0.2.5", "fcecdaaabbcc", self._body(), fut)
        clip_fetch.fetch_clip.assert_called_once()
        self.assertTrue(any("prefetch failed" in r.getMessage() for r in cm.records))
        self.assertIn("frames=3 wait=", self._timing(cm))

    def test_started_for_video_tasks_only(self):
        self.addCleanup(setattr, recognize, "_prefetch_pool", None)
        fut = recognize._start_prefetch("h", "m", self._body())
        self.assertEqual(len(fut.result(5)["frames"]), 3)
        self.assertIsNone(recognize._start_prefetch("h", "m", self._body(ramType="image")))
        self.assertIsNone(recognize._start_prefetch("h", "m", self._body(reqUrl=None)))
        with mock.patch.dict(os.environ, {"DIYKEY_PREFETCH_WORKERS": "0"}):
            self.assertIsNone(recognize._start_prefetch("h", "m", self._body()))

    def test_full_queue_does_not_start_a_prefetch(self):
        with mock.patch.object(recognize, "_start_prefetch") as start, \
                mock.patch.object(task_queue, "_submit_task", return_value=False) as submit:
            actions.handle_action({"action": "recognizeKeyFrames"}, self._body(),
                                      {"console_host": "h", "mac_nosep": "m"})
        start.assert_not_called()
        self.assertIsInstance(submit.call_args.args[2][3], recognize._Prefetch)

    def test_admitted_task_starts_the_prefetch(self):
        fut = mock.Mock()
        with mock.patch.object(recognize, "_start_prefetch", return_value=fut) as start, \
                mock.patch.object(task_queue, "_submit_task", return_value=True) as submit:
            actions.handle_action({"action": "recognizeKeyFrames"}, self._body(),
                                      {"console_host": "h", "mac_nosep": "m"})
        start.assert_called_once()
        holder = submit.call_args.args[2][3]
        self.assertIs(holder.result(), fut.result())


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
        with self.assertLogs("diykey.ucp4", "INFO") as cm:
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
        with self.assertLogs("diykey.ucp4", "INFO") as cm:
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
        feature_flags._ai_settings.update(self.BOTH)
        with mock.patch.dict(os.environ, self.ON), \
                mock.patch.object(face_recog, "build_face_result",
                                  side_effect=RuntimeError("boom")), \
                mock.patch.object(lpr_module, "build_lpr", return_value=plate), \
                self.assertLogs("diykey.ucp4", "WARNING"):
            recognize._handle_recognize("192.0.2.5", "fcecdaaabbcc", self._body(**self._metas()))
        self.assertEqual(set(self._files()), {"lpr"})

    def test_image_collision_keeps_first(self):
        images = {"7": b"ram"}
        with self.assertLogs("diykey.ucp4", "WARNING") as cm:
            recognize._merge_images(images, {7: b"face", 8: b"f8"}, "face", "ev1")
        self.assertEqual(images, {"7": b"ram", "8": b"f8"})
        self.assertIn("collides", cm.output[0])


class TestRecognizePlateFrames(_RecognizeTest):
    """With fused plate reads, more frames of each vehicle go to the plate reader."""
    ON = {"DIYKEY_LPR": "1", "DIYKEY_LPR_FUSION": "1"}
    LPR = {"enableLprRecognize": True}

    def _vehicle_body(self):
        s = self.START
        return self._body(
            vehicleMeta=[{"ts": s + 1000, "roi": {"coord": [100, 100, 200, 200],
                                                  "objectType": "vehicle", "trackerId": 9}},
                         {"ts": s + 1600, "roi": {"coord": [100, 100, 300, 300],
                                                  "objectType": "vehicle", "trackerId": 9}}],
            thumbnailMeta=[{"ts": s + 2000, "roi": [{"coord": [100, 100, 400, 400],
                                                     "objectType": "vehicle", "trackerId": 9}]}],
            roiMeta=[{"ts": s + 3000, "roi": [{"coord": [1, 1, 5, 5], "objectType": "person",
                                               "trackerId": 4}]}])

    def test_extra_frames_reach_the_plate_reader(self):
        crops = {9: [{"ms": self.START + 1800}]}
        with mock.patch.object(plate_frames, "collect", return_value=crops) as collect:
            self._run(self._vehicle_body(), self.ON, self.LPR)
        clip, start, planned, count = collect.call_args.args
        self.assertEqual((clip, start, count), ("/x.mp4", self.START, plate_frames.DEFAULT_FRAMES))
        self.assertEqual(list(planned), [9])  # the person's roi is not a vehicle track
        # thumbnailMeta places the car at a later, larger box than vehicleMeta does.
        self.assertEqual(planned[9][-1][0], self.START + 2000 + plate_frames.HOLD_MS)
        kw = self.lpr.call_args.kwargs
        self.assertEqual(kw["extra"], crops)
        self.assertEqual(kw["state_dir"], self.d)

    def test_offset_meta_ts_keep_their_time_base(self):
        body = self._vehicle_body()
        for e in body["vehicleMeta"]:
            e["ts"] -= self.START
        with mock.patch.object(plate_frames, "collect",
                               return_value={9: [{"ms": self.START + 1800}]}) as collect:
            self._run(body, self.ON, self.LPR)
        planned = [ms for ms, *_ in collect.call_args.args[2][9]]
        self.assertTrue(all(self.START + 1000 < ms <= self.START + 2300 for ms in planned), planned)
        self.assertEqual(self.lpr.call_args.kwargs["extra"], {9: [{"ms": 1800}]})

    def test_none_without_fusion(self):
        with mock.patch.object(plate_frames, "collect") as collect:
            self._run(self._vehicle_body(), {"DIYKEY_LPR": "1"}, self.LPR)
        collect.assert_not_called()
        self.assertIsNone(self.lpr.call_args.kwargs["extra"])

    def test_none_when_turned_off(self):
        with mock.patch.object(plate_frames, "collect") as collect:
            self._run(self._vehicle_body(), {**self.ON, "DIYKEY_LPR_FUSION_FRAMES": "0"}, self.LPR)
        collect.assert_not_called()

    def test_a_failure_keeps_protects_frames(self):
        with mock.patch.object(plate_frames, "collect", side_effect=RuntimeError("boom")), \
                self.assertLogs("diykey.ucp4", "WARNING"):
            self._run(self._vehicle_body(), self.ON, self.LPR)
        self.lpr.assert_called_once()
        self.assertIsNone(self.lpr.call_args.kwargs["extra"])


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
        feature_flags._ai_settings.update(self.BOTH)
        with mock.patch.dict(os.environ, self.ON), \
                mock.patch.object(face_recog, "build_face_result", old), \
                mock.patch.object(lpr_module, "build_lpr", mock.Mock(return_value=None)):
            recognize._handle_recognize("192.0.2.5", "fcecdaaabbcc",
                                          self._body(**self._metas(), faceMeta=fm))
        self.assertEqual(len(calls), 1)


class TestSceneMemoryWiring(_RecognizeTest):
    def _tagged(self, env, **observe):
        tagger = mock.Mock()
        ram = {"cameraId": "cam1", "eventId": "ev1", "description": "Car detected.",
               "keyMomentsTags": [{"keyMomentMs": 1, "tags": [{"tag": "car", "confScore": 0.9}]}]}
        with mock.patch.object(warmup, "_get_tagger", return_value=tagger), \
                mock.patch.object(ram_tagger, "build_result", return_value=ram), \
                mock.patch.object(scene_memory, "observe", **observe) as obs:
            self._run(self._body(), env)
        return obs

    def test_a_learned_scene_filters_the_upload(self):
        scene = scene_memory.EventScene()
        scene.hide = {"vehicle"}
        self._tagged({}, return_value=scene)
        sent = json.loads(self._files(0)["ram"][1])
        self.assertEqual(sent["keyMomentsTags"][0]["tags"], [])
        self.assertEqual(sent["description"], "Motion detected.")

    def test_a_crash_in_scene_memory_still_uploads(self):
        with mock.patch.object(scene_memory, "_observe",
                               side_effect=RuntimeError("boom")), \
                mock.patch.dict(os.environ, {"DIYKEY_SCENE_MEMORY": "1"}):
            tagger = mock.Mock()
            ram = {"cameraId": "cam1", "eventId": "ev1", "description": "Car detected.",
                   "keyMomentsTags": []}
            with mock.patch.object(warmup, "_get_tagger", return_value=tagger), \
                    mock.patch.object(ram_tagger, "build_result", return_value=ram), \
                    self.assertLogs("diykey.scene", "WARNING"):
                self._run(self._body(), {"DIYKEY_SCENE_MEMORY": "1"})
        self.assertEqual(json.loads(self._files(0)["ram"][1])["description"], "Car detected.")

    def test_off_by_default_the_upload_is_unchanged(self):
        tagger = mock.Mock()
        ram = {"cameraId": "cam1", "eventId": "ev1", "description": "Car detected.",
               "keyMomentsTags": []}
        with mock.patch.object(warmup, "_get_tagger", return_value=tagger), \
                mock.patch.object(ram_tagger, "build_result", return_value=ram):
            self._run(self._body(), {})
        tagger.detect.assert_not_called()
        self.assertEqual(json.loads(self._files(0)["ram"][1])["description"], "Car detected.")


class TestRoiShapes(unittest.TestCase):
    """thumbnailMeta.roi is one object in Protect's schema; some paths send a list."""

    def test_video_objects_accepts_one_roi_object(self):
        import numpy as np
        body = {"thumbnailMeta": [{"ts": 1000,
                                   "roi": {"coord": [10, 10, 50, 50], "trackerID": 7}}]}
        with mock.patch("cv2.imread", return_value=np.zeros((100, 100, 3), np.uint8)):
            objs = recognize._video_objects(body, {1000: "f.jpg"})
        self.assertEqual([o["trackerID"] for o in objs], [7])

    def test_legacy_body_types_derive_a_vehicle(self):
        for otype in ("suv", "van", "bicycle", "pickup truck"):
            body = {"ramType": "videoWithRecognition",
                    "roiMeta": [{"ts": 1, "roi": [{"coord": [1, 2, 3, 4],
                                                   "objectType": otype, "trackerId": 9}]}]}
            derived = task_meta._roi_derived_metas(body)
            self.assertEqual(derived["vehicle"][0]["roi"]["objectType"], otype)


class TestResultPostLog(unittest.TestCase):
    def setUp(self):
        self.post = mock.Mock(return_value=mock.Mock(status_code=200, text="ok"))
        p = mock.patch.object(requests, "post", self.post)
        p.start()
        self.addCleanup(p.stop)

    def _info(self, fn, *args):
        with self.assertLogs("diykey.ucp4", "INFO") as cm:
            fn("192.0.2.5", "fcecdaaabbcc", *args)
        return [m.split(":", 2)[2] for m in cm.output if "POST" in m]

    def test_recognize(self):
        lines = self._info(recognize._post_recognize_result,
                           "/internal/aiprocessors/recognize-anything", "cam1", "ev1",
                           {"description": "a person"})
        self.assertEqual(lines, ["recognizeKeyFrames task=- event=ev1: POST "
                                 "https://192.0.2.5:7444/internal/aiprocessors/recognize-anything"
                                 " [ram] -> 200: ok"])

    def test_describe_takes_the_task_from_res_url(self):
        task = {"resUrl": "/internal/aiprocessors/descriptions/t1",
                "payload": {"camera": "cam1", "event": "ev1", "pass": "close"}}
        with mock.patch.object(ucp4_state, "STATE_DIR", "/tmp/x"), \
                mock.patch.object(vlm_describe, "enabled", return_value=False):
            lines = self._info(describe_handler._handle_describe, task)
        self.assertEqual(lines, ["describe task=t1 event=ev1 pass=close: POST "
                                 "https://192.0.2.5:7444/internal/aiprocessors/descriptions/t1"
                                 " -> 200: ok"])

    def test_embeddings_takes_the_task_from_res_url(self):
        task = {"resUrl": "/internal/aiprocessors/embeddings/t9",
                "payload": {"camera": "cam1", "event": "ev1",
                            "images": [{"objectId": "o1", "thumbnailId": "i1"}]}}
        with mock.patch.object(reid_model, "enabled", return_value=False):
            lines = self._info(describe_handler._handle_generate_embeddings, task)
        self.assertEqual(lines, ["generateEmbeddings task=t9 event=ev1: 0 embedded, 1 failed: "
                                 "POST https://192.0.2.5:7444/internal/aiprocessors/embeddings/t9"
                                 " -> 200"])

    def test_failed_post_keeps_the_ids(self):
        self.post.side_effect = requests.ConnectionError("down")
        with self.assertLogs("diykey.ucp4", "WARNING") as cm:
            recognize._post_recognize_result("192.0.2.5", "fec", "/r", "cam1", "ev1",
                                               {"description": "a person"})
        self.assertIn("recognizeKeyFrames task=- event=ev1: POST https://192.0.2.5:7444/r failed",
                      cm.output[0])

    def test_task_id_ignores_a_query_string(self):
        self.assertEqual(handler_common._result_ids("/internal/aiprocessors/embeddings/t9?x=1", "e"),
                         "task=t9 event=e")
        self.assertEqual(handler_common._result_ids("/internal/aiprocessors/image/enhanced"),
                         "task=- event=-")


if __name__ == "__main__":
    unittest.main()
