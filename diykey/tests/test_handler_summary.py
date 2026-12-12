# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""AI Summary after a recognize task and on demand (ai/handlers/summary.py)."""
import json
import os
import threading
import unittest
from unittest import mock


from diykey.protocol.ucp4 import client as ucp4_client
from diykey.ai import clip_fetch
from diykey.ai import ram_tagger
from diykey.ai import scene_memory
from diykey.ai import vlm_describe
from diykey.ai.handlers import recognize
from diykey.ai.handlers import summary
from diykey.ai.handlers import warmup
from diykey.protocol.ucp4 import actions
from diykey.protocol.ucp4 import tasks as task_queue
import requests

# The service environment must not leak into tests; each test sets what it needs.
for _key in [k for k in os.environ if k.startswith("DIYKEY_")]:
    os.environ.pop(_key, None)
from diykey.tests.ucp4_cases import _RecognizeTest, _StateDirTest


class TestSummaryQueue(_RecognizeTest):
    """Live 2026-11-09: a summary was half of each event on the only task worker."""

    def test_queued_after_the_tags_are_posted(self):
        with mock.patch.object(task_queue, "_submit_task", return_value=True) as submit, \
                mock.patch.object(task_queue, "_summary_queue", return_value="Q"), \
                mock.patch.object(summary, "_post_vlm_description") as post_vlm, \
                mock.patch.object(recognize, "_post_recognize_result") as post_tags:
            self._run(self._body(postVLM=True), {"DIYKEY_VLM": "mlx", "DIYKEY_VLM_QUEUE": "1"})
        post_tags.assert_called_once()
        post_vlm.assert_not_called()
        self.assertEqual(submit.call_args.args[:2], ("summary", summary._run_summary))
        self.assertEqual(submit.call_args.kwargs["q"], "Q")

    def test_off_writes_it_on_the_main_worker(self):
        with mock.patch.object(task_queue, "_submit_task") as submit, \
                mock.patch.object(summary, "_post_vlm_description") as post_vlm:
            self._run(self._body(postVLM=True), {"DIYKEY_VLM": "mlx"})
        post_vlm.assert_called_once()
        submit.assert_not_called()

    def test_separate_from_the_main_queue(self):
        self.assertIsNot(task_queue._summary_queue(), task_queue._task_queue())

    def test_summary_has_its_own_timing_line_even_if_it_fails(self):
        with mock.patch.object(summary, "_post_vlm_description", side_effect=RuntimeError), \
                self.assertLogs(ucp4_client.log, "INFO") as cm, self.assertRaises(RuntimeError):
            summary._run_summary("h", "m", {"event": "e", "camera": "c"}, {}, None)
        self.assertIn("event e: timing ms summary camera=c wait=", cm.output[-1])


class TestRecognizePostVlm(_RecognizeTest):
    def test_description_posted_after_result(self):
        tagger = mock.Mock()
        ram = {"cameraId": "cam1", "eventId": "ev1", "description": "a car",
               "keyMomentsTags": []}
        with mock.patch.object(warmup, "_get_tagger", return_value=tagger), \
                mock.patch.object(ram_tagger, "build_result",
                                  return_value=ram), \
                mock.patch.object(vlm_describe, "describe",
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
        with mock.patch.object(vlm_describe, "describe") as describe:
            self._run(self._body(), {"DIYKEY_VLM": "mlx"})
            self._run(self._body(postVLM=True), {"DIYKEY_VLM": "off"})
        describe.assert_not_called()

    def test_frame_choice(self):
        frames = {1: "a", 2: "b", 3: "c", 4: "d"}
        self.assertEqual(summary._vlm_frame({"thumbnailMs": [9, 3], "keyMoments": [1]},
                                                frames), "c")
        self.assertEqual(summary._vlm_frame({"keyMoments": [4, 1, 2]}, frames), "a")
        self.assertIsNone(summary._vlm_frame({"keyMoments": [7]}, frames))

    def test_frame_with_highest_summed_confidence(self):
        frames = {1: "a", 2: "b", 3: "c"}
        meta = [{"ts": 1, "roi": [{"confidence": 90}]},
                {"ts": 2, "roi": [{"confidence": 60}, {"confidence": 50}]},
                {"ts": 3, "roi": [{"confidence": 95}]},
                {"ts": 9, "roi": [{"confidence": 99}]}]  # no frame for it
        self.assertEqual(summary._vlm_frame({"thumbnailMeta": meta}, frames), "b")

    def test_earliest_frame_wins_a_tie(self):
        frames = {1: "a", 2: "b"}
        meta = [{"ts": 2, "roi": [{"confidence": 80}]}, {"ts": 1, "roi": [{"confidence": 80}]}]
        self.assertEqual(summary._vlm_frame({"thumbnailMeta": meta}, frames), "a")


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
                mock.patch.object(vlm_describe, "describe",
                                  return_value="A car drives past.") as describe:
            summary._post_vlm_description("h", "m", body, frames or self._frames(), scene)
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
        crop = summary._vlm_event_crop(img, [0, 20, 100, 100])
        self.assertEqual(crop.shape[:2], (120, 200))  # y: 100 (the band) to 220; x: 0 to 200

    def test_vehicle_at_the_edge_gets_a_tight_crop_and_keeps_the_band(self):
        img = self.np.zeros((1000, 1000, 3), self.np.uint8)
        crop = summary._vlm_event_crop(img, [0, 8, 212, 201], "truck")
        self.assertEqual(crop.shape[:2], (259, 265))  # 1.5x, y from 0, not from the band

    def test_person_at_the_edge_keeps_the_wide_crop(self):
        img = self.np.zeros((1000, 1000, 3), self.np.uint8)
        crop = summary._vlm_event_crop(img, [0, 8, 212, 201], "person")
        self.assertEqual(crop.shape[:2], (310, 424))  # 3x, y from the band at 100

    def test_vehicle_away_from_the_edge_keeps_the_wide_crop(self):
        img = self.np.zeros((1000, 1000, 3), self.np.uint8)
        crop = summary._vlm_event_crop(img, [400, 400, 100, 100], "vehicle")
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
        self.assertIs(summary._vlm_trigger([big, small, person], self.MS), person)
        self.assertIs(summary._vlm_trigger([big], self.MS), big)

    def test_only_boxes_on_the_key_frame(self):
        on = {"ts": self.MS, "coord": [0, 0, 10, 10], "objectType": "vehicle"}
        off = {"ts": self.MS + 1, "coord": [0, 0, 500, 500], "objectType": "person"}
        self.assertIs(summary._vlm_trigger([off, on], self.MS), on)
        self.assertIsNone(summary._vlm_trigger([off], self.MS))

    def test_edge_box_is_not_skipped(self):
        # The firmware has no edge rule: an edge box on the key frame is still described.
        edge = {"ts": self.MS, "coord": [0, 0, 900, 900], "objectType": "person"}
        self.assertIs(summary._vlm_trigger([edge], self.MS), edge)

    def test_person_context(self):
        describe = self._summarise(self._meta(otype="person"))
        self.assertIn("moving person", describe.call_args.kwargs["context"])
        self.assertIn("what they are doing", describe.call_args.kwargs["context"])

    def test_no_usable_box_keeps_the_whole_frame(self):
        body = self._meta()
        body["thumbnailMeta"][0]["roi"][0]["coord"] = [1, 2, 0, 0]
        describe = self._summarise(body)
        self.assertEqual(describe.call_args.args[0].shape[:2], (1000, 1000))
        self.assertEqual(describe.call_args.kwargs, {"context": None, "camera": "c"})

    def test_box_without_a_frame_keeps_the_whole_frame(self):
        body = self._meta()
        body["thumbnailMeta"][0]["ts"] = self.MS + 5
        describe = self._summarise(body)
        self.assertEqual(describe.call_args.kwargs, {"context": None, "camera": "c"})

    def test_setting_off_keeps_the_whole_frame(self):
        describe = self._summarise(self._meta(), env={"DIYKEY_VLM_EVENT_CONTEXT": "0"})
        self.assertEqual(describe.call_args.args[0].shape[:2], (1000, 1000))
        self.assertEqual(describe.call_args.kwargs, {"context": None, "camera": "c"})

    def test_whole_frame_fallback_names_what_to_ignore(self):
        scene = scene_memory.EventScene()
        scene.ignore = ["the parked red car"]
        body = self._meta()
        del body["thumbnailMeta"]
        describe = self._summarise(body, scene=scene)
        self.assertIn("Ignore the parked red car", describe.call_args.kwargs["context"])

    def test_changes_go_in_the_description_only(self):
        scene = scene_memory.EventScene()
        scene.changes = ["The parked car has moved."]
        scene.still = ["The person is still there."]
        self._summarise(self._meta(), scene=scene)
        body = json.loads(self.post.call_args.kwargs["files"]["ram"][1])
        self.assertEqual(body, {"cameraId": "c", "eventId": "e", "status": "success",
                                "description": "The parked car has moved. A car drives past. "
                                               "The person is still there."})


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
                mock.patch.object(clip_fetch, "fetch_clip", self.fetch), \
                mock.patch.object(clip_fetch, "extract_frames", extract), \
                mock.patch.object(clip_fetch, "prune", mock.Mock()), \
                mock.patch.object(vlm_describe, "describe", return_value=describe), \
                mock.patch.object(requests, "post", post):
            summary._on_demand_summary("192.0.2.5", "fcecdaaabbcc", self.TASK)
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
        self.assertEqual(summary._on_demand_frame_ms(self.TS, 0), self.TS)
        self.assertEqual(summary._on_demand_frame_ms(5000, self.TS - 5000), self.TS)

    def test_runs_on_own_thread_not_queue(self):
        submit, thread = mock.Mock(), mock.Mock()
        device = {"console_host": "192.0.2.5", "mac_nosep": "fcecdaaabbcc"}
        with mock.patch.object(task_queue, "_submit_task", submit), \
                mock.patch.object(threading, "Thread", thread):
            self.assertEqual(actions.handle_action({"action": "RequestAI"}, self.TASK,
                                                       device), {})
        submit.assert_not_called()
        self.assertIs(thread.call_args.kwargs["target"], task_queue._fast_lane_run)
        self.assertIs(thread.call_args.kwargs["args"][0], summary._on_demand_summary)
        thread.return_value.start.assert_called_once()

    def test_fast_lane_counted_while_running(self):
        seen = []
        task_queue._fast_lane_run(lambda: seen.append(task_queue._fast_lane_count()))
        self.assertEqual((seen, task_queue._fast_lane_count()), ([1], 0))


if __name__ == "__main__":
    unittest.main()
