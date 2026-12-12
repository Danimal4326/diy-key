# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Deep Analysis describe and embeddings (ai/handlers/describe.py)."""
import os
import time
import unittest
from unittest import mock


from diykey.ai import clip_fetch
from diykey.ai import e5_embed
from diykey.ai import ram_tagger
from diykey.ai import reid_model
from diykey.ai import vlm_describe
from diykey.ai.handlers import describe as describe_handler
from diykey.ai.handlers import warmup
from diykey.protocol.ucp4 import actions
from diykey.protocol.ucp4 import state as ucp4_state
from diykey.protocol.ucp4 import tasks as task_queue
import requests
from diykey.core import config

# The service environment must not leak into tests; each test sets what it needs.
for _key in [k for k in os.environ if k.startswith("DIYKEY_")]:
    os.environ.pop(_key, None)
from diykey.tests.ucp4_cases import _StateDirTest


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
                mock.patch.object(clip_fetch, "fetch_clip",
                                  mock.Mock(return_value=clip)) as fc, \
                mock.patch.object(clip_fetch, "extract_frames",
                                  mock.Mock(return_value={3000: "/f.jpg"})) as ef, \
                mock.patch.object(clip_fetch, "prune"), \
                mock.patch("cv2.imread", return_value=np.zeros(shape, "uint8")
                           if frame else None), \
                mock.patch.object(vlm_describe, "enabled", return_value=vlm), \
                mock.patch.object(vlm_describe, "describe",
                                  describe or mock.Mock(return_value=text)) as self.describe, \
                mock.patch.object(warmup, "_get_tagger",
                                  mock.Mock(return_value=tagger if tags is not None else None)), \
                mock.patch.object(e5_embed, "passage_embed",
                                  mock.Mock(return_value=vec)) as self.passage, \
                mock.patch.object(requests, "post", post):
            describe_handler._handle_describe("192.0.2.5", "fcecdaaabbcc", task or self.TASK,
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
        with mock.patch.object(ram_tagger, "vehicle_crop_objects",
                               return_value=self._WHITE_CAR) as crop, \
                mock.patch.object(describe_handler, "_attribute_labels", return_value=list(attrs)):
            body = self._run(task=task, tags=list(tags)).call_args.kwargs["json"]
        return body.get("labels"), crop

    def test_main_object_ranking(self):
        main = describe_handler._describe_main_object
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
        with mock.patch.object(ram_tagger, "vehicle_crop_objects",
                               return_value=self._WHITE_CAR) as crop, \
                mock.patch.object(describe_handler, "_attribute_labels", return_value=[]) as attrs:
            self._run(task=task, tags=["car"])
        self.assertEqual(self.extract.call_args.args[2], [3000])
        box = (1.0, 0.0, 2.0, 4.0)  # coord on the 4x4 frame
        self.assertEqual(crop.call_args.args[2], box)
        self.assertEqual(attrs.call_args.args[2:], ("vehicle", box))

    def test_no_request_box_without_object_types(self):
        with mock.patch.object(describe_handler, "_attribute_labels", return_value=[]) as attrs:
            self._run(tags=["car"])
        self.assertEqual(attrs.call_args.args[2:], (None, None))
        self.assertEqual(self.extract.call_args.args[2], [3000])

    def test_bad_request_coord_is_no_box(self):
        import numpy as np
        img = np.zeros((10, 20, 3), "uint8")
        for coord in (None, [1, 2], ["x", 0, 1, 1], [0, 0, 0, 5], "abcd"):
            self.assertIsNone(describe_handler._request_box(coord, img), coord)
        self.assertEqual(describe_handler._request_box([500, 100, 250, 500], img),
                         (10.0, 1.0, 5.0, 5.0))

    def test_crop_colour_replaces_the_vlm_colour(self):
        labels, _crop = self._labels(self._task("vehicle"),
                                     attrs=["bodyStyle:pickup", "color:gray"])
        self.assertEqual(labels, ["bodyStyle:pickup", "vehicleType:car", "color:white"])

    def test_vlm_colour_kept_without_a_crop_colour(self):
        labels, _crop = self._labels(self._task("person", "vehicle"),
                                     attrs=["gender:male", "color:gray"])
        self.assertIn("color:gray", labels)
        self.assertEqual(describe_handler._merge_describe_labels(["vehicleType:car"], ["color:gray"]),
                         ["color:gray", "vehicleType:car"])
        self.assertEqual(describe_handler._merge_describe_labels(None, ["color:gray"]), ["color:gray"])

    def test_merge_keeps_clothing_colours(self):
        self.assertEqual(describe_handler._merge_describe_labels(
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
        self.assertEqual(describe_handler._merge_describe_labels(["vehicleType:suv"],
                                                            ["vehicleType:truck"]),
                         ["vehicleType:truck", "vehicleType:suv"])
        # Clothing colours are not single-valued (a coat over a shirt).
        self.assertEqual(describe_handler._merge_describe_labels(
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
        fetched = []

        def fetch(url, headers, cert, path):
            fetched.append(url)
            return path

        with mock.patch.object(clip_fetch, "fetch_image", fetch):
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
        with mock.patch.object(clip_fetch, "fetch_image",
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
        with mock.patch.object(describe_handler, "time", fake_time):
            post = self._run(describe=mock.Mock(side_effect=describe), received=0.0, **kw)
        return post.call_args.kwargs["json"]

    def _at(self, now, **kw):
        """_run with the clock stopped at ``now`` and the task arrived at 0."""
        fake_time = mock.Mock(wraps=time)
        fake_time.monotonic.return_value = now
        with mock.patch.object(describe_handler, "time", fake_time):
            return self._run(received=0.0, **kw).call_args.kwargs["json"]

    def test_deadline_is_under_protects_describe_timeout(self):
        self.assertLess(describe_handler.DESCRIBE_DEADLINE_S, 180)

    def test_summary_gets_its_own_limit_or_the_time_left(self):
        self._at(1.0)
        self.assertEqual(self.describe.call_args.kwargs["timeout"],
                         vlm_describe.OPENAI_TIMEOUT_S)
        self._at(1.0, env={"DIYKEY_VLM_TIMEOUT": "60"})
        self.assertEqual(self.describe.call_args.kwargs["timeout"], 60.0)
        self._at(describe_handler.DESCRIBE_DEADLINE_S - 5)  # a slow frame fetch or a long queue
        self.assertEqual(self.describe.call_args.kwargs["timeout"], 5.0)

    def test_describe_that_waited_in_the_queue_is_still_described(self):
        body = self._at(40.0)
        self.assertEqual(body["description"], "A person walks.")
        self.assertNotIn("failed", body)

    def test_out_of_time_posts_a_failure_without_describing(self):
        for now, env in ((describe_handler.DESCRIBE_DEADLINE_S - 1, {}),
                         (40.0, {"DIYKEY_DESCRIBE_DEADLINE_S": "30"})):
            body = self._at(now, env=env)
            self.describe.assert_not_called()
            self.assertEqual((body["description"], body["failed"]),
                             ("", [{"reason": "out of time"}]), env)

    def test_deadline_setting(self):
        describe_handler._describe_deadline_warned.clear()
        self.addCleanup(describe_handler._describe_deadline_warned.clear)
        deadline = describe_handler._describe_deadline_s
        self.assertEqual(deadline({}), describe_handler.DESCRIBE_DEADLINE_S)
        self.assertEqual(deadline({"DIYKEY_DESCRIBE_DEADLINE_S": "600"}), 600.0)
        for bad in ("soon", "0", "-5", "9", "1801"):
            with self.assertLogs("diykey.ucp4", "WARNING"):
                self.assertEqual(deadline({"DIYKEY_DESCRIBE_DEADLINE_S": bad}),
                                 describe_handler.DESCRIBE_DEADLINE_S, bad)
        with self.assertNoLogs("diykey.ucp4", "WARNING"):  # once per value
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
        with mock.patch.object(vlm_describe, "attributes",
                               return_value=["gender:female"]) as attrs:
            body = self._clocked(60.0, task=task, env={"DIYKEY_DESCRIBE_ATTRS": "1"},
                                 shape=(100, 100, 3))
        self.assertEqual(attrs.call_args.kwargs["timeout"],
                         describe_handler.DESCRIBE_DEADLINE_S - 60.0)
        self.assertEqual(body["labels"], ["gender:female"])

    def test_slow_summary_skips_the_attributes(self):
        task = self._person_attrs_task()
        with mock.patch.object(vlm_describe, "attributes",
                               return_value=["gender:female"]) as attrs:
            body = self._clocked(describe_handler.DESCRIBE_DEADLINE_S - 1, task=task,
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
        with mock.patch.object(describe_handler, "_describe_frame",
                               side_effect=RuntimeError("bad request")), \
                self.assertLogs("diykey.ucp4", "WARNING"):
            body = self._run(task=self.IMAGES_TASK).call_args.kwargs["json"]
        self.assertEqual(body["description"], "")
        self.assertEqual(body["failed"], [{"objectId": "o1", "reason": "no frame"},
                                          {"objectId": "o2", "reason": "no frame"}])

    def test_labels_error_still_posts_the_description(self):
        with mock.patch.object(describe_handler, "_attribute_labels",
                               side_effect=RuntimeError("detector")), \
                self.assertLogs("diykey.ucp4", "WARNING"):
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

        with mock.patch.object(clip_fetch, "fetch_image", fetch):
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
        with mock.patch.object(task_queue, "_submit_task", submit), \
                mock.patch.object(config, "pinned_fw_version",
                                  return_value=None):
            t0 = time.monotonic()
            actions.handle_action({"action": "RequestAI"}, self.TASK, device)
        args = submit.call_args.args[2]
        self.assertEqual(args[:4], ("192.0.2.1", "fcecdaaabbcc", self.TASK, "2.2.8"))
        # When the task arrived: the describe deadline counts from it.
        self.assertTrue(t0 <= args[4] <= time.monotonic(), args[4])

    def test_action_dispatch(self):
        submit = mock.Mock(return_value=True)
        device = {"console_host": "192.0.2.5", "mac_nosep": "fcecdaaabbcc", "version": "2.2.8"}
        with mock.patch.object(task_queue, "_submit_task", submit):
            actions.handle_action({"action": "RequestAI"}, self.TASK, device)
            actions.handle_action(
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
        with mock.patch.object(requests, "post", post):
            describe_handler._handle_generate_embeddings("192.0.2.5", "fcecdaaabbcc", task)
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
                mock.patch.object(ucp4_state, "STATE_DIR", "/tmp/x"), \
                mock.patch.object(clip_fetch, "fetch_image", return_value="/tmp/x.jpg"), \
                mock.patch("cv2.imread", return_value=object()), \
                mock.patch.object(reid_model, "embed_raw", lambda _i: next(vecs)), \
                mock.patch.object(requests, "post", post):
            describe_handler._handle_generate_embeddings("192.0.2.5", "fcecdaaabbcc", self._task())
        body = post.call_args.kwargs["json"]
        self.assertEqual(len(body["embeddings"]), 1)
        e = body["embeddings"][0]
        self.assertEqual((e["objectId"], e["dim"], len(e["reidEmbed"])), ("o1", 512, 512))
        self.assertEqual(body["failed"], [{"objectId": "o2", "reason": "embed failed"}])


if __name__ == "__main__":
    unittest.main()
