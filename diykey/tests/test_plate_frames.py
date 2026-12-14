# SPDX-License-Identifier: AGPL-3.0-or-later
"""plate_frames: which extra frames of a vehicle the plate reader gets, and clip_fetch.read_frames."""
import os
import tempfile
import time
import unittest

import numpy as np

from diykey.ai import clip_fetch
from diykey.ai import plate_frames as pf


def _texture(h, w, seed=0):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


class Settings(unittest.TestCase):
    def test_frame_count(self):
        self.assertEqual(pf.frame_count({}), pf.DEFAULT_FRAMES)
        self.assertEqual(pf.frame_count({"DIYKEY_LPR_FUSION_FRAMES": "0"}), 0)
        self.assertEqual(pf.frame_count({"DIYKEY_LPR_FUSION_FRAMES": "3"}), 3)
        self.assertEqual(pf.frame_count({"DIYKEY_LPR_FUSION_FRAMES": "x"}), pf.DEFAULT_FRAMES)


class Tracks(unittest.TestCase):
    def test_points_group_by_tracker_in_time_order(self):
        t = pf.tracks([(2000, "7", [0, 0, 10, 10]), (1000, 7, [1, 1, 10, 10]),
                       (1000, 7, [2, 2, 10, 10]), (500, None, [0, 0, 1, 1]),
                       (500, 8, None), (500, 9, [1, 2])])
        self.assertEqual(list(t), [7])
        self.assertEqual([ms for ms, _ in t[7]], [1000, 2000])
        self.assertEqual(t[7][0][1], [2.0, 2.0, 10.0, 10.0])  # the later box at one ms wins

    def test_box_is_interpolated_between_and_held_past_the_ends(self):
        path = [(1000, [0, 0, 100, 100]), (2000, [100, 0, 300, 100])]
        box, dt = pf.box_at(path, 1500)
        self.assertEqual(box, [50, 0, 200, 100])
        self.assertEqual(dt, 500)
        self.assertEqual(pf.box_at(path, 800), ([0, 0, 100, 100], 200))
        self.assertEqual(pf.box_at(path, 2100), ([100, 0, 300, 100], 100))
        self.assertEqual(pf.box_at(path, 2000)[1], 0)


class Plan(unittest.TestCase):
    def test_only_where_the_box_is_large(self):
        # The car grows from 100x100 to 400x400: only the last part is large enough.
        path = {5: [(0, [0, 0, 100, 100]), (3000, [0, 0, 400, 400])]}
        out = pf.plan(path, [], per_vehicle=50)
        biggest = 400 * 400
        for ms, box, margin in out[5]:
            self.assertGreaterEqual(box[2] * box[3], pf.LARGE * biggest)
        self.assertGreater(out[5][0][0], 1500)
        self.assertEqual(out[5][-1][0], 3000 + pf.HOLD_MS)

    def test_moments_already_grabbed_are_skipped(self):
        path = {5: [(1000, [0, 0, 300, 300]), (1400, [0, 0, 300, 300])]}
        out = pf.plan(path, [1000, 1400], per_vehicle=50)
        self.assertNotIn(1000, [ms for ms, *_ in out[5]])
        self.assertNotIn(1400, [ms for ms, *_ in out[5]])
        self.assertIn(1200, [ms for ms, *_ in out[5]])

    def test_candidates_are_capped_and_spread_over_the_track(self):
        path = {5: [(0, [0, 0, 300, 300]), (30000, [0, 0, 300, 300])]}
        out = pf.plan(path, [], per_vehicle=2)[5]
        self.assertEqual(len(out), 2 * pf.CANDIDATES_PER_FRAME)
        self.assertEqual(out[0][0], -pf.HOLD_MS)
        self.assertEqual(out[-1][0], 30000 + pf.HOLD_MS)

    def test_margin_grows_away_from_protects_boxes(self):
        path = {5: [(0, [0, 0, 300, 300]), (2000, [0, 0, 300, 300])]}
        out = {ms: margin for ms, _, margin in pf.plan(path, [], per_vehicle=50)[5]}
        self.assertEqual(out[0], pf.MARGIN)
        self.assertGreater(out[1000], out[100])
        self.assertLessEqual(max(out.values()), pf.MAX_MARGIN)

    def test_off(self):
        self.assertEqual(pf.plan({5: [(0, [0, 0, 300, 300])]}, [], per_vehicle=0), {})


class Pick(unittest.TestCase):
    def test_sharpest_spread_out_in_time_order(self):
        cands = [{"ms": 0, "sharp": 5}, {"ms": 100, "sharp": 9}, {"ms": 200, "sharp": 8},
                 {"ms": 400, "sharp": 7}, {"ms": 600, "sharp": 1}]
        got = pf.pick(cands, 2, min_gap=150)
        self.assertEqual([c["ms"] for c in got], [100, 400])  # 200 is too close to 100

    def test_fewer_than_asked(self):
        self.assertEqual(len(pf.pick([{"ms": 0, "sharp": 1}], 4)), 1)


class Sharpness(unittest.TestCase):
    def test_blur_scores_lower(self):
        import cv2
        img = _texture(120, 200)
        self.assertGreater(pf.sharpness(img), pf.sharpness(cv2.GaussianBlur(img, (9, 9), 3)))

    def test_a_small_crop_scores_lower(self):
        import cv2
        img = _texture(240, 400)
        small = cv2.resize(img, (100, 60), interpolation=cv2.INTER_AREA)
        self.assertGreater(pf.sharpness(img), pf.sharpness(small))


class Crop(unittest.TestCase):
    def test_crop_and_its_origin(self):
        frame = np.zeros((200, 400, 3), np.uint8)
        img, origin = pf.crop(frame, [250, 250, 500, 500], 0.1)
        self.assertEqual(origin, (80, 40))
        self.assertEqual(img.shape[:2], (120, 240))

    def test_tiny_crop_is_none(self):
        self.assertIsNone(pf.crop(np.zeros((100, 100, 3), np.uint8), [0, 0, 50, 50], 0))


class Collect(unittest.TestCase):
    def test_sharpest_frames_per_vehicle_with_their_place_in_the_frame(self):
        import cv2
        sharp = _texture(200, 400, 1)
        blurry = cv2.GaussianBlur(sharp, (15, 15), 5)
        frames = {1000: blurry, 1200: sharp, 1400: blurry, 1600: sharp}
        asked = []

        def read(clip, start, moments, deadline=None):
            asked.append((clip, start, list(moments)))
            for ms in moments:
                yield ms, frames[ms]

        planned = {5: [(ms, [100, 100, 500, 500], 0.15) for ms in sorted(frames)]}
        out = pf.collect("/x.mp4", 900, planned, 2, read=read)
        self.assertEqual(asked, [("/x.mp4", 900, [1000, 1200, 1400, 1600])])
        self.assertEqual([c["ms"] for c in out[5]], [1200, 1600])
        c = out[5][0]
        self.assertEqual(c["shape"], (200, 400))
        self.assertEqual(c["origin"], (10, 5))
        self.assertEqual(c["coord"], [100, 100, 500, 500])
        x0, y0 = c["origin"]
        np.testing.assert_array_equal(c["crop"], sharp[y0:y0 + c["crop"].shape[0],
                                                       x0:x0 + c["crop"].shape[1]])


class ReadFrames(unittest.TestCase):
    """clip_fetch.read_frames on a small generated clip: frame i is filled with 10 * i."""
    FPS = 10

    @classmethod
    def setUpClass(cls):
        import cv2
        cls.dir = tempfile.TemporaryDirectory()
        cls.clip = os.path.join(cls.dir.name, "ev.mp4")
        w = cv2.VideoWriter(cls.clip, cv2.VideoWriter_fourcc(*"mp4v"), cls.FPS, (64, 48))
        if not w.isOpened():
            raise unittest.SkipTest("no mp4v writer in this OpenCV")
        for i in range(25):
            w.write(np.full((48, 64, 3), 10 * i, np.uint8))
        w.release()

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def frame_index(self, frame):
        return int(round(float(frame.mean()) / 10))

    def test_each_moment_gets_its_frame(self):
        start = 1_000_000
        moments = [start + 300, start + 2200, start + 500, start + 520, start - 100,
                   start + 60_000]
        got = list(clip_fetch.read_frames(self.clip, start, moments))
        self.assertEqual([ms for ms, _ in got], [start + 300, start + 500, start + 520,
                                                start + 2200])
        self.assertEqual([self.frame_index(f) for _, f in got], [3, 5, 5, 22])

    def test_saved_clip_start_is_used(self):
        with open(self.clip + ".start", "w") as f:
            f.write("2000000")
        self.addCleanup(os.remove, self.clip + ".start")
        got = list(clip_fetch.read_frames(self.clip, 1, [2_000_700]))
        self.assertEqual(self.frame_index(got[0][1]), 7)

    def test_stops_at_the_deadline(self):
        self.assertEqual(list(clip_fetch.read_frames(self.clip, 0, [100, 200],
                                                     deadline=time.monotonic() - 1)), [])

    def test_unreadable_clip_yields_nothing(self):
        with self.assertLogs("diykey.clips", "WARNING"):
            self.assertEqual(list(clip_fetch.read_frames(
                os.path.join(self.dir.name, "missing.mp4"), 0, [100])), [])


if __name__ == "__main__":
    unittest.main()
