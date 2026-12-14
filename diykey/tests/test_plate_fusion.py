# SPDX-License-Identifier: AGPL-3.0-or-later
"""plate_fusion: frames fused slot by slot, and plates decoded against national formats."""
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from diykey.ai import lpr
from diykey.ai import plate_fusion as pf
from diykey.ai import plate_memory

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
PAD = "_"
REGIONS = ["Slovakia", "United States", "Unknown"]
SLOTS = 10


def probs(text, sure=0.9, alt=None):
    """Slot probabilities for `text`, padded; alt {slot: (char, p)} moves p to a second guess."""
    p = np.full((SLOTS, len(ALPHABET)), (1 - sure) / (len(ALPHABET) - 1))
    for i in range(SLOTS):
        c = text[i] if i < len(text) else PAD
        p[i, ALPHABET.index(c)] = sure
    for i, (c, q) in (alt or {}).items():
        p[i] *= (1 - q) / p[i].sum()
        p[i, ALPHABET.index(c)] = q
        p[i] /= p[i].sum()
    return p


def region(name, q=0.9):
    r = np.full(len(REGIONS), (1 - q) / (len(REGIONS) - 1))
    r[REGIONS.index(name)] = q
    return r


class Templates(unittest.TestCase):
    def test_repeats_and_sets_expand(self):
        ts = pf.templates("A{1,2}9[EH]")
        self.assertEqual([len(t) for t in ts], [3, 4])
        self.assertEqual(ts[0][-1], "EH")
        self.assertEqual(pf.templates("[0-2B]")[0][0], "012B")

    def test_bad_pattern_is_refused(self):
        with self.assertRaises(ValueError):
            pf.templates("A?9")

    def test_every_built_in_format_parses(self):
        for name, patterns in pf.FORMATS.items():
            for p in patterns:
                self.assertTrue(pf.templates(p), (name, p))


class Fuse(unittest.TestCase):
    def test_sharp_frames_outvote_a_blurry_one(self):
        good = probs("RK099AN", 0.9)
        blurry = probs("RK099AN", 0.9, alt={2: ("8", 0.85)})
        logp, _ = pf.fuse([(good, None, 1.0), (good, None, 1.0), (blurry, None, 0.3)])
        self.assertEqual(pf.decode(logp, ALPHABET, PAD)["text"], "RK099AN")

    def test_one_blurred_frame_does_not_veto(self):
        # The product of beliefs would; the mean keeps the plate readable.
        doubt = probs("RK099AN", 0.9, alt={4: ("Q", 0.97)})
        logp, _ = pf.fuse([(probs("RK099AN"), None, 1.0)] * 3 + [(doubt, None, 1.0)])
        d = pf.decode(logp, ALPHABET, PAD)
        self.assertEqual(d["text"], "RK099AN")
        self.assertGreater(d["min_conf"], 0.4)

    def test_regions_are_averaged(self):
        _, r = pf.fuse([(probs("AB1"), region("Slovakia"), 1.0),
                        (probs("AB1"), region("United States"), 1.0)])
        self.assertAlmostEqual(r[0], r[1])

    def test_no_reads_is_an_error(self):
        with self.assertRaises(ValueError):
            pf.fuse([(probs("AB1"), None, 0.0)])


class Decode(unittest.TestCase):
    def decode(self, p, reg=None):
        return pf.decode(np.log(p + pf.EPS), ALPHABET, PAD, reg, REGIONS)

    def test_format_fixes_a_look_alike(self):
        # Slovak plates are AA999AA: an O in a digit slot is the OCR's second-best 0.
        p = probs("RKO99AN", 0.6, alt={2: ("0", 0.35)})
        d = self.decode(p, region("Slovakia"))
        self.assertEqual(d["text"], "RK099AN")
        self.assertTrue(d["formatted"])
        self.assertEqual(d["region"], "Slovakia")

    def test_a_plate_the_formats_dont_know_stays_as_read(self):
        # The format would need a character the OCR all but ruled out.
        d = self.decode(probs("RKO99AN", 0.98), region("Slovakia"))
        self.assertEqual(d["text"], "RKO99AN")
        self.assertFalse(d["formatted"])

    def test_an_unsure_region_brings_no_format(self):
        p = probs("RKO99AN", 0.6, alt={2: ("0", 0.35)})
        self.assertEqual(self.decode(p, region("Slovakia", q=0.2))["text"], "RKO99AN")

    def test_regions_without_formats_decode_loosely(self):
        d = self.decode(probs("8ABC123"), region("United States"))
        self.assertEqual(d["text"], "8ABC123")
        self.assertEqual(d["region"], "United States")
        self.assertFalse(d["formatted"])

    def test_padding_ends_the_plate(self):
        self.assertEqual(self.decode(probs("AB12"))["text"], "AB12")

    def test_confidence_is_the_characters_geometric_mean(self):
        d = self.decode(probs("AB12", 0.8))
        self.assertAlmostEqual(d["conf"], 0.8, places=3)
        self.assertAlmostEqual(d["min_conf"], 0.8, places=3)


class Rate(unittest.TestCase):
    def test_a_given_plate_is_scored_like_decode(self):
        logp = np.log(probs("AB12", 0.8) + pf.EPS)
        d = pf.decode(logp, ALPHABET, PAD)
        r = pf.rate(logp, "AB12", ALPHABET, PAD)
        for k in ("text", "conf", "min_conf", "score"):
            self.assertAlmostEqual(r[k], d[k]) if k != "text" else self.assertEqual(r[k], d[k])
        self.assertLess(pf.rate(logp, "AB13", ALPHABET, PAD)["score"], r["score"])

    def test_plates_it_cannot_score(self):
        logp = np.log(probs("AB12") + pf.EPS)
        self.assertIsNone(pf.rate(logp, "AB-12", ALPHABET, PAD))
        self.assertIsNone(pf.rate(logp, "A" * (SLOTS + 1), ALPHABET, PAD))
        self.assertIsNone(pf.rate(logp, "", ALPHABET, PAD))
        self.assertIsNone(pf.rate(logp, "AB_2", ALPHABET, PAD))


class Weight(unittest.TestCase):
    def test_small_plates_count_for_less(self):
        self.assertLess(pf.weight(0.9, 30), pf.weight(0.9, 90))
        self.assertEqual(pf.weight(0.9, 200), pf.weight(0.9, 90))
        self.assertGreater(pf.weight(0.9, 1), 0)


class _FusionReader:
    def reader(self, per_call):
        calls = iter(per_call)

        def read(crop):
            return next(calls)
        read.meta = (ALPHABET, PAD, REGIONS)
        return read

    def track(self, n):
        frames = {ts: np.zeros((480, 640, 3), np.uint8) for ts in range(n)}
        meta = [{"ts": ts, "roi": {"trackerId": 5, "objectType": "vehicle",
                                   "coord": [100, 100, 400, 400]}} for ts in range(n)]
        return frames, meta


class BuildLprFused(_FusionReader, unittest.TestCase):
    """build_lpr with a fusion reader: one plate per vehicle from all its frames."""

    def test_frames_are_fused_into_one_plate(self):
        frames, meta = self.track(3)
        sure, doubt = probs("RK099AN", 0.9), probs("RK099AN", 0.9, alt={2: ("8", 0.85)})
        reads = [[(0.9, (10, 10, 110, 40), sure, region("Slovakia"))],
                 [(0.9, (10, 10, 110, 40), sure, region("Slovakia"))],
                 [(0.6, (10, 10, 50, 25), doubt, region("Slovakia"))]]
        res, _ = lpr.build_lpr("cam", "evt", frames, meta, fusion_reader=self.reader(reads))
        attrs = res["lprAttrs"]["5"]
        self.assertEqual(attrs["matchedName"], "RK099AN")
        self.assertIn("RK899AN", attrs["namesTopK"])  # the doubtful frame's own read, as a runner-up
        self.assertEqual(res["eventTracks"][0]["descriptors"][0]["name"], "RK099AN")

    def test_unreadable_plates_are_dropped(self):
        frames, meta = self.track(2)
        flat = np.full((SLOTS, len(ALPHABET)), 1.0 / len(ALPHABET))
        reads = [[(0.9, (10, 10, 110, 40), flat, None)]] * 2
        self.assertIsNone(lpr.build_lpr("cam", "evt", frames, meta, fusion_reader=self.reader(reads)))

    def test_extra_frames_join_the_fusion(self):
        frames, meta = self.track(1)
        doubt = probs("RK099AN", 0.9, alt={2: ("8", 0.85)})
        sure = probs("RK099AN", 0.95)
        reads = [[(0.6, (10, 10, 110, 40), doubt, None)],
                 [(0.9, (20, 30, 160, 70), sure, None)], [(0.9, (20, 30, 160, 70), sure, None)]]
        extra = {"5": [{"ms": t, "crop": np.zeros((100, 200, 3), np.uint8), "origin": (300, 200),
                        "shape": (1080, 1920), "coord": [150, 150, 400, 400]} for t in (7, 8)],
                 "6": [{"ms": 9, "crop": np.zeros((100, 200, 3), np.uint8), "origin": (0, 0),
                        "shape": (1080, 1920), "coord": [1, 1, 1, 1]}]}  # not this event's
        res, _ = lpr.build_lpr("cam", "evt", frames, meta, fusion_reader=self.reader(reads),
                               extra=extra)
        self.assertEqual(res["lprAttrs"]["5"]["matchedName"], "RK099AN")
        self.assertEqual(list(res["lprAttrs"]), ["5"])
        # The sharper extra frame anchors the plate box, placed in its own frame's pixels.
        track = res["eventTracks"][0]
        self.assertEqual(track["timestamp"], 7)
        self.assertEqual(track["descriptors"][0]["coord"],
                         lpr._norm_box(320, 230, 460, 270, 1920, 1080))

    def test_extra_frames_alone(self):
        meta = [{"ts": 0, "roi": {"trackerId": 5, "objectType": "vehicle",
                                  "coord": [100, 100, 400, 400]}}]
        extra = {5: [{"ms": 3, "crop": np.zeros((100, 200, 3), np.uint8), "origin": (0, 0),
                      "shape": (480, 640), "coord": [100, 100, 400, 400]}]}
        reads = [[(0.9, (10, 10, 110, 40), probs("AB1234"), None)]]
        res, _ = lpr.build_lpr("cam", "evt", {}, meta, fusion_reader=self.reader(reads),
                               extra=extra)
        self.assertEqual(res["lprAttrs"]["5"]["matchedName"], "AB1234")

    def test_plates_under_the_fusion_floor_are_ignored(self):
        frames, meta = self.track(1)
        reads = [[(0.9, (10, 10, 10 + lpr.FUSION_MIN_PX - 1, 20), probs("AB123"), None)]]
        self.assertIsNone(lpr.build_lpr("cam", "evt", frames, meta, fusion_reader=self.reader(reads)))


class BuildLprMemory(_FusionReader, unittest.TestCase):
    """build_lpr with the instance's plate memory."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = tmp.name
        env = mock.patch.dict(os.environ, {"DIYKEY_LPR_KNOWN": "1", "DIYKEY_LPR_COOLDOWN_MIN": "60"})
        env.start()
        self.addCleanup(env.stop)
        plate_memory._holds.clear()
        self.addCleanup(plate_memory._holds.clear)
        self.events = 0

    def build(self, plate_probs, now, tracker=5, coord=(100, 100, 400, 400), camera="cam",
              accepted=True):
        """One event's result, then its upload: settled as Protect accepted it, or not."""
        frames = {0: np.zeros((480, 640, 3), np.uint8)}
        meta = [{"ts": 0, "roi": {"trackerId": tracker, "objectType": "vehicle",
                                  "coord": list(coord)}}]
        reads = [[(0.9, (10, 10, 110, 40), plate_probs, None)]]
        self.events += 1
        event = f"evt{self.events}"
        res = lpr.build_lpr(camera, event, frames, meta, fusion_reader=self.reader(reads),
                            state_dir=self.d, now_ms=now)
        if accepted is not None:
            plate_memory.settle(self.d, event, accepted and res is not None, now_ms=now)
        return res

    def seen(self, plate, times, camera="elsewhere"):
        with plate_memory.opened(self.d, 0) as s:
            for i in range(times):
                plate_memory.record(s, plate, camera, [1, 1, 1, 1], i)

    def test_known_plate_replaces_a_near_read(self):
        self.seen("RK099AN", plate_memory.KNOWN_MIN)
        res, _ = self.build(probs("RK899AN", 0.6, alt={2: ("0", 0.3)}), 10)
        attrs = res["lprAttrs"]["5"]
        self.assertEqual(attrs["matchedName"], "RK099AN")
        self.assertEqual(attrs["namesTopK"][:2], ["RK099AN", "RK899AN"])
        self.assertEqual(plate_memory.load(self.d)["plates"]["RK099AN"]["count"],
                         plate_memory.KNOWN_MIN + 1)

    def test_an_unsure_read_of_a_known_plate_is_sent(self):
        unsure = probs("RK099AN", 0.5, alt={4: ("8", 0.3)})  # 9 at 0.35: under the floor
        self.assertIsNone(self.build(unsure, 10))
        self.seen("RK099AN", plate_memory.KNOWN_MIN)
        res, _ = self.build(unsure, 20)
        self.assertEqual(res["lprAttrs"]["5"]["matchedName"], "RK099AN")

    def test_an_unsure_read_near_a_known_plate_is_sent_as_it(self):
        self.seen("RK099AN", plate_memory.KNOWN_MIN)
        unsure = probs("RK899AN", 0.55, alt={2: ("0", 0.3)})  # 8 at 0.385: under the floor
        res, _ = self.build(unsure, 10)
        self.assertEqual(res["lprAttrs"]["5"]["matchedName"], "RK099AN")

    def test_rarely_seen_plate_is_not_used(self):
        self.seen("RK099AN", plate_memory.KNOWN_MIN - 1)
        res, _ = self.build(probs("RK899AN", 0.6, alt={2: ("0", 0.3)}), 10)
        self.assertEqual(res["lprAttrs"]["5"]["matchedName"], "RK899AN")

    def test_known_plates_off(self):
        self.seen("RK099AN", plate_memory.KNOWN_MIN)
        with mock.patch.dict(os.environ, {"DIYKEY_LPR_KNOWN": "0"}):
            res, _ = self.build(probs("RK899AN", 0.6, alt={2: ("0", 0.3)}), 10)
        self.assertEqual(res["lprAttrs"]["5"]["matchedName"], "RK899AN")

    def test_parked_car_is_sent_once_per_cooldown(self):
        p = probs("AB1234")
        self.assertIsNotNone(self.build(p, 0))
        self.assertIsNone(self.build(p, 60000))                          # parked
        self.assertIsNotNone(self.build(p, 60000, coord=(600, 100, 300, 400)))  # moved
        self.assertIsNotNone(self.build(p, 60000, camera="cam2"))
        self.assertIsNotNone(self.build(p, 3600000))                     # an hour on

    def test_only_the_parked_vehicle_is_skipped(self):
        self.build(probs("AB1234"), 0)
        frames = {0: np.zeros((480, 640, 3), np.uint8)}
        meta = [{"ts": 0, "roi": {"trackerId": 5, "objectType": "vehicle",
                                  "coord": [100, 100, 400, 400]}},
                {"ts": 0, "roi": {"trackerId": 6, "objectType": "vehicle",
                                  "coord": [600, 100, 300, 400]}}]
        reads = [[(0.9, (10, 10, 110, 40), probs("AB1234"), None)],
                 [(0.9, (10, 10, 110, 40), probs("CD5678"), None)]]
        res, _ = lpr.build_lpr("cam", "evt-both", frames, meta, fusion_reader=self.reader(reads),
                               state_dir=self.d, now_ms=1000)
        self.assertEqual(list(res["lprAttrs"]), ["6"])
        self.assertEqual([t["descriptors"][0]["name"] for t in res["eventTracks"]], ["CD5678"])

    def test_a_plate_counts_only_once_protect_has_it(self):
        p = probs("AB1234")
        self.assertIsNotNone(self.build(p, 0, accepted=False))
        self.assertNotIn("AB1234", plate_memory.load(self.d)["plates"])
        self.assertIsNotNone(self.build(p, 60000))  # the failed upload started no pause
        self.assertEqual(plate_memory.load(self.d)["plates"]["AB1234"]["count"], 1)

    def test_a_plate_on_its_way_holds_the_spot(self):
        p = probs("AB1234")
        self.assertIsNotNone(self.build(p, 0, accepted=None))  # built, not yet uploaded
        self.assertIsNone(self.build(p, 1000, accepted=None))  # an event alongside it
        self.assertNotIn("AB1234", plate_memory.load(self.d)["plates"])

    def test_an_unsettled_hold_lapses(self):
        p = probs("AB1234")
        self.build(p, 0, accepted=None)
        self.assertIsNotNone(self.build(p, plate_memory.HOLD_MS + 1, accepted=None))

    def test_cooldown_off(self):
        with mock.patch.dict(os.environ, {"DIYKEY_LPR_COOLDOWN_MIN": "0"}):
            self.assertIsNotNone(self.build(probs("AB1234"), 0))
            self.assertIsNotNone(self.build(probs("AB1234"), 1000))

    def test_nothing_kept_without_a_state_folder(self):
        frames, meta = self.track(1)
        reads = [[(0.9, (10, 10, 110, 40), probs("AB1234"), None)]]
        self.assertIsNotNone(lpr.build_lpr("cam", "evt", frames, meta,
                                           fusion_reader=self.reader(reads)))
        self.assertEqual(os.listdir(self.d), [])


if __name__ == "__main__":
    unittest.main()
