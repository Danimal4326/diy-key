# SPDX-License-Identifier: AGPL-3.0-or-later
"""plate_memory: known plates, parked cars, and the per-instance file."""
import json
import math
import os
import tempfile
import unittest

import numpy as np

from diykey.ai import plate_fusion
from diykey.ai import plate_memory as pm
from diykey.tests.test_plate_fusion import ALPHABET, PAD, probs

DAY = 86400000


def fused(p):
    return np.log(p + plate_fusion.EPS)


def read_of(logp):
    return plate_fusion.decode(logp, ALPHABET, PAD)


class Settings(unittest.TestCase):
    def test_known_is_on_unless_turned_off(self):
        self.assertTrue(pm.known_enabled({}))
        self.assertTrue(pm.known_enabled({"DIYKEY_LPR_KNOWN": ""}))
        self.assertFalse(pm.known_enabled({"DIYKEY_LPR_KNOWN": "0"}))

    def test_cooldown(self):
        self.assertEqual(pm.cooldown_ms({}), 60 * 60000)
        self.assertEqual(pm.cooldown_ms({"DIYKEY_LPR_COOLDOWN_MIN": "0"}), 0)
        self.assertEqual(pm.cooldown_ms({"DIYKEY_LPR_COOLDOWN_MIN": "1.5"}), 90000)
        self.assertEqual(pm.cooldown_ms({"DIYKEY_LPR_COOLDOWN_MIN": "x"}), 60 * 60000)


class OneApart(unittest.TestCase):
    def test_one_change(self):
        self.assertTrue(pm.one_apart("AB123", "AB128"))
        self.assertTrue(pm.one_apart("AB123", "AB1234"))
        self.assertTrue(pm.one_apart("AB123", "B123"))
        self.assertTrue(pm.one_apart("AB123", "AB23"))

    def test_not_one_change(self):
        self.assertFalse(pm.one_apart("AB123", "AB123"))
        self.assertFalse(pm.one_apart("AB123", "AB188"))
        self.assertFalse(pm.one_apart("AB123", "AB12345"))
        self.assertFalse(pm.one_apart("AB123", "BA123"))


class Match(unittest.TestCase):
    def test_unsure_character_takes_the_known_plate(self):
        # The OCR leans to 8 but gives 0 a fair share: the plate seen every day wins.
        logp = fused(probs("RK899AN", 0.6, alt={2: ("0", 0.3)}))
        read = read_of(logp)
        self.assertEqual(read["text"], "RK899AN")
        got = pm.match(logp, ALPHABET, PAD, read, {"RK099AN": 9})
        self.assertEqual(got["text"], "RK099AN")
        self.assertLess(got["min_conf"], read["min_conf"])

    def test_sure_character_keeps_the_read(self):
        # Another car whose plate really differs in one character.
        logp = fused(probs("RK899AN", 0.95))
        self.assertIsNone(pm.match(logp, ALPHABET, PAD, read_of(logp), {"RK099AN": 9}))

    def test_only_plates_one_character_away(self):
        logp = fused(probs("RK899AN", 0.6, alt={2: ("0", 0.3)}))
        self.assertIsNone(pm.match(logp, ALPHABET, PAD, read_of(logp), {"RK099AM": 9}))

    def test_the_best_scoring_known_plate_wins(self):
        logp = fused(probs("RK899AN", 0.5, alt={2: ("0", 0.3), 3: ("B", 0.2)}))
        got = pm.match(logp, ALPHABET, PAD, read_of(logp), {"RK8B9AN": 50, "RK099AN": 4})
        self.assertEqual(got["text"], "RK099AN")

    def test_margin(self):
        logp = fused(probs("RK899AN", 0.6, alt={2: ("0", 0.3)}))
        read = read_of(logp)
        self.assertIsNone(pm.match(logp, ALPHABET, PAD, read, {"RK099AN": 9},
                                   margin=math.log(0.9)))


class Store(unittest.TestCase):
    CAM = "cam1"
    BOX = [100, 100, 300, 200]

    def store(self):
        return pm._empty()

    def test_known_needs_enough_sightings(self):
        s = self.store()
        for _ in range(pm.KNOWN_MIN - 1):
            pm.record(s, "AB123", self.CAM, self.BOX, 1000)
        self.assertEqual(pm.known(s), {})
        pm.record(s, "AB123", "cam2", self.BOX, 2000)
        self.assertEqual(pm.known(s), {"AB123": pm.KNOWN_MIN})
        self.assertEqual(s["plates"]["AB123"]["last_ms"], 2000)
        self.assertEqual(set(s["plates"]["AB123"]["cameras"]), {self.CAM, "cam2"})

    def test_parked_car_waits_for_the_cooldown(self):
        s = self.store()
        pm.record(s, "AB123", self.CAM, self.BOX, 0)
        hour = 3600000
        self.assertTrue(pm.recent(s, "AB123", self.CAM, [105, 102, 300, 200], 60000, hour))
        self.assertFalse(pm.recent(s, "AB123", self.CAM, self.BOX, hour, hour))
        self.assertFalse(pm.recent(s, "AB123", self.CAM, [500, 100, 300, 200], 60000, hour))
        self.assertFalse(pm.recent(s, "AB123", "cam2", self.BOX, 60000, hour))
        self.assertFalse(pm.recent(s, "AB124", self.CAM, self.BOX, 60000, hour))
        self.assertFalse(pm.recent(s, "AB123", self.CAM, self.BOX, 60000, 0))

    def test_cameras_per_plate_are_bounded(self):
        s = self.store()
        for i in range(pm.MAX_CAMERAS + 3):
            pm.record(s, "AB123", f"c{i}", self.BOX, i)
        cams = s["plates"]["AB123"]["cameras"]
        self.assertEqual(len(cams), pm.MAX_CAMERAS)
        self.assertNotIn("c0", cams)

    def test_prune_forgets_old_plates_then_keeps_known_and_recent(self):
        s = self.store()
        now = 100 * DAY
        pm.record(s, "OLD", self.CAM, self.BOX, now - pm.KEEP_MS - 1)
        for _ in range(pm.KNOWN_MIN):
            pm.record(s, "HOME", self.CAM, self.BOX, now - 10 * DAY)
        for i in range(5):
            pm.record(s, f"P{i}", self.CAM, self.BOX, now - i)
        pm.prune(s, now, max_plates=3)
        self.assertEqual(set(s["plates"]), {"HOME", "P0", "P1"})


class File(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name
        self.path = os.path.join(self.d, pm.FILE)

    def test_round_trip(self):
        with pm.opened(self.d, 1000) as s:
            pm.record(s, "AB123", "cam1", [1, 2, 3, 4], 1000)
        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["plates"]["AB123"]["count"], 1)
        self.assertEqual(os.stat(self.path).st_mode & 0o777, 0o600)
        with pm.opened(self.d, 2000) as s:
            pm.record(s, "AB123", "cam1", [1, 2, 3, 4], 2000)
        self.assertEqual(pm.load(self.d)["plates"]["AB123"]["count"], 2)
        self.assertEqual([n for n in os.listdir(self.d)], [pm.FILE])

    def test_unchanged_store_is_not_written(self):
        with pm.opened(self.d, 1000):
            pass
        self.assertFalse(os.path.exists(self.path))

    def test_unreadable_or_foreign_file_starts_again(self):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("{not json")
        with self.assertLogs("diykey.lpr", "WARNING"):
            self.assertEqual(pm.load(self.d), pm._empty())
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"version": 99, "plates": {}}, f)
        with self.assertLogs("diykey.lpr", "WARNING"):
            self.assertEqual(pm.load(self.d), pm._empty())

    def test_store_is_bounded_on_save(self):
        with mock_max(3), pm.opened(self.d, 10) as s:
            for i in range(6):
                pm.record(s, f"P{i}", "cam1", [1, 2, 3, 4], i)
        self.assertEqual(set(pm.load(self.d)["plates"]), {"P3", "P4", "P5"})


def mock_max(n):
    from unittest import mock
    return mock.patch.object(pm, "MAX_PLATES", n)



class Holds(unittest.TestCase):
    """Plates held until Protect accepts the result that carries them."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = tmp.name
        pm._holds.clear()
        self.addCleanup(pm._holds.clear)

    def test_accepted_plates_are_recorded(self):
        pm.hold("e1", "AB1234", "cam", [1, 1, 10, 10], 5)
        pm.settle(self.d, "e1", True, now_ms=5)
        self.assertEqual(pm.load(self.d)["plates"]["AB1234"]["count"], 1)
        self.assertFalse(pm.held("AB1234", "cam", [1, 1, 10, 10], 6))

    def test_refused_plates_are_dropped(self):
        pm.hold("e1", "AB1234", "cam", [1, 1, 10, 10], 5)
        pm.settle(self.d, "e1", False, now_ms=5)
        self.assertNotIn("AB1234", pm.load(self.d)["plates"])
        self.assertFalse(pm.held("AB1234", "cam", [1, 1, 10, 10], 6))

    def test_a_hold_covers_the_same_spot_only(self):
        pm.hold("e1", "AB1234", "cam", [100, 100, 400, 400], 0)
        self.assertTrue(pm.held("AB1234", "cam", [100, 100, 400, 400], 1))
        self.assertFalse(pm.held("AB1234", "cam", [600, 100, 300, 400], 1))
        self.assertFalse(pm.held("AB1234", "cam2", [100, 100, 400, 400], 1))
        self.assertFalse(pm.held("CD5678", "cam", [100, 100, 400, 400], 1))

    def test_settling_an_unknown_event_is_harmless(self):
        pm.settle(self.d, "nothing", True)
        self.assertEqual(os.listdir(self.d), [])

if __name__ == "__main__":
    unittest.main()
