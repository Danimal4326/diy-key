# SPDX-License-Identifier: AGPL-3.0-or-later
"""ram_tagger.describe_labels: deep-mode describe labels must be key:value, or Protect's
sanitizeSessionLabels drops them."""
import os
import sys
import unittest
import unittest.mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "stage3_wss"))
sys.path.insert(0, os.path.dirname(__file__))
import ram_tagger  # noqa: E402
from protect_labels import convert_ram_tags_to_labels  # noqa: E402


class DescribeLabelsTest(unittest.TestCase):
    def test_person_matches_protect_converter(self):
        tags = ["man", "red shirt", "blue pant", "glass", "backpack", "hat", "woman", "person"]
        self.assertEqual(sorted(ram_tagger.describe_labels(tags, {"person"})),
                         sorted(set(convert_ram_tags_to_labels("person", tags))))

    def test_vehicle_matches_protect_converter(self):
        tags = ["white sedan", "truck", "car"]
        self.assertEqual(sorted(ram_tagger.describe_labels(tags, {"vehicle"})),
                         sorted(set(convert_ram_tags_to_labels("vehicle", tags))))

    def test_every_label_is_key_value(self):
        labels = ram_tagger.describe_labels(["man", "night", "driveway", "black coat"],
                                            {"person"})
        self.assertTrue(labels)
        self.assertTrue(all(":" in x and not x.endswith(":") for x in labels))
        self.assertNotIn("night", labels)

    def test_vehicle_and_species_need_their_family(self):
        self.assertEqual(ram_tagger.describe_labels(["van", "dog"], {"person"}), [])
        self.assertEqual(ram_tagger.describe_labels(["dog", "raccoon"], {"animal"}),
                         ["species:dog", "species:raccoon"])

    def test_bicycle_and_grey(self):
        self.assertEqual(ram_tagger.describe_labels(["grey bicycle"], {"vehicle"}),
                         ["vehicleType:bike", "color:gray"])

    def test_package_needs_a_person(self):
        self.assertEqual(ram_tagger.describe_labels(["man", "cardboard box", "package"],
                                                    {"person"}),
                         ["gender:male", "carrying:package"])
        self.assertEqual(ram_tagger.describe_labels(["package"], set()), [])

    def test_no_duplicates(self):
        self.assertEqual(ram_tagger.describe_labels(["man", "boy"], {"person"}),
                         ["gender:male"])


def _vehicle(*tags):
    return [{"tags": [{"tag": t, "confScore": 0.8} for t in tags] +
             [{"tag": "vehicle", "confScore": 0.9}]}]


class FakeDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, img):
        return self.boxes


class DescribeColourTest(unittest.TestCase):
    """color:<c> for Protect's session-search colour filter, from the vehicle's own crop."""

    def test_vehicle_crop_colour(self):
        self.assertEqual(ram_tagger.describe_labels(["car", "sedan"], {"vehicle"},
                                                    _vehicle("white")),
                         ["vehicleType:car", "color:white"])

    def test_frame_colour_alone_gives_none(self):
        tags = ["white", "car", "white sedan"]
        self.assertEqual(ram_tagger.describe_labels(tags, {"vehicle"}, _vehicle()),
                         ["vehicleType:car"])
        self.assertEqual(ram_tagger.describe_labels(tags, {"vehicle"}, []),
                         ["vehicleType:car"])

    def test_crop_colour_wins_over_frame(self):
        self.assertEqual(ram_tagger.describe_labels(["white sedan"], {"vehicle"},
                                                    _vehicle("red")),
                         ["vehicleType:car", "color:red"])

    def test_protect_colour_names(self):
        for ours, protect in (("grey", "gray"), ("gray", "gray"), ("silver", "gray"),
                              ("beige", "brown"), ("gold", "yellow"), ("white", "white")):
            self.assertEqual(ram_tagger.describe_labels([], {"vehicle"}, _vehicle(ours)),
                             [f"color:{protect}"], ours)
        self.assertEqual(ram_tagger.describe_labels([], {"vehicle"}, _vehicle("grey van")),
                         ["color:gray"])
        self.assertIsNone(ram_tagger.session_colour("teal"))

    def test_person_only_unchanged(self):
        tags = ["man", "red shirt", "grey pant", "backpack", "white"]
        self.assertEqual(ram_tagger.describe_labels(tags, {"person"}, []),
                         ram_tagger.describe_labels(tags, {"person"}))
        self.assertNotIn("color:white", ram_tagger.describe_labels(tags, {"person"}, []))

    _EVERY_FAMILY = ["man", "red shirt", "blue pant", "glass", "package", "white sedan", "dog"]

    def test_every_namespace_has_a_family(self):
        labels = ram_tagger.describe_labels(self._EVERY_FAMILY, {"person", "vehicle", "animal"})
        for label in labels:
            self.assertIn(label.partition(":")[0], ram_tagger.DESCRIBE_LABEL_FAMILY, label)

    def test_main_family_labels(self):
        labels = ram_tagger.describe_labels(self._EVERY_FAMILY, {"person", "vehicle", "animal"})
        self.assertEqual(ram_tagger.main_family_labels(labels, "vehicle"),
                         ["vehicleType:car", "color:white"])
        person = ["gender:male", "upperClothingColor:red", "clothingType:shirt",
                  "lowerClothingColor:blue", "clothingType:pant", "accessory:glasses",
                  "carrying:package"]
        self.assertEqual(ram_tagger.main_family_labels(labels, "person"), person)
        self.assertEqual(ram_tagger.main_family_labels(labels, "face"), person)
        self.assertEqual(ram_tagger.main_family_labels(labels, "animal"), ["species:dog"])
        self.assertEqual(ram_tagger.main_family_labels(labels, None), labels)


@unittest.mock.patch.dict(os.environ, {"DIYKEY_CLIP": "0"})
class VehicleCropObjectsTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((200, 400, 3), np.uint8)
        self.frame[:] = (40, 160, 40)  # green background, so the frame is not IR
        self.frame[50:150, 200:360] = 245  # white car

    def test_white_car(self):
        tagger = FakeDetector([("person", 0.9, (10, 10, 30, 80)),
                               ("car", 0.8, (200, 50, 160, 100))])
        objects = ram_tagger.vehicle_crop_objects(tagger, self.frame)
        self.assertEqual(ram_tagger.object_colour(objects), "white")
        self.assertEqual(ram_tagger.describe_labels(["car", "sedan"], {"vehicle"}, objects),
                         ["vehicleType:car", "color:white"])

    def test_largest_vehicle(self):
        self.frame[10:30, 10:40] = (0, 0, 200)  # small red car
        tagger = FakeDetector([("car", 0.9, (10, 10, 30, 20)),
                               ("car", 0.6, (200, 50, 160, 100))])
        objects = ram_tagger.vehicle_crop_objects(tagger, self.frame)
        self.assertEqual(ram_tagger.object_colour(objects), "white")

    def test_request_box_wins_over_the_largest(self):
        self.frame[10:30, 10:40] = (0, 0, 200)  # small red car: the request's vehicle
        tagger = FakeDetector([("car", 0.6, (200, 50, 160, 100))])
        objects = ram_tagger.vehicle_crop_objects(tagger, self.frame, box=(10, 10, 30, 20))
        self.assertEqual(ram_tagger.object_colour(objects), "red")

    def test_no_vehicle(self):
        tagger = FakeDetector([("person", 0.9, (10, 10, 30, 80)),
                               ("boat", 0.9, (200, 50, 160, 100))])
        self.assertEqual(ram_tagger.vehicle_crop_objects(tagger, self.frame), [])

    def test_ir_frame_has_no_colour(self):
        tagger = FakeDetector([("car", 0.8, (200, 50, 160, 100))])
        grey = np.full((200, 400, 3), 90, np.uint8)
        grey[50:150, 200:360] = 200
        objects = ram_tagger.vehicle_crop_objects(tagger, grey)
        self.assertEqual(len(objects), 1)
        self.assertIsNone(ram_tagger.object_colour(objects))
        self.assertEqual(ram_tagger.describe_labels(["white sedan"], {"vehicle"}, objects),
                         ["vehicleType:car"])


if __name__ == "__main__":
    unittest.main()
