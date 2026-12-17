
# SPDX-License-Identifier: AGPL-3.0-or-later
"""deploy/constraints.txt pins every core dependency, at a version pyproject.toml allows."""
import os
import re
import tomllib
import unittest

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _numbers(version):
    return tuple(int(part) for part in version.split("."))


class ConstraintsTest(unittest.TestCase):
    def setUp(self):
        path = os.path.join(_REPO, "deploy", "constraints.txt")
        if not os.path.exists(path):
            self.skipTest("no deploy/constraints.txt beside diykey/")
        with open(path) as f:
            lines = [line.strip() for line in f if line.strip() and not line.startswith("#")]
        # name -> the oldest version the line allows
        self.pins = dict(re.match(r"([A-Za-z0-9_.-]+)(?:==|>=)([0-9.]+)", line).groups()
                         for line in lines)
        with open(os.path.join(_REPO, "pyproject.toml"), "rb") as f:
            self.dependencies = tomllib.load(f)["project"]["dependencies"]

    def test_every_core_dependency_is_pinned(self):
        for requirement in self.dependencies:
            name, specifiers = re.match(r"([A-Za-z0-9_.-]+)(.*)", requirement).groups()
            if specifiers.startswith("=="):
                continue
            self.assertIn(name, self.pins)
            pin = _numbers(self.pins[name])
            for operator, version in re.findall(r"(>=|<=|==|!=|>|<)([0-9][0-9.]*)", specifiers):
                bound = _numbers(version)
                if operator == ">=":
                    self.assertGreaterEqual(pin, bound, requirement)
                elif operator == ">":
                    self.assertGreater(pin, bound, requirement)
                elif operator == "<=":
                    self.assertLessEqual(pin, bound, requirement)
                elif operator == "<":
                    self.assertLess(pin, bound, requirement)
                elif operator == "==":
                    self.assertEqual(pin, bound, requirement)
                else:
                    self.assertNotEqual(pin, bound, requirement)


if __name__ == "__main__":
    unittest.main()
