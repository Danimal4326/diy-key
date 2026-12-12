# SPDX-License-Identifier: AGPL-3.0-or-later
"""The import rules in docs/reference/spec.md hold for the code (tools/check_imports.py)."""
import importlib.util
import os
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHECKER = os.path.join(REPO, "tools", "check_imports.py")


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_imports", CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(os.path.exists(CHECKER), "tools/ is not in this tree")
class TestImportRules(unittest.TestCase):
    def setUp(self):
        self.checker = _load_checker()

    def test_the_package_follows_the_rules(self):
        problems, _known, counts = self.checker.check(REPO)
        self.assertEqual(problems, [])
        self.assertGreater(counts["imports"], 100)

    def _tree(self, files):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for rel, text in {"diykey/__init__.py": "", **files}.items():
            path = os.path.join(tmp.name, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        return tmp.name

    def test_reports_a_forbidden_import_and_where_it_is(self):
        repo = self._tree({
            "diykey/ai/__init__.py": "",
            "diykey/ai/model.py": "def f():\n    from diykey.webui import server\n",
            "diykey/webui/__init__.py": "",
            "diykey/webui/server.py": "",
        })
        problems, _known, _counts = self.checker.check(repo, known_cycles={})
        self.assertEqual(len(problems), 1)
        self.assertIn("diykey/ai/model.py:2", problems[0])
        self.assertIn("in a function", problems[0])

    def test_handlers_may_import_only_some_of_ucp4(self):
        repo = self._tree({
            "diykey/ai/__init__.py": "",
            "diykey/ai/handlers/__init__.py": "",
            "diykey/ai/handlers/task.py": "from diykey.protocol.ucp4 import state, actions\n",
            "diykey/protocol/__init__.py": "",
            "diykey/protocol/ucp4/__init__.py": "",
            "diykey/protocol/ucp4/state.py": "",
            "diykey/protocol/ucp4/actions.py": "",
        })
        problems, _known, _counts = self.checker.check(repo, known_cycles={})
        self.assertEqual(len(problems), 1)
        self.assertIn("imports diykey.protocol.ucp4.actions", problems[0])

    def test_reports_cycles_and_says_how_they_close(self):
        repo = self._tree({
            "diykey/host/__init__.py": "",
            "diykey/host/a.py": "from diykey.host import b\n",
            "diykey/host/b.py": "from diykey.host import a\n",
            "diykey/host/c.py": "from diykey.host import d\n",
            "diykey/host/d.py": "def f():\n    from diykey.host import c\n",
        })
        problems, _known, _counts = self.checker.check(repo, known_cycles={})
        cycles = sorted(p for p in problems if p.startswith("cycle"))
        self.assertEqual(cycles, [
            "cycle (closed by an import in a function): diykey.host.c, diykey.host.d",
            "cycle (module level): diykey.host.a, diykey.host.b",
        ])

    def test_a_listed_cycle_that_is_gone_is_reported(self):
        repo = self._tree({"diykey/host/__init__.py": "", "diykey/host/a.py": ""})
        listed = {frozenset({"diykey.host", "diykey.host.a"}): "module level"}
        problems, _known, _counts = self.checker.check(repo, known_cycles=listed)
        self.assertEqual(len(problems), 1)
        self.assertIn("listed cycle not found", problems[0])


if __name__ == "__main__":
    unittest.main()
