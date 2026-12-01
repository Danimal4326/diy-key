# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for stage3_wss/rerank_server.py: Protect's rerank() contract against a stub model."""
import json
import math
import os
import re
import sys
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_ROOT, os.path.join(_ROOT, "stage3_wss")):
    if p not in sys.path:
        sys.path.insert(0, p)

import rerank_server  # noqa: E402

_DOCKER = os.path.join(os.path.dirname(_ROOT), "docker")


class _Server:
    def __init__(self, scorer):
        self.server = rerank_server.make_server(port=0, scorer=scorer)
        self.url = "http://127.0.0.1:%d" % self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class TestHttp(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def scorer(query, docs):
            self.calls.append((query, docs))
            if query == "boom":
                raise RuntimeError("model failed")
            return [float(len(d)) for d in docs]

        self.srv = _Server(scorer)
        self.addCleanup(self.srv.close)

    def _post(self, body, path="/rerank"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        # Exactly what Protect's rerank() sends (ensureHybridSearchObjects).
        req = urllib.request.Request(self.srv.url + path, data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read1(1048577))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_one_score_per_document_in_order(self):
        status, body = self._post({"query": "dog", "documents": ["a", "abc", "ab"]})
        self.assertEqual((status, body), (200, {"scores": [1.0, 3.0, 2.0]}))
        self.assertEqual(self.calls, [("dog", ["a", "abc", "ab"])])

    def test_no_documents(self):
        self.assertEqual(self._post({"query": "dog", "documents": []}), (200, {"scores": []}))

    def test_bad_requests_are_refused_without_scoring(self):
        for body in (b"not json", [1, 2], {"documents": ["a"]}, {"query": "q", "documents": "a"},
                     {"query": "q", "documents": ["a", None]},
                     {"query": "q", "documents": ["a"] * (rerank_server.MAX_DOCUMENTS + 1)}):
            status, reply = self._post(body)
            self.assertEqual(status, 400, body)
            self.assertNotIn("scores", reply)
        self.assertEqual(self.calls, [])

    def test_wrong_path_and_model_failure(self):
        self.assertEqual(self._post({"query": "q", "documents": ["a"]}, path="/x")[0], 404)
        with self.assertLogs("diykey.rerank", "WARNING"):
            status, reply = self._post({"query": "boom", "documents": ["a"]})
        # Protect reads any failure as NULL scores, and drops those rows.
        self.assertEqual(status, 500)
        self.assertNotIn("scores", reply)


class _StubModel:
    def __init__(self, logits):
        self.logits, self.items = np.asarray(logits, np.float32), None

    def run(self, items):
        self.items = items
        return self.logits, None


class TestScore(unittest.TestCase):
    def _score(self, logits, docs, env=None):
        stub = _StubModel(logits)
        with mock.patch.dict(os.environ, {"DIYKEY_RERANK_MODEL": "/m/other",
                                          "DIYKEY_RERANK_MIDPOINT": "",
                                          "DIYKEY_RERANK_TEMPERATURE": "", **(env or {})}), \
                mock.patch.object(rerank_server, "_load", return_value=stub):
            return rerank_server.score("dog", docs), stub

    def test_pairs_and_raw_logits_for_an_unknown_model(self):
        scores, stub = self._score([[2.5], [-7.0]], ["a dog", "a car"])
        self.assertEqual(stub.items, [("dog", "a dog"), ("dog", "a car")])
        self.assertEqual([round(s, 6) for s in scores], [2.5, -7.0])

    def test_non_finite_logit_becomes_null(self):
        scores, _ = self._score([[float("nan")], [1.0]], ["a", "b"])
        self.assertIsNone(scores[0])
        self.assertTrue(math.isfinite(scores[1]))

    def test_two_outputs_per_pair_is_refused(self):
        with self.assertRaises(RuntimeError):
            self._score([[0.1, 0.9]], ["a"])

    def test_no_model(self):
        self.assertEqual(rerank_server.score("q", []), [])
        with mock.patch.object(rerank_server, "_load", return_value=None):
            with self.assertRaises(RuntimeError):
                rerank_server.score("q", ["a"])

    def test_calibrated_onto_protects_scale(self):
        scores, _ = self._score([[-5.0], [-3.7]], ["a", "b"],
                                env={"DIYKEY_RERANK_MODEL": "/m/ms-marco-MiniLM-L6-v2/"})
        # The midpoint is sent as -1.05 (50 %); one temperature up is 0.32 more.
        self.assertAlmostEqual(scores[0], -1.05, places=5)
        self.assertAlmostEqual(scores[1], -1.05 + 0.32, places=5)


class TestCalibration(unittest.TestCase):
    def test_defaults_by_model_folder_name(self):
        env = {"DIYKEY_RERANK_MODEL": "/models/ms-marco-MiniLM-L6-v2"}
        self.assertEqual(rerank_server.calibration(env),
                         rerank_server.CALIBRATION["ms-marco-MiniLM-L6-v2"])
        self.assertEqual(rerank_server.calibration({"DIYKEY_RERANK_MODEL": "/m/x"}), (-1.05, 0.32))

    def test_settings_win_and_bad_values_are_ignored(self):
        env = {"DIYKEY_RERANK_MODEL": "/models/ms-marco-MiniLM-L6-v2",
               "DIYKEY_RERANK_MIDPOINT": "-2", "DIYKEY_RERANK_TEMPERATURE": "0.5"}
        self.assertEqual(rerank_server.calibration(env), (-2.0, 0.5))
        env.update(DIYKEY_RERANK_MIDPOINT="x", DIYKEY_RERANK_TEMPERATURE="0")
        with self.assertLogs("diykey.rerank", "WARNING"):
            self.assertEqual(rerank_server.calibration(env),
                             rerank_server.CALIBRATION["ms-marco-MiniLM-L6-v2"])

    def test_protect_reads_it_back(self):
        # rerankScoreToConfidence: sigmoid((score + 1.05) / 0.32).
        def confidence(score):
            return 1 / (1 + math.exp(-(score + 1.05) / 0.32))
        mid, temp = 3.0, 2.0
        for logit, want in ((3.0, 0.5), (5.0, 1 / (1 + math.exp(-1)))):
            self.assertAlmostEqual(confidence(rerank_server.to_protect(logit, mid, temp)), want)

    def test_every_calibrated_model_can_be_fetched(self):
        path = os.path.join(_DOCKER, "fetch-session-search.sh")
        if not os.path.isfile(path):
            self.skipTest("no docker/ beside diykey/")
        with open(path, encoding="utf-8") as f:
            offered = set(re.findall(r"^    ([\w.-]+)\) repo=", f.read(), re.M))
        self.assertTrue(set(rerank_server.CALIBRATION) <= offered, offered)


class TestSwitch(unittest.TestCase):
    def test_off_without_a_model(self):
        self.assertFalse(rerank_server.enabled({}))
        self.assertTrue(rerank_server.enabled({"DIYKEY_RERANK_MODEL": "/m/r"}))
        with mock.patch.dict(os.environ, {"DIYKEY_RERANK_MODEL": ""}), \
                mock.patch.object(rerank_server, "make_server") as make:
            self.assertIsNone(rerank_server.start())
        make.assert_not_called()

    def test_port_in_use_is_logged_not_fatal(self):
        with mock.patch.dict(os.environ, {"DIYKEY_RERANK_MODEL": "/m/r"}), \
                mock.patch.object(rerank_server, "make_server",
                                  side_effect=OSError(98, "Address in use")), \
                self.assertLogs("diykey.rerank", "WARNING"):
            self.assertIsNone(rerank_server.start())

    def test_listens_where_protect_calls(self):
        # rerank() POSTs to http://127.0.0.1:8123/rerank (ensureHybridSearchObjects).
        self.assertEqual((rerank_server.HOST, rerank_server.PORT, rerank_server.PATH),
                         ("127.0.0.1", 8123, "/rerank"))


if __name__ == "__main__":
    unittest.main()
