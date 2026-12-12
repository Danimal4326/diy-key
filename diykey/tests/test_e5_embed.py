# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for ai/e5_embed.py and text_onnx.py with stub models (no weights needed)."""
import os
import re
import tempfile
import unittest
from unittest import mock

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

from diykey.ai import e5_embed
from diykey.ai import nl_search
from diykey.ai import text_onnx

_DOCKER = os.path.join(os.path.dirname(_ROOT), "tools", "fetch")


class _StubModel:
    """TextModel.run: token vectors whose padding rows would spoil an unmasked mean."""

    def __init__(self, dim=e5_embed.DIM):
        self.dim, self.calls = dim, []

    def run(self, items):
        self.calls.append(list(items))
        hidden = np.zeros((1, 3, self.dim), np.float32)
        hidden[0, 0, 0] = 1.0
        hidden[0, 1, 1] = 1.0
        hidden[0, 2, :] = 100.0  # padding
        return hidden, np.array([[1, 1, 0]])


class TestSettings(unittest.TestCase):
    def test_enabled_by_the_model_folder(self):
        self.assertFalse(e5_embed.enabled({}))
        self.assertFalse(e5_embed.enabled({"DIYKEY_E5_MODEL": "  "}))
        self.assertTrue(e5_embed.enabled({"DIYKEY_E5_MODEL": "/models/multilingual-e5-small"}))

    def test_legacy_switch_without_a_model_folder_warns(self):
        for env in ({"DIYKEY_E5": "1"}, {"DIYKEY_E5": "on", "DIYKEY_E5_MODEL": "/no/such/e5"}):
            with self.assertLogs("diykey.e5", "WARNING") as cm:
                problem = e5_embed.warn_legacy_switch(env)
            self.assertEqual(cm.output, ["WARNING:diykey.e5:" + problem])
            self.assertIn("DIYKEY_E5_MODEL", problem)
            self.assertIn("tools/fetch/fetch-session-search.sh multilingual-e5-small", problem)

    def test_legacy_switch_quiet_when_off_or_usable(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(folder))
        for name in ("model.onnx", "tokenizer.json"):
            open(os.path.join(folder, name), "w").close()
        for env in ({}, {"DIYKEY_E5": "0"}, {"DIYKEY_E5_MODEL": "/no/such/e5"},
                    {"DIYKEY_E5": "1", "DIYKEY_E5_MODEL": folder}):
            with self.assertNoLogs("diykey.e5", "WARNING"):
                self.assertIsNone(e5_embed.warn_legacy_switch(env), env)

    def test_requested_matches_protects_model_name(self):
        # encodeSessionSearchQuery sends exactly this name and compares before "@".
        self.assertTrue(e5_embed.requested("multilingual-e5-small"))
        self.assertTrue(e5_embed.requested("multilingual-e5-small@2"))
        for other in ("clip-ViT-L-14", "", None, "multilingual-e5-base", "e5"):
            self.assertFalse(e5_embed.requested(other), other)


class TestEmbed(unittest.TestCase):
    def _embed(self, fn, text, dim=e5_embed.DIM):
        stub = _StubModel(dim)
        with mock.patch.dict(os.environ, {"DIYKEY_E5_MODEL": "/m/e5"}), \
                mock.patch.object(e5_embed, "_load", return_value=stub):
            return fn(text), stub

    def test_query_and_passage_prefixes(self):
        _, stub = self._embed(e5_embed.query_embed, " a  dog\n")
        self.assertEqual(stub.calls, [["query: a dog"]])
        _, stub = self._embed(e5_embed.passage_embed, "A dog runs.")
        self.assertEqual(stub.calls, [["passage: A dog runs."]])

    def test_masked_mean_unit_length(self):
        vec, _ = self._embed(e5_embed.query_embed, "dog")
        self.assertEqual(len(vec), 384)
        self.assertAlmostEqual(vec[0], 2 ** -0.5, places=6)
        self.assertAlmostEqual(vec[1], 2 ** -0.5, places=6)
        self.assertEqual(vec[2:], [0.0] * 382)

    def test_wrong_dimension_or_empty_text_gives_none(self):
        self.assertIsNone(self._embed(e5_embed.query_embed, "dog", dim=768)[0])
        self.assertIsNone(self._embed(e5_embed.query_embed, "   ")[0])

    def test_off_or_unloadable_gives_none(self):
        with mock.patch.dict(os.environ, {"DIYKEY_E5_MODEL": ""}):
            self.assertIsNone(e5_embed.query_embed("dog"))
        with mock.patch.dict(os.environ, {"DIYKEY_E5_MODEL": "/no/such/folder"}), \
                mock.patch.object(e5_embed, "_model", None):
            with self.assertLogs("diykey.e5", "WARNING"):
                self.assertIsNone(e5_embed.query_embed("dog"))

    def test_parse_e5_reply_shape(self):
        # Protect's analyzeNaturalLanguageResponseSchema requires keyTags and txtEmbed.
        with mock.patch.object(nl_search.e5_embed, "query_embed", return_value=[0.0] * 384):
            reply = nl_search.parse_e5("dog")
        self.assertEqual(set(reply), {"keyTags", "objectTypes", "txtEmbed", "model", "dim"})
        self.assertEqual((reply["model"], reply["dim"]), ("multilingual-e5-small", 384))
        with mock.patch.object(nl_search.e5_embed, "query_embed", return_value=None):
            self.assertEqual(nl_search.parse_e5("dog")["txtEmbed"], [])


class TestTextOnnx(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.dir))

    def _touch(self, *parts):
        path = os.path.join(self.dir, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").close()
        return path

    def test_find_files_top_level_or_onnx_folder(self):
        tok = self._touch("tokenizer.json")
        onnx = self._touch("onnx", "model.onnx")
        self.assertEqual(text_onnx.find_files(self.dir), (onnx, tok))
        top = self._touch("model.onnx")
        self.assertEqual(text_onnx.find_files(self.dir), (top, tok))

    def test_find_files_refuses_incomplete_folders(self):
        with self.assertRaises(ValueError):
            text_onnx.find_files(os.path.join(self.dir, "missing"))
        self._touch("onnx", "model.onnx")
        with self.assertRaises(ValueError):  # no tokenizer.json
            text_onnx.find_files(self.dir)
        self._touch("tokenizer.json")
        self._touch("onnx", "model_O4.onnx")
        with self.assertRaises(ValueError):  # two models
            text_onnx.find_files(self.dir)

    def test_encode_pairs_and_padding(self):
        try:
            from tokenizers import Tokenizer, models, pre_tokenizers, processors
        except ImportError:
            self.skipTest("tokenizers not installed")
        vocab = {w: i for i, w in enumerate("[PAD] [CLS] [SEP] [UNK] a dog runs".split())}
        tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
            special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
        tok.save(os.path.join(self.dir, "tokenizer.json"))
        self._touch("model.onnx")
        with mock.patch.object(text_onnx.TextModel, "_ort",
                               lambda self, onnx: (lambda feed: feed["input_ids"], "stub")):
            model = text_onnx.TextModel(self.dir, pairs=True)
        model.inputs = ["input_ids", "attention_mask", "token_type_ids"]
        values = model.encode([("dog", "a dog runs"), ("a", "dog")])
        self.assertEqual(values["input_ids"].tolist(),
                         [[1, 5, 2, 4, 5, 6, 2], [1, 4, 2, 5, 2, 0, 0]])
        self.assertEqual(values["token_type_ids"].tolist()[0], [0, 0, 0, 1, 1, 1, 1])
        self.assertEqual(values["attention_mask"].tolist()[1], [1, 1, 1, 1, 1, 0, 0])
        out, mask = model.run(["a dog"])
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(mask.tolist(), [[1, 1, 1, 1]])

    def test_mean_pool_ignores_padding(self):
        hidden = np.array([[[1.0, 3.0], [3.0, 5.0], [50.0, 50.0]]], np.float32)
        self.assertEqual(text_onnx.mean_pool(hidden, np.array([[1, 1, 0]])).tolist(),
                         [[2.0, 4.0]])


class TestReload(unittest.TestCase):
    """A failed load is retried once the model files appear or change, not on every call."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.dir))
        self.loads = []

        def stub_model(path, device="", **kwargs):
            self.loads.append(path)
            onnx, _ = text_onnx.find_files(path)  # raises for an incomplete folder
            with open(onnx) as f:
                if f.read() != "model":
                    raise RuntimeError("truncated model")
            return mock.Mock(path=onnx, description="stub")

        for patch in (mock.patch.dict(os.environ, {"DIYKEY_E5_MODEL": self.dir}),
                      mock.patch.object(e5_embed, "_model", None),
                      mock.patch.object(e5_embed, "_model_key", None),
                      mock.patch.object(text_onnx, "TextModel", stub_model)):
            patch.start()
            self.addCleanup(patch.stop)

    def _write(self, name, data):
        with open(os.path.join(self.dir, name), "w") as f:
            f.write(data)

    def test_model_fetched_into_an_empty_folder(self):
        with self.assertLogs("diykey.e5", "WARNING"):
            self.assertIsNone(e5_embed._load())
        self.assertIsNone(e5_embed._load())
        self.assertEqual(len(self.loads), 1)
        self._write("model.onnx", "model")
        self._write("tokenizer.json", "{}")
        model = e5_embed._load()
        self.assertIsNotNone(model)
        self.assertIs(e5_embed._load(), model)
        self.assertEqual(len(self.loads), 2)

    def test_partial_model_retried_when_it_changes(self):
        self._write("model.onnx", "mod")
        self._write("tokenizer.json", "{}")
        with self.assertLogs("diykey.e5", "WARNING"):
            self.assertIsNone(e5_embed._load())
        self.assertIsNone(e5_embed._load())
        self._write("model.onnx", "model")
        self.assertIsNotNone(e5_embed._load())
        self.assertEqual(len(self.loads), 2)


class TestPins(unittest.TestCase):
    """The PostgreSQL image's tokenizer is the same file e5 runs with."""

    def setUp(self):
        if not os.path.isdir(_DOCKER):
            self.skipTest("no tools/fetch/ beside diykey/")

    def _read(self, *parts):
        with open(os.path.join(_DOCKER, *parts), encoding="utf-8") as f:
            return f.read()

    def test_postgres_tokenizer_matches_the_fetched_model(self):
        with open(os.path.join(os.path.dirname(_ROOT), "deploy", "postgres", "postgres-hybrid",
                               "Dockerfile"), encoding="utf-8") as f:
            dockerfile = f.read()
        sums = dict(reversed(line.split()) for line in
                    self._read("session-search", "multilingual-e5-small.sha256").splitlines())
        rev = re.search(r"multilingual-e5-small\) repo=\S+ rev=(\w+)",
                        self._read("fetch-session-search.sh")).group(1)
        self.assertIn(f"ARG E5_REVISION={rev}", dockerfile)
        self.assertIn(f"ARG E5_TOKENIZER_SHA256={sums['tokenizer.json']}", dockerfile)
        # Protect reads it from this path on the server (ensureHybridSearchObjects).
        self.assertIn("/usr/local/lib/e5-small/tokenizer.json", dockerfile)


if __name__ == "__main__":
    unittest.main()
