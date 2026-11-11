# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""The nl-search socket and its replies (protocol/ucp4/nl_search_socket.py)."""
import os
import time
import unittest
from unittest import mock


from diykey.ai import e5_embed
from diykey.ai import nl_search
from diykey.protocol.ucp4 import nl_search_socket
from diykey.protocol.ucp4 import state as ucp4_state
from diykey.protocol.ucp4 import wire
import requests
from diykey.core import config

# The service environment must not leak into tests; each test sets what it needs.
for _key in [k for k in os.environ if k.startswith("DIYKEY_")]:
    os.environ.pop(_key, None)


class TestNlSearchLoop(unittest.TestCase):
    """The loop hands its console host to the reply, which IMAGE_SEARCH needs for imgUri."""

    def test_reply_gets_the_console_host(self):
        frame = wire.pack_message({"action": "IMAGE_SEARCH", "id": "r1", "type": "request"},
                                         {"imgUri": "/internal/image/i1"})
        ws = mock.MagicMock()
        ws.__enter__.return_value = ws
        ws.__iter__.return_value = iter([frame])
        seen = {}

        def reply(head, body, device_info):
            seen.update(device_info)
            return {"imgEmbed": [0.0] * 768}

        class Stop(BaseException):
            pass

        with mock.patch.object(ucp4_state, "_console_host", return_value="192.0.2.1"), \
                mock.patch.object(config, "is_adopted", return_value=True), \
                mock.patch.object(nl_search_socket, "connect", return_value=ws), \
                mock.patch.object(ucp4_state, "build_ssl_context"), \
                mock.patch.object(nl_search_socket, "_nl_search_reply", side_effect=reply), \
                mock.patch.object(time, "sleep", side_effect=Stop):
            with self.assertRaises(Stop):
                nl_search_socket._nl_search_loop("192.0.2.1:7442", {"mac_nosep": "fcecda000001"})
        self.assertEqual(seen.get("console_host"), "192.0.2.1")
        ws.send.assert_called_once()

    def test_ping_timeout_rides_out_a_slow_console(self):
        # websockets' default 20 s dropped the socket while a swapping console was slow.
        ws = mock.MagicMock()
        ws.__enter__.return_value = ws
        ws.__iter__.return_value = iter([])

        class Stop(BaseException):
            pass

        with mock.patch.object(ucp4_state, "_console_host", return_value="192.0.2.1"), \
                mock.patch.object(config, "is_adopted", return_value=True), \
                mock.patch.object(nl_search_socket, "connect", return_value=ws) as connect, \
                mock.patch.object(ucp4_state, "build_ssl_context"), \
                mock.patch.object(time, "sleep", side_effect=Stop):
            with self.assertRaises(Stop):
                nl_search_socket._nl_search_loop("192.0.2.1:7442", {"mac_nosep": "fcecda000001"})
        self.assertEqual(connect.call_args.kwargs["ping_timeout"], nl_search_socket.NL_PING_TIMEOUT_S)
        self.assertEqual(nl_search_socket.NL_PING_TIMEOUT_S, 60)


class TestNlSearchReply(unittest.TestCase):
    def test_nl_parse_e5_versioned_model_unavailable_sends_empty_vector(self):
        with mock.patch.dict(os.environ, {"DIYKEY_E5_MODEL": "/m/e5"}), \
                mock.patch.object(nl_search, "parse") as clip_parse, \
                mock.patch.object(e5_embed, "query_embed",
                                  mock.Mock(return_value=None)):
            reply = nl_search_socket._nl_search_reply(
                {"action": "NL_PARSE"},
                {"querySentence": "bird", "model": "multilingual-e5-small@1"}, {})
        self.assertEqual((reply["model"], reply["txtEmbed"]), ("multilingual-e5-small", []))
        clip_parse.assert_not_called()

    def test_image_search_absolutises_img_uri(self):
        resp = mock.Mock(status_code=200, content=b"")
        device = {"mac_nosep": "fec", "console_host": "192.0.2.5"}
        with mock.patch.object(requests, "get", return_value=resp) as get, \
                mock.patch.object(nl_search, "image_search",
                                  return_value={"imgEmbed": []}), \
                mock.patch("cv2.imdecode", return_value=None):
            reply = nl_search_socket._nl_search_reply(
                {"action": "IMAGE_SEARCH"}, {"imgUri": "/internal/image/i1"}, device)
        self.assertEqual(reply, {"imgEmbed": []})
        self.assertEqual(get.call_args.args[0],
                         "https://192.0.2.5:7444/internal/image/i1")

    def test_nl_parse_failure_keeps_required_fields(self):
        # Protect 7.3.74's schema requires keyTags and txtEmbed even when the parse fails.
        with mock.patch.object(nl_search, "parse", side_effect=RuntimeError("boom")):
            reply = nl_search_socket._nl_search_reply(
                {"action": "NL_PARSE"}, {"querySentence": "red car"}, {})
        self.assertEqual(reply["keyTags"], [])
        self.assertIsInstance(reply["txtEmbed"], list)
        self.assertEqual(reply["model"], "clip-ViT-L-14")

    def test_nl_parse_failure_still_sends_the_clip_embedding(self):
        # A cached or alarm-rule copy of the failure reply should still match by vector.
        vec = [0.5] * 768
        with mock.patch.object(nl_search, "parse", side_effect=RuntimeError("boom")), \
                mock.patch.object(nl_search.clip_embed, "text_embed",
                                  return_value=vec) as embed:
            reply = nl_search_socket._nl_search_reply(
                {"action": "NL_PARSE"}, {"querySentence": "Red  Car"}, {})
        self.assertEqual(reply["txtEmbed"], vec)
        embed.assert_called_once_with("red car")

    def test_session_search_parse_gets_the_e5_vector(self):
        # encodeSessionSearchQuery: model must match and txtEmbed must be 384 long.
        vec = [0.1] * 384
        with mock.patch.dict(os.environ, {"DIYKEY_E5_MODEL": "/m/e5"}), \
                mock.patch.object(nl_search.e5_embed, "query_embed",
                                  return_value=vec) as embed, \
                mock.patch.object(nl_search, "parse") as clip_parse:
            reply = nl_search_socket._nl_search_reply(
                {"action": "NL_PARSE"},
                {"querySentence": "a man with a dog", "model": "multilingual-e5-small"}, {})
        self.assertEqual(reply, {"keyTags": [], "objectTypes": [], "txtEmbed": vec,
                                 "model": "multilingual-e5-small", "dim": 384})
        embed.assert_called_once_with("a man with a dog")
        clip_parse.assert_not_called()

    def test_session_search_parse_without_e5_is_unchanged(self):
        # Protect then logs the model mismatch and returns no sessions, as before.
        with mock.patch.dict(os.environ, {"DIYKEY_E5_MODEL": ""}), \
                mock.patch.object(nl_search, "parse",
                                  return_value={"keyTags": [], "txtEmbed": [],
                                                "model": "clip-ViT-L-14"}) as clip_parse:
            reply = nl_search_socket._nl_search_reply(
                {"action": "NL_PARSE"},
                {"querySentence": "dog", "model": "multilingual-e5-small"}, {})
        self.assertEqual(reply["model"], "clip-ViT-L-14")
        clip_parse.assert_called_once_with("dog")

    def test_find_anything_parse_stays_on_clip_with_e5_on(self):
        with mock.patch.dict(os.environ, {"DIYKEY_E5_MODEL": "/m/e5"}), \
                mock.patch.object(nl_search.e5_embed, "query_embed") as embed, \
                mock.patch.object(nl_search, "parse",
                                  return_value={"keyTags": [], "txtEmbed": [],
                                                "model": "clip-ViT-L-14"}) as clip_parse:
            for model in ("clip-ViT-L-14", None):
                nl_search_socket._nl_search_reply({"action": "NL_PARSE"},
                                             {"querySentence": "dog", "model": model}, {})
        self.assertEqual(clip_parse.call_count, 2)
        embed.assert_not_called()

    def test_session_search_parse_failure_reads_as_no_vector(self):
        with mock.patch.dict(os.environ, {"DIYKEY_E5_MODEL": "/m/e5"}), \
                mock.patch.object(nl_search.e5_embed, "query_embed",
                                  side_effect=RuntimeError("bad model")):
            reply = nl_search_socket._nl_search_reply(
                {"action": "NL_PARSE"},
                {"querySentence": "dog", "model": "multilingual-e5-small"}, {})
        self.assertEqual((reply["model"], reply["txtEmbed"], reply["keyTags"]),
                         ("multilingual-e5-small", [], []))

    def test_nl_parse_failure_survives_a_clip_failure(self):
        with mock.patch.object(nl_search, "parse", side_effect=RuntimeError("boom")), \
                mock.patch.object(nl_search.clip_embed, "text_embed",
                                  side_effect=RuntimeError("no gpu")):
            reply = nl_search_socket._nl_search_reply(
                {"action": "NL_PARSE"}, {"querySentence": "car"}, {})
        self.assertEqual(reply["txtEmbed"], [])


if __name__ == "__main__":
    unittest.main()
