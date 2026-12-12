# SPDX-License-Identifier: AGPL-3.0-or-later
"""AI services for summaries: who may see which camera, the three request formats against a
stand-in server, the hand-over to the local model, and Sign in with ChatGPT."""
import base64
import json
import os
import stat
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock
from urllib import parse as urlparse

import numpy as np


from diykey.ai.cloud import chatgpt_auth
from diykey.ai.cloud import consent
from diykey.ai.cloud import vision
from diykey.ai import vlm_describe

try:
    import anthropic  # noqa: F401
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

FRAME = np.full((720, 1280, 3), 90, np.uint8)


class Server:
    """Answers every request from `reply(path, body, headers)` and records what came."""

    def __init__(self, test):
        self.seen, self.reply = [], lambda path, body, headers: (200, {})
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _do(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                try:
                    body = json.loads(raw)
                except ValueError:
                    body = {k: v[0] for k, v in urlparse.parse_qs(raw.decode()).items()}
                outer.seen.append((self.path, body, dict(self.headers)))
                status, out, *extra = outer.reply(self.path, body, self.headers)
                data = out if isinstance(out, bytes) else json.dumps(out).encode()
                self.send_response(status)
                for k, v in (extra[0] if extra else {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            do_GET = do_POST = _do

            def log_message(self, *a):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        test.addCleanup(self.http.server_close)
        test.addCleanup(self.http.shutdown)


class CloudCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = tmp.name
        self.server = Server(self)
        for target, name, value in (
                (vision, "STATE_DIR", self.d), (vision, "CLAUDE_URL", self.server.url),
                (vision, "OPENAI_URL", self.server.url + "/v1"),
                (vision, "_pause", {"until": 0.0, "key": None}),
                (vision, "_no_effort", set())):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)

    def allow(self, service, *cameras, **fields):
        consent.update(self.d, {"service": service, service: {
            "api_key": "k-secret", "cameras": list(cameras), **fields}})

    def ask(self, camera="cam1", seconds=5):
        return vision.ask(FRAME, "SYS", "PROMPT", camera, seconds)


class PermissionTest(CloudCase):
    def test_nothing_leaves_without_permission(self):
        self.assertIsNone(self.ask())
        consent.update(self.d, {"service": "other", "other": {
            "url": self.server.url, "model": "m"}})
        for camera in ("cam1", "", None):
            self.assertIsNone(self.ask(camera))
        self.allow("other", "cam2", model="m")
        self.assertIsNone(self.ask("cam1"))
        self.assertEqual(self.server.seen, [])

    def test_permission_stays_with_one_service(self):
        self.allow("claude", "cam1")
        consent.update(self.d, {"service": "chatgpt"})
        self.assertEqual(vision.ready("cam1"), "")
        consent.update(self.d, {"service": "claude"})
        self.assertEqual(vision.ready("cam1"), "claude")

    def test_a_new_address_starts_without_cameras_or_key(self):
        self.allow("other", "cam1", url="https://a.example/v1", model="m")
        consent.update(self.d, {"other": {"url": "https://b.example/v1"}})
        row = consent.load(self.d)["other"]
        self.assertEqual((row["cameras"], row["api_key"]), ([], ""))

    def test_damaged_file_allows_nothing(self):
        self.allow("claude", "cam1")
        path = os.path.join(self.d, consent.FILE_NAME)
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        for text in ("{", "[]", '{"service": "claude", "claude": {"cameras": "cam1"}}'):
            with open(path, "w") as f:
                f.write(text)
            self.assertEqual(vision.ready("cam1"), "", text)

    def test_addresses(self):
        for url, want in (("https://x.example", "https://x.example/v1/chat/completions"),
                          ("https://x.example/v1beta/openai/",
                           "https://x.example/v1beta/openai/chat/completions"),
                          ("http://192.168.1.5:11434/v1/chat/completions",
                           "http://192.168.1.5:11434/v1/chat/completions")):
            self.assertEqual(consent.chat_url(url), want)
        for url in ("http://x.example/v1", "ftp://x", "x.example", "https://u:p@x.example", ""):
            with self.assertRaises(ValueError, msg=url):
                consent.chat_url(url)

    def test_addresses_carry_no_credentials(self):
        for url in ("https://:secret@x.example/v1", "https://u@x.example/v1", "https://@x.example/v1",
                    "https://x.example/v1?key=abc", "https://x.example/v1?api_key=abc",
                    "https://x.example/v1?access_token=abc", "https://x.example/v1?a=1&Password=p",
                    "https://x.example/v1?sig=abc"):
            with self.assertRaises(ValueError, msg=url):
                consent.chat_url(url)
        self.assertEqual(consent.chat_url("https://x.example/v1?api-version=2024-06-01"),
                         "https://x.example/v1/chat/completions?api-version=2024-06-01")

    def test_public_view_drops_the_query(self):
        consent.update(self.d, {"other": {"url": "https://x.example/v1?api-version=2024-06-01",
                                          "api_key": "k-other", "cameras": ["cam1"]}})
        view = consent.public(consent.load(self.d))
        self.assertEqual(view["other"]["url"], "https://x.example/v1")
        # Sent back as shown, it is the same address: key and cameras stay.
        consent.update(self.d, {"other": {"url": view["other"]["url"], "model": "m"}})
        row = consent.load(self.d)["other"]
        self.assertEqual(row["url"], "https://x.example/v1?api-version=2024-06-01")
        self.assertEqual((row["api_key"], row["cameras"]), ("k-other", ["cam1"]))

    def test_bad_changes_are_refused_whole(self):
        for change in ({"service": "x"}, {"daily_max": 0}, {"daily_max": True}, {"nope": 1},
                       {"claude": {"cameras": ["../x"]}}, {"claude": {"url": "https://x"}},
                       {"claude": {"api_key": "a\nb"}}, []):
            with self.assertRaises(ValueError, msg=change):
                consent.update(self.d, change)
        self.assertEqual(os.listdir(self.d), [])

    def test_public_view_has_no_key(self):
        self.allow("claude", "cam1")
        view = consent.public(consent.load(self.d))
        self.assertNotIn("k-secret", json.dumps(view))
        self.assertTrue(view["claude"]["key_set"])


def _sse(*events):
    return b"".join(b"event: x\ndata: " + json.dumps(e).encode() + b"\n\n" for e in events)


class ServiceTest(CloudCase):
    @unittest.skipUnless(HAS_ANTHROPIC, "anthropic is not installed")
    def test_claude(self):
        self.allow("claude", "cam1")
        answer = {"id": "m", "type": "message", "role": "assistant", "model": "x",
                  "stop_reason": "end_turn", "stop_sequence": None,
                  "content": [{"type": "thinking", "thinking": "", "signature": "s"},
                              {"type": "text", "text": "A person at the door."}],
                  "usage": {"input_tokens": 1, "output_tokens": 1}}
        self.server.reply = lambda *a: (200, answer)
        self.assertEqual(self.ask(), "A person at the door.")
        path, body, headers = self.server.seen[0]
        self.assertEqual((path, body["model"], body["system"]),
                         ("/v1/messages", "claude-opus-5-5", "SYS"))
        self.assertEqual(headers["Authorization"], "Bearer k-secret")
        self.assertNotIn("temperature", body)
        image = body["messages"][0]["content"][0]["source"]
        self.assertEqual(image["media_type"], "image/jpeg")
        import cv2
        jpeg = np.frombuffer(base64.b64decode(image["data"]), np.uint8)
        self.assertEqual(cv2.imdecode(jpeg, 1).shape, (576, 1024, 3))
        self.server.reply = lambda *a: (200, dict(answer, stop_reason="refusal", content=[]))
        self.assertIsNone(self.ask())
        self.assertIn("declined", vision.status(self.d)["last_error"])

    @unittest.skipUnless(HAS_ANTHROPIC, "anthropic is not installed")
    def test_claude_model_without_effort(self):
        self.allow("claude", "cam1", model="claude-haiku-4-5")

        def reply(path, body, headers):
            if "output_config" in body:
                return 400, {"type": "error", "error": {
                    "type": "invalid_request_error", "message": "effort is not supported"}}
            return 200, {"id": "m", "type": "message", "role": "assistant", "model": "x",
                         "stop_reason": "end_turn", "content": [{"type": "text", "text": "ok"}],
                         "usage": {"input_tokens": 1, "output_tokens": 1}}
        self.server.reply = reply
        self.assertEqual([self.ask(), self.ask()], ["ok", "ok"])
        self.assertEqual(len(self.server.seen), 3)

    def test_chatgpt_with_a_key(self):
        self.allow("chatgpt", "cam1")
        self.server.reply = lambda *a: (200, _sse(
            {"type": "response.created"}, {"type": "response.output_text.delta", "delta": "A "},
            {"type": "response.output_text.delta", "delta": "dog."},
            {"type": "response.completed"}))
        self.assertEqual(self.ask(), "A dog.")
        path, body, headers = self.server.seen[0]
        self.assertEqual((path, body["store"], body["stream"], headers["Authorization"]),
                         ("/v1/responses", False, True, "Bearer k-secret"))
        self.assertEqual(set(body), {"model", "instructions", "input", "store", "stream"})
        self.server.reply = lambda *a: (200, _sse(
            {"type": "response.output_text.delta", "delta": "half"}, {
                "type": "response.failed", "response": {"error": {
                    "code": "subscription_sharing_usage_limit_exceeded"}}}))
        self.assertIsNone(self.ask())
        self.assertIn("limit", vision.status(self.d)["last_error"])

    def test_chatgpt_cut_off_is_no_answer(self):
        self.allow("chatgpt", "cam1")
        self.server.reply = lambda *a: (200, _sse(
            {"type": "response.output_text.delta", "delta": "half an ans"}))
        self.assertIsNone(self.ask())

    def test_other(self):
        self.allow("other", "cam1", url=self.server.url, model="m1")

        def reply(path, body, headers):
            if "max_tokens" in body:
                return 400, {"error": {"message": "Unsupported parameter: 'max_tokens'"}}
            return 200, {"choices": [{"message": {"content": " A van. "}}]}
        self.server.reply = reply
        self.assertEqual(self.ask(), "A van.")
        body = self.server.seen[-1][1]
        self.assertEqual(set(body), {"model", "messages", "max_completion_tokens"})

    def test_redirects_are_not_followed(self):
        other = Server(self)
        self.allow("other", "cam1", url=self.server.url, model="m1")
        self.server.reply = lambda *a: (307, {}, {"Location": other.url})
        self.assertIsNone(self.ask())
        self.assertEqual(other.seen, [])

    def test_failures_pause_the_service_until_settings_change(self):
        self.allow("other", "cam1", url=self.server.url, model="m1")
        for status in (401, 429, 503):
            vision._pause.update(until=0.0)
            self.server.seen.clear()
            self.server.reply = lambda *a, s=status: (s, {})
            self.assertEqual([self.ask(), self.ask()], [None, None])
            self.assertEqual(len(self.server.seen), 1, status)
        self.server.reply = lambda *a: (200, {"choices": [{"message": {"content": "ok"}}]})
        consent.update(self.d, {"other": {"api_key": "new"}})
        self.assertEqual(self.ask(), "ok")

    def test_daily_limit(self):
        self.allow("other", "cam1", url=self.server.url, model="m1")
        consent.update(self.d, {"daily_max": 2})
        self.server.reply = lambda *a: (200, {"choices": [{"message": {"content": "ok"}}]})
        self.assertEqual([self.ask(), self.ask(), self.ask()], ["ok", "ok", None])
        self.assertEqual(len(self.server.seen), 2)
        with mock.patch.object(vision, "_today", return_value="2999-01-01"):
            self.assertEqual(self.ask(), "ok")

    def test_models(self):
        self.allow("chatgpt", "cam1")
        self.server.reply = lambda *a: (200, {"data": [
            {"id": "gpt-6-sol", "created": 3}, {"id": "gpt-6-luna", "created": 2},
            {"id": "gpt-4o-audio-preview", "created": 1}, {"id": "whisper-1"}]})
        self.assertEqual([m["id"] for m in vision.models(self.d, "chatgpt")],
                         ["gpt-6-luna", "gpt-6-sol"])
        self.allow("other", url=self.server.url + "/api/v1", model="m")
        vision.models(self.d, "other")
        self.assertEqual(self.server.seen[-1][0], "/api/v1/models")


class HandOverTest(CloudCase):
    def setUp(self):
        super().setUp()
        self.allow("other", "cam1", url=self.server.url, model="m1")
        self.local = mock.Mock(return_value="Local words.")
        for p in (mock.patch.dict(os.environ, {"DIYKEY_VLM": "openai", "DIYKEY_VLM_MODEL": "q"}),
                  mock.patch.object(vlm_describe, "_get_backend", return_value=self.local)):
            p.start()
            self.addCleanup(p.stop)

    def test_service_first_then_local(self):
        self.server.reply = lambda *a: (200, {"choices": [{"message": {"content": "Cloud."}}]})
        self.assertEqual(vlm_describe.describe(FRAME, camera="cam1"), "Cloud.")
        self.local.assert_not_called()
        self.assertEqual(vlm_describe.describe(FRAME, camera="cam2"), "Local words.")
        self.assertEqual(vlm_describe.describe(FRAME), "Local words.")
        self.assertEqual(len(self.server.seen), 1)

    def test_local_answers_in_the_time_left(self):
        def slow(*a):
            time.sleep(1.2)
            return 500, {}
        self.server.reply = slow
        self.assertEqual(vlm_describe.describe(FRAME, camera="cam1", timeout=8), "Local words.")
        self.assertLess(self.local.call_args.kwargs["timeout"], 6.9)

    def test_cloud_only(self):
        with mock.patch.dict(os.environ, {"DIYKEY_VLM": "cloud"}):
            self.assertTrue(vlm_describe.enabled())
            self.assertIsNone(vlm_describe.describe(FRAME, camera="cam2"))
            self.assertEqual(vlm_describe.attributes(FRAME, "s", "u", camera="cam2"), [])
        self.local.assert_not_called()

    def test_attributes(self):
        good = json.dumps({"description": "x", "labels": ["color:red"]})
        self.server.reply = lambda *a: (200, {"choices": [{"message": {"content": good}}]})
        want = vlm_describe._parse_attribute_reply(good)[0]
        self.assertEqual(vlm_describe.attributes(FRAME, "s", "u", camera="cam1"), want)
        self.local.assert_not_called()
        self.server.reply = lambda *a: (200, {"choices": [{"message": {"content": "no json"}}]})
        self.local.return_value = good
        self.assertEqual(vlm_describe.attributes(FRAME, "s", "u", camera="cam1"), want)


class SignInTest(CloudCase):
    @classmethod
    def setUpClass(cls):
        try:
            from cryptography.hazmat.primitives.asymmetric import rsa
        except ImportError:
            raise unittest.SkipTest("cryptography is not installed")
        cls.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    def setUp(self):
        super().setUp()
        for name, value in (("ISSUER", self.server.url), ("TOKEN", self.server.url + "/token"),
                            ("DISCOVERY", self.server.url + "/discovery")):
            p = mock.patch.object(chatgpt_auth, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.claims, self.scope, self.token_reply, self.count = {}, chatgpt_auth.SCOPE, None, 0
        self.server.reply = self.openai

    def id_token(self, key=None, alg="RS256", **claims):
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import padding
        b64 = chatgpt_auth._b64
        head = b64(json.dumps({"alg": alg, "kid": "k1"}).encode())
        body = b64(json.dumps(claims).encode())
        sig = (key or self.key).sign(f"{head}.{body}".encode(), padding.PKCS1v15(),
                                     hashes.SHA256())
        return f"{head}.{body}.{b64(sig)}"

    def openai(self, path, body, headers):
        if path == "/discovery":
            return 200, {"jwks_uri": self.server.url + "/jwks",
                         "revocation_endpoint": self.server.url + "/revoke"}
        if path == "/jwks":
            n = self.key.public_key().public_numbers()
            raw = [chatgpt_auth._b64(v.to_bytes((v.bit_length() + 7) // 8, "big"))
                   for v in (n.n, n.e)]
            return 200, {"keys": [{"kid": "k1", "kty": "RSA", "n": raw[0], "e": raw[1]}]}
        if path == "/revoke":
            return 200, b""
        if self.token_reply:
            return self.token_reply
        self.count += 1
        return 200, {"access_token": f"at{self.count}", "refresh_token": f"rt{self.count}",
                     "expires_in": 3600, "scope": self.scope, "id_token": self.id_token(
                         **{"iss": self.server.url, "aud": "oaiapp_1", "sub": "u1",
                            "email": "a@example.com", "exp": time.time() + 600,
                            "nonce": self.nonce, **self.claims})}

    def begin(self, **kw):
        q = dict(urlparse.parse_qsl(urlparse.urlsplit(chatgpt_auth.start(self.d, **kw)).query))
        self.nonce = q["nonce"]
        return q

    def back(self, q, **extra):
        return chatgpt_auth.REDIRECT + "?" + urlparse.urlencode(
            {"code": "c1", "state": q["state"], "client_id": "oaiapp_1", **extra})

    def test_sign_in_refresh_and_out(self):
        q = self.begin()
        self.assertEqual((q["client_id"], q["redirect_uri"], q["agent_name_hint"]),
                         ("dynamic_agent_client", "http://127.0.0.1:1455/auth/callback",
                          "diy-key"))
        out = chatgpt_auth.finish(self.d, self.back(q))
        self.assertEqual(out, {"signed_in": True, "email": "a@example.com"})
        path = os.path.join(self.d, chatgpt_auth.FILE_NAME)
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        self.assertEqual(chatgpt_auth.access_token(self.d), "at1")
        later = time.time() + 3500
        got = []
        threads = [threading.Thread(target=lambda: got.append(
            chatgpt_auth.access_token(self.d, now=later))) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(got, ["at2"] * 6)
        refreshes = [b for p, b, _ in self.server.seen if b.get("grant_type") == "refresh_token"]
        self.assertEqual([b["refresh_token"] for b in refreshes], ["rt1"])
        self.assertTrue(chatgpt_auth.sign_out(self.d))
        self.assertFalse(chatgpt_auth.public(self.d)["signed_in"])
        with open(path) as f:
            self.assertNotIn("rt2", f.read())
        again = self.begin()
        self.assertEqual((again["client_id"], "agent_name_hint" in again), ("oaiapp_1", False))
        self.assertEqual(self.begin(another=True)["client_id"], "dynamic_agent_client")

    def test_refused_sign_ins_store_nothing(self):
        from cryptography.hazmat.primitives.asymmetric import rsa
        stranger = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        cases = {
            "wrong state": lambda q: self.back(dict(q, state="x")),
            "declined": lambda q: chatgpt_auth.REDIRECT + "?error=access_denied&state="
            + q["state"],
            "not an address": lambda q: "hello"}
        for name, address in cases.items():
            q = self.begin()
            with self.assertRaises(chatgpt_auth.AuthError, msg=name):
                chatgpt_auth.finish(self.d, address(q))
        for claims in ({"nonce": "x"}, {"aud": "other"}, {"iss": "https://evil.example"},
                       {"exp": 1}, {"sub": ""}):
            self.claims = claims
            with self.assertRaises(chatgpt_auth.AuthError, msg=claims):
                chatgpt_auth.finish(self.d, self.back(self.begin()))
        self.claims = {}
        for kw in ({"key": stranger}, {"alg": "none"}):
            real = self.id_token
            with mock.patch.object(self, "id_token", lambda r=real, k=kw, **c: r(**k, **c)), \
                    self.assertRaises(chatgpt_auth.AuthError, msg=kw):
                chatgpt_auth.finish(self.d, self.back(self.begin()))
        self.scope = "openid email"
        with self.assertRaisesRegex(chatgpt_auth.AuthError, "permission"):
            chatgpt_auth.finish(self.d, self.back(self.begin()))
        self.assertFalse(chatgpt_auth.public(self.d)["signed_in"])

    def test_a_code_works_once(self):
        q = self.begin()
        chatgpt_auth.finish(self.d, self.back(q))
        with self.assertRaises(chatgpt_auth.AuthError):
            chatgpt_auth.finish(self.d, self.back(q))

    def test_ended_session_asks_to_sign_in_but_a_hiccup_does_not(self):
        chatgpt_auth.finish(self.d, self.back(self.begin()))
        soon = time.time() + 3400
        self.token_reply = (503, {})
        self.assertEqual(chatgpt_auth.access_token(self.d, now=soon), "at1")
        self.assertTrue(chatgpt_auth.public(self.d)["signed_in"])
        self.token_reply = (400, {"error": "invalid_grant"})
        with self.assertRaisesRegex(chatgpt_auth.AuthError, "again"):
            chatgpt_auth.access_token(self.d, now=soon)
        self.assertFalse(chatgpt_auth.public(self.d)["signed_in"])


class RoutesTest(CloudCase):
    def test_view_and_changes(self):
        from diykey.webui import cloud_api
        status, out = cloud_api.cloud_post("/api/cloud", {"service": "claude", "claude": {
            "api_key": "k-secret", "cameras": ["cam1"]}}, self.d)
        self.assertEqual(status, 200)
        self.assertNotIn("k-secret", json.dumps(out))
        self.assertTrue(out["cloud"]["claude"]["connected"])
        self.assertFalse(out["cloud"]["chatgpt"]["connected"])
        self.assertEqual(cloud_api.cloud_post("/api/cloud", {"service": "x"}, self.d)[0], 400)
        self.assertEqual(cloud_api.cloud_post("/api/cloud/models", {"service": "chatgpt"},
                                          self.d)[0], 409)
        self.assertEqual(cloud_api.cloud_post("/api/cloud/x", {}, self.d)[0], 404)


if __name__ == "__main__":
    unittest.main()
