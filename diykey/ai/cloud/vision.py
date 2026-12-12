# SPDX-License-Identifier: AGPL-3.0-or-later
"""Summaries and attributes from Claude, ChatGPT or another service, for the cameras the user
allowed (cloud_config). ask() returns None whenever the local model should answer instead."""
import base64
import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from urllib import parse as urlparse

import requests

from diykey.ai.cloud import chatgpt_auth
from diykey.ai.cloud import consent

log = logging.getLogger("diykey.cloud")

STATE_DIR = None  # set by ucp4_client; without it nothing leaves the key
STATUS_FILE = "cloud-status.json"
CLAUDE_URL = "https://api.anthropic.com"
OPENAI_URL = "https://api.openai.com/v1"
CLAUDE_DEFAULT = "claude-opus-5-5"
OPENAI_DEFAULT = "gpt-6-luna"
MAX_SIDE = 1024
# Room for the model to think before a one-sentence answer; only what it uses is billed.
MAX_TOKENS = 4000
MIN_CALL_S = 2
PAUSE_S = {"auth": 600, "limit": 900, "down": 120}
_lock = threading.Lock()
_pause = {"until": 0.0, "key": None}
_no_effort = set()


class CloudError(Exception):
    """`kind`: auth, limit, down (pause the service) or answer (this picture only)."""

    def __init__(self, message, kind="answer", retry_after=None):
        super().__init__(message)
        self.kind, self.retry_after = kind, retry_after


def _status_error(status, detail="", retry_after=None):
    try:
        retry_after = float(retry_after)
    except (TypeError, ValueError):
        retry_after = None
    if status in (401, 403):
        return CloudError("it refused the sign-in or API key", "auth")
    if status == 402 or status == 429:
        return CloudError("its usage limit is reached", "limit", retry_after)
    if status >= 500 or status in (408, 409):
        return CloudError(f"it has a problem (HTTP {status})", "down", retry_after)
    return CloudError(f"it rejected the request (HTTP {status}{': ' + detail if detail else ''})")


# ---- the three services: (config row, jpeg, system, prompt, seconds) -> text ----

def _claude_client(api_key, timeout):
    import anthropic
    return anthropic.Anthropic(api_key=api_key, base_url=CLAUDE_URL, max_retries=0,
                               timeout=timeout)


def _claude_errors(call):
    import anthropic
    try:
        return call()
    except anthropic.APITimeoutError:
        raise CloudError("it took too long", "down") from None
    except anthropic.APIConnectionError:
        raise CloudError("it can't be reached", "down") from None
    except anthropic.APIStatusError as e:
        raise _status_error(e.status_code, str(e.message)[:160],
                            e.response.headers.get("retry-after")) from None


def _ask_claude(row, jpeg, system, prompt, seconds):
    model = row["model"] or CLAUDE_DEFAULT
    request = {
        "model": model, "max_tokens": MAX_TOKENS, "system": system,
        "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": base64.b64encode(jpeg).decode("ascii")}},
            {"type": "text", "text": prompt}]}]}
    client = _claude_client(row["api_key"], seconds)
    try:
        extra = {} if model in _no_effort else {"output_config": {"effort": "low"}}
        reply = _claude_errors(lambda: client.messages.create(**request, **extra))
    except CloudError as e:
        # Models before 4.6 have no effort setting.
        if model in _no_effort or "effort" not in str(e):
            raise
        _no_effort.add(model)
        reply = _claude_errors(lambda: client.messages.create(**request))
    if reply.stop_reason == "refusal":
        raise CloudError("it declined to describe this picture")
    return "".join(b.text for b in reply.content if b.type == "text")


def _openai_auth(row, state_dir):
    if chatgpt_auth.public(state_dir)["signed_in"]:
        try:
            return chatgpt_auth.access_token(state_dir)
        except chatgpt_auth.AuthError as e:
            raise CloudError(str(e), "auth") from None
    if not row["api_key"]:
        raise CloudError("sign in with ChatGPT or add an API key", "auth")
    return row["api_key"]


def _data_url(jpeg):
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


def _detail(resp):
    try:
        body = resp.json()
        error = body.get("error", body)
        return str(error.get("message") or error.get("code") or "")[:160]
    except (ValueError, AttributeError):
        return ""


def _http(method, url, seconds, **kwargs):
    try:
        # A redirect would carry the picture and the key to another address.
        resp = requests.request(method, url, timeout=(min(5, seconds), seconds),
                                allow_redirects=False, **kwargs)
    except requests.Timeout:
        raise CloudError("it took too long", "down") from None
    except requests.RequestException:
        raise CloudError("it can't be reached", "down") from None
    if resp.status_code != 200:
        detail, after = _detail(resp), resp.headers.get("retry-after")
        resp.close()
        raise _status_error(resp.status_code, detail, after)
    return resp


def _ask_chatgpt(row, jpeg, system, prompt, seconds):
    # The plan route takes only this shape: streamed, nothing stored, no sampling settings.
    body = {"model": row["model"] or OPENAI_DEFAULT, "instructions": system, "store": False,
            "stream": True, "input": [{"role": "user", "content": [
                {"type": "input_image", "image_url": _data_url(jpeg)},
                {"type": "input_text", "text": prompt}]}]}
    deadline = time.monotonic() + seconds
    resp = _http("POST", OPENAI_URL + "/responses", seconds, json=body, stream=True,
                 headers={"Authorization": "Bearer " + _openai_auth(row, STATE_DIR)})
    text = []
    with resp:
        try:
            for line in resp.iter_lines():
                if time.monotonic() > deadline:
                    raise CloudError("it took too long", "down")
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                kind = event.get("type")
                if kind == "response.output_text.delta":
                    text.append(str(event.get("delta") or ""))
                elif kind == "response.completed":
                    return "".join(text)
                elif kind in ("response.failed", "response.incomplete", "error"):
                    error = (event.get("response") or event).get("error") or {}
                    code = str(error.get("code") or kind) if isinstance(error, dict) else kind
                    if "limit" in code:
                        raise CloudError("your ChatGPT limit is reached", "limit")
                    raise CloudError(f"it stopped ({code})")
        except requests.RequestException:
            raise CloudError("the connection broke", "down") from None
        except ValueError:
            raise CloudError("its answer can't be read") from None
    raise CloudError("it stopped before finishing", "down")


def _ask_other(row, jpeg, system, prompt, seconds):
    body = {"model": row["model"], "max_tokens": MAX_TOKENS, "messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": _data_url(jpeg)}},
            {"type": "text", "text": prompt}]}]}
    headers = {"Authorization": "Bearer " + row["api_key"]} if row["api_key"] else {}
    try:
        url = consent.chat_url(row["url"])
    except ValueError as e:
        raise CloudError(str(e), "auth") from None
    try:
        resp = _http("POST", url, seconds, json=body, headers=headers)
    except CloudError as e:
        if "max_tokens" not in str(e):
            raise
        # OpenAI's newer models, and services that copy them, renamed it.
        body["max_completion_tokens"] = body.pop("max_tokens")
        resp = _http("POST", url, seconds, json=body, headers=headers)
    try:
        text = resp.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        text = None
    if not isinstance(text, str):
        raise CloudError("its answer can't be read")
    return text


_ASK = {"claude": _ask_claude, "chatgpt": _ask_chatgpt, "other": _ask_other}


# ---- asking, with the limits ----

def _today():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _note(state_dir, **fields):
    """Update what the web console shows. Never raises."""
    path = os.path.join(state_dir, STATUS_FILE)
    try:
        with _lock:
            data = status(state_dir)
            for key, value in fields.items():
                data[key] = data[key] + value if key in ("sent", "answered") else value
            consent.write_private(path, data)
    except OSError as e:
        log.warning("cloud status not saved: %s", e)


def status(state_dir):
    data = consent.read_json(os.path.join(state_dir, STATUS_FILE))
    out = {"day": _today(), "sent": 0, "answered": 0, "last_ok": "", "last_error": "",
           "last_error_at": "", "service": ""}
    for key, default in out.items():
        if type(data.get(key)) is type(default):
            out[key] = data[key]
    if out["day"] != _today():
        out.update(day=_today(), sent=0, answered=0)
    return out


def _now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def ready(camera):
    """The service that would see a picture from this camera now, or ""."""
    if not STATE_DIR:
        return ""
    return consent.service_for(consent.load(STATE_DIR), camera)


def ask(rgb, system, prompt, camera, seconds):
    """The service's answer, or None for the local model to take over: no permission for this
    camera, today's limit reached, the service paused after a failure, or this call failed."""
    if not STATE_DIR or seconds < MIN_CALL_S:
        return None
    config = consent.load(STATE_DIR)
    name = consent.service_for(config, camera)
    if not name:
        return None
    row = config[name]
    key = json.dumps([name, row["model"], row["api_key"], row.get("url"),
                      chatgpt_auth.public(STATE_DIR) if name == "chatgpt" else None])
    if _pause["key"] == key and time.monotonic() < _pause["until"]:
        return None
    if status(STATE_DIR)["sent"] >= config["daily_max"]:
        _note(STATE_DIR, last_error="today's picture limit is reached",
              last_error_at=_now_iso(), service=name)
        return None
    import cv2
    h, w = rgb.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        rgb = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))),
                         interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        return None
    _note(STATE_DIR, sent=1, service=name)
    t0 = time.monotonic()
    try:
        text = _ASK[name](row, jpeg.tobytes(), system, prompt, seconds).strip()
        if not text:
            raise CloudError("its answer is empty")
    except Exception as e:  # noqa: BLE001 -- the local model still answers
        known = isinstance(e, CloudError)
        reason = str(e) if known else f"unexpected {type(e).__name__}"
        log.warning("%s: %s; using the local model", name, reason)
        if known and e.kind in PAUSE_S:
            _pause.update(key=key, until=time.monotonic() + min(
                3600, e.retry_after or PAUSE_S[e.kind]))
        _note(STATE_DIR, last_error=reason, last_error_at=_now_iso(), service=name)
        return None
    log.info("%s answered in %.1f s", name, time.monotonic() - t0)
    _note(STATE_DIR, answered=1, last_ok=_now_iso(), last_error="", last_error_at="",
          service=name)
    return text


# ---- for the web console: list models, which also proves the key works. Sends no picture. ----

def models(state_dir, name):
    """[{"id", "name"}], the default first. CloudError says why not."""
    row = consent.load(state_dir)[name]
    if name == "claude":
        if not row["api_key"]:
            raise CloudError("add an API key first", "auth")
        client = _claude_client(row["api_key"], 10)
        found = [{"id": m.id, "name": m.display_name or m.id}
                 for m in _claude_errors(lambda: list(client.models.list(limit=100)))]
        default = CLAUDE_DEFAULT
    elif name == "chatgpt":
        token = _openai_auth(row, state_dir)
        body = _http("GET", OPENAI_URL + "/models", 10,
                     headers={"Authorization": "Bearer " + token}).json()
        if isinstance(body.get("models"), list):  # a ChatGPT plan's own list
            return [{"id": m["slug"], "name": m.get("display_name") or m["slug"]}
                    for m in body["models"] if m.get("slug") and m.get("visibility") == "list"]
        skip = ("audio", "realtime", "transcribe", "tts", "image", "search", "codex", "cyber",
                "instruct", "-20")
        found = [{"id": m["id"], "name": m["id"]} for m in sorted(
            body.get("data") or [], key=lambda m: -(m.get("created") or 0))
            if str(m.get("id", "")).startswith("gpt-") and not any(s in m["id"] for s in skip)]
        default = OPENAI_DEFAULT
    else:
        try:
            url = urlparse.urlsplit(consent.chat_url(row["url"]))
        except ValueError as e:
            raise CloudError(str(e), "auth") from None
        path = url.path[:-len("/chat/completions")] + "/models"
        body = _http("GET", urlparse.urlunsplit((url.scheme, url.netloc, path, url.query, "")),
                     10, headers={"Authorization": "Bearer " + row["api_key"]}
                     if row["api_key"] else {}).json()
        rows = body.get("data") if isinstance(body, dict) else body
        return [{"id": str(m["id"]), "name": str(m.get("name") or m["id"])}
                for m in rows or [] if isinstance(m, dict) and m.get("id")][:500]
    found.sort(key=lambda m: m["id"] != default)
    return found
