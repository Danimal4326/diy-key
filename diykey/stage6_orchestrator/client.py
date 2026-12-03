# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""HTTP client for the diy-orchestrator report and command endpoints.

The retrievals never log the key, the Authorization header or the body. Each
call takes an injectable urlopen so the tests do not need a network.
"""
import ipaddress
import json
import os
import ssl
from urllib import error, parse, request

DEFAULT_TIMEOUT = 10
LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}
LOCAL_SUFFIXES = (".local", ".lan", ".internal", ".home", ".localdomain")


class OrchestratorError(Exception):
    def __init__(self, message, status=None, retry_after=None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class Unauthorized(OrchestratorError):
    pass


class RateLimited(OrchestratorError):
    pass


class Invalid(OrchestratorError):
    pass


def ssl_context(ca_file=None):
    if ca_file:
        return ssl.create_default_context(cafile=ca_file)
    return ssl.create_default_context()


def _http_allowed(hostname):
    """Plain HTTP is acceptable on loopback, a private/link-local address, or a
    local name. Public hosts need HTTPS unless DIY_ORCHESTRATOR_ALLOW_HTTP=1."""
    if not hostname:
        return False
    if hostname in LOOPBACK_HOSTS:
        return True
    if os.environ.get("DIY_ORCHESTRATOR_ALLOW_HTTP") == "1":
        return True
    try:
        addr = ipaddress.ip_address(hostname)
    except ValueError:
        # A single-label name or a private-use suffix stays on the local network.
        return "." not in hostname or hostname.endswith(LOCAL_SUFFIXES)
    return addr.is_loopback or addr.is_private or addr.is_link_local


def validate_url(raw):
    """HTTPS for public hosts; plain HTTP on loopback, private/link-local
    addresses and local names. DIY_ORCHESTRATOR_ALLOW_HTTP=1 lifts the scheme
    check for a remote test instance."""
    parts = parse.urlsplit(raw or "")
    if parts.username or parts.password:
        raise ValueError("orchestrator URL must not contain credentials")
    if parts.query or parts.fragment:
        raise ValueError("orchestrator URL must not contain a query or fragment")
    if parts.scheme == "https" and parts.hostname:
        return
    if parts.scheme == "http" and _http_allowed(parts.hostname):
        return
    raise ValueError(
        "orchestrator URL must use https (plain http only on loopback or a "
        "private/link-local address; set DIY_ORCHESTRATOR_ALLOW_HTTP=1 to override)")


def report_config_from_env():
    """Return {endpoint, key, interval, ca} or None when the reporter is off."""
    endpoint = (os.environ.get("DIY_ORCHESTRATOR_ENDPOINT") or "").strip()
    key = (os.environ.get("DIY_ORCHESTRATOR_KEY") or "").strip()
    if not endpoint and not key:
        return None
    if not endpoint:
        raise ValueError("DIY_ORCHESTRATOR_ENDPOINT is required when DIY_ORCHESTRATOR_KEY is set")
    if not key:
        raise ValueError("DIY_ORCHESTRATOR_KEY is required when DIY_ORCHESTRATOR_ENDPOINT is set")
    validate_url(endpoint)
    raw_interval = (os.environ.get("DIY_ORCHESTRATOR_INTERVAL") or "").strip()
    interval = 30
    if raw_interval:
        try:
            interval = int(raw_interval)
        except ValueError as e:
            raise ValueError(f"DIY_ORCHESTRATOR_INTERVAL must be a positive integer, got {raw_interval!r}") from e
        if interval <= 0:
            raise ValueError("DIY_ORCHESTRATOR_INTERVAL must be positive")
    return {
        "endpoint": endpoint,
        "key": key,
        "interval": interval,
        "ca": (os.environ.get("DIY_ORCHESTRATOR_CA") or "").strip(),
    }


def control_key_from_env():
    key = (os.environ.get("DIY_ORCHESTRATOR_CONTROL_KEY") or "").strip()
    if not key:
        return None
    if not key.startswith("diyo_"):
        raise ValueError("DIY_ORCHESTRATOR_CONTROL_KEY does not look like a control key")
    return key


def commands_url(report_endpoint, explicit=None):
    """Return the commands URL from an explicit value or the report URL."""
    raw = (explicit or "").strip()
    if raw:
        validate_url(raw)
        return raw
    parts = parse.urlsplit(report_endpoint)
    path = parts.path.rstrip("/")
    if not path.endswith("/api/v1/report"):
        raise ValueError("DIY_ORCHESTRATOR_ENDPOINT must end in /api/v1/report")
    path = path[: -len("/report")] + "/commands"
    return parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def commands_url_from_env(report_endpoint):
    """Derive the commands URL from the report URL, or use an explicit one."""
    return commands_url(report_endpoint, os.environ.get("DIY_ORCHESTRATOR_COMMANDS_ENDPOINT"))


def _retry_after(headers):
    raw = headers.get("Retry-After") if headers else None
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return None


def _raise_for_status(status, body, headers=None):
    if 200 <= status < 300:
        return
    text = (body or b"").decode("utf-8", "replace")[:512]
    if status == 401:
        raise Unauthorized("unauthorized", status)
    if status == 429:
        raise RateLimited("rate limited", status, _retry_after(headers))
    if status in (400, 409):
        raise Invalid(text or "invalid request", status)
    raise OrchestratorError(f"HTTP {status}: {text}", status)


def _call(req, ca_file, timeout, urlopen):
    try:
        with urlopen(req, timeout=timeout, context=ssl_context(ca_file)) as resp:
            body = resp.read(1 << 20)
            return resp.status, body, resp.headers
    except error.HTTPError as e:
        body = e.read(1 << 16)
        _raise_for_status(e.code, body, e.headers)
        return e.code, body, e.headers


def post_report(cfg, payload, timeout=DEFAULT_TIMEOUT, urlopen=request.urlopen):
    body = json.dumps(payload, separators=(",", ":")).encode()
    req = request.Request(cfg["endpoint"], data=body, method="POST", headers={
        "Authorization": "Bearer " + cfg["key"],
        "Content-Type": "application/json",
        "Accept": "application/json",
    })
    status, _, _ = _call(req, cfg.get("ca"), timeout, urlopen)
    _raise_for_status(status, b"")
    return status


def get_command(commands_url, key, ca_file=None, timeout=DEFAULT_TIMEOUT,
                urlopen=request.urlopen):
    req = request.Request(commands_url, method="GET", headers={
        "Authorization": "Bearer " + key,
        "Accept": "application/json",
    })
    status, body, headers = _call(req, ca_file, timeout, urlopen)
    if status == 204:
        return None
    _raise_for_status(status, body, headers)
    try:
        decoded = json.loads(body or b"{}")
    except json.JSONDecodeError as e:
        raise Invalid("invalid command response") from e
    if "command" in decoded:
        return decoded.get("command")
    return decoded or None


def post_result(commands_url, key, command_id, status, result=None, error_text=None,
                ca_file=None, timeout=DEFAULT_TIMEOUT, urlopen=request.urlopen):
    url = commands_url.rstrip("/") + "/" + parse.quote(str(command_id), safe="") + "/result"
    body = json.dumps({
        "status": status,
        "result": result or {},
        "error": error_text or "",
    }, separators=(",", ":")).encode()
    req = request.Request(url, data=body, method="POST", headers={
        "Authorization": "Bearer " + key,
        "Content-Type": "application/json",
        "Accept": "application/json",
    })
    code, payload, headers = _call(req, ca_file, timeout, urlopen)
    _raise_for_status(code, payload, headers)
    return code
