# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""HTTP client for the diy-orchestrator report and command endpoints.

The retrievals never log the key, the Authorization header or the body. Each
call takes an injectable urlopen so the tests do not need a network.
"""
import ipaddress
import json
import logging
import os
import ssl
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib import error, parse, request


_warned_old = set()


def env_setting(name, environ=None):
    """DIYKEY_ORCHESTRATOR_<name>, or the pre-v2 DIY_ORCHESTRATOR_<name> with a one-time warning,
    so an existing diykey.env keeps working after the rename."""
    environ = os.environ if environ is None else environ
    value = environ.get("DIYKEY_ORCHESTRATOR_" + name)
    if value is None and environ.get("DIY_ORCHESTRATOR_" + name) is not None:
        value = environ["DIY_ORCHESTRATOR_" + name]
        if name not in _warned_old:
            _warned_old.add(name)
            logging.getLogger("diykey.orchestrator").warning(
                "DIY_ORCHESTRATOR_%s is the old name; use DIYKEY_ORCHESTRATOR_%s", name, name)
    return value

DEFAULT_TIMEOUT = 10
DEFAULT_COMMAND_WAIT = 25
MAX_COMMAND_WAIT = 25
MAX_RETRY_AFTER = 900
LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}
SHARED_NETWORK = ipaddress.ip_network("100.64.0.0/10")  # leak-allow: RFC 6598 range constant
PRIVATE_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),  # leak-allow: RFC 1918 range constant
    ipaddress.ip_network("172.16.0.0/12"),  # leak-allow: RFC 1918 range constant
    ipaddress.ip_network("192.168.0.0/16"),  # leak-allow: RFC 1918 range constant
    ipaddress.ip_network("fc00::/7"),  # leak-allow: RFC 4193 range constant
)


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


class _NoRedirect(request.HTTPRedirectHandler):
    """Refuse redirects. urllib would follow them with the Authorization header
    attached, to any host and from https down to http, which would hand the key
    to whatever the redirect names and skip validate_url."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def open_no_redirect(req, timeout=DEFAULT_TIMEOUT, context=None):
    """urlopen without redirects; a 3xx surfaces as an HTTPError."""
    opener = request.build_opener(_NoRedirect, request.HTTPSHandler(context=context))
    return opener.open(req, timeout=timeout)


def _http_allowed(hostname):
    """Plain HTTP is acceptable only on localhost or a literal loopback,
    RFC 1918, IPv6 private or CGNAT address. Hostnames, link-local and
    public addresses need HTTPS or DIYKEY_ORCHESTRATOR_ALLOW_HTTP=1."""
    if not hostname:
        return False
    if hostname.lower() in LOOPBACK_HOSTS:
        return True
    if env_setting("ALLOW_HTTP") in ("1", "true", "yes", "on"):
        return True
    try:
        addr = ipaddress.ip_address(hostname)
    except ValueError:
        return False
    if addr.version == 6 and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    return (addr.is_loopback or addr in SHARED_NETWORK
            or any(addr in network for network in PRIVATE_NETWORKS))


def validate_url(raw):
    """HTTPS for public hosts; plain HTTP only on literal loopback, RFC 1918,
    IPv6 private or CGNAT addresses. DIYKEY_ORCHESTRATOR_ALLOW_HTTP=1 lifts the
    scheme check for a remote test instance."""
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
        "private/link-local address; set DIYKEY_ORCHESTRATOR_ALLOW_HTTP=1 to override)")


def report_config_from_env():
    """Return {endpoint, key, interval, ca} or None when the reporter is off."""
    endpoint = (env_setting("ENDPOINT") or "").strip()
    key = (env_setting("KEY") or "").strip()
    if not endpoint and not key:
        return None
    if not endpoint:
        raise ValueError("DIYKEY_ORCHESTRATOR_ENDPOINT is required when DIYKEY_ORCHESTRATOR_KEY is set")
    if not key:
        raise ValueError("DIYKEY_ORCHESTRATOR_KEY is required when DIYKEY_ORCHESTRATOR_ENDPOINT is set")
    validate_url(endpoint)
    raw_interval = (env_setting("INTERVAL") or "").strip()
    interval = 30
    if raw_interval:
        try:
            interval = int(raw_interval)
        except ValueError as e:
            raise ValueError(f"DIYKEY_ORCHESTRATOR_INTERVAL must be a positive integer, got {raw_interval!r}") from e
        if interval <= 0:
            raise ValueError("DIYKEY_ORCHESTRATOR_INTERVAL must be positive")
    return {
        "endpoint": endpoint,
        "key": key,
        "interval": interval,
        "ca": (env_setting("CA") or "").strip(),
    }


def control_key_from_env():
    key = (env_setting("CONTROL_KEY") or "").strip()
    if not key:
        return None
    if not key.startswith("diyo_"):
        raise ValueError("DIYKEY_ORCHESTRATOR_CONTROL_KEY does not look like a control key")
    return key


def command_wait_seconds(raw=None):
    """Validate the command long-poll wait in seconds."""
    if raw is None or str(raw).strip() == "":
        if raw is None:
            raw = env_setting("COMMAND_WAIT")
    if raw is None or str(raw).strip() == "":
        return DEFAULT_COMMAND_WAIT
    text = str(raw).strip()
    if text.endswith("s"):
        text = text[:-1]
    try:
        seconds = int(text)
    except (TypeError, ValueError) as e:
        raise ValueError("DIYKEY_ORCHESTRATOR_COMMAND_WAIT must be an integer from 1 to 25 seconds") from e
    if seconds < 1 or seconds > MAX_COMMAND_WAIT:
        raise ValueError(f"DIYKEY_ORCHESTRATOR_COMMAND_WAIT must be from 1 to {MAX_COMMAND_WAIT} seconds")
    return seconds


def commands_url(report_endpoint, explicit=None):
    """Return the commands URL from an explicit value or the report URL."""
    raw = (explicit or "").strip()
    if raw:
        validate_url(raw)
        return raw
    parts = parse.urlsplit(report_endpoint)
    path = parts.path.rstrip("/")
    if not path.endswith("/api/v1/report"):
        raise ValueError("DIYKEY_ORCHESTRATOR_ENDPOINT must end in /api/v1/report")
    path = path[: -len("/report")] + "/commands"
    return parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))




def _retry_after(headers):
    raw = headers.get("Retry-After") if headers else None
    if not raw:
        return None
    try:
        return min(MAX_RETRY_AFTER, max(1, int(raw)))
    except (TypeError, ValueError):
        pass
    try:
        when = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    seconds = int((when - datetime.now(timezone.utc)).total_seconds())
    return min(MAX_RETRY_AFTER, max(1, seconds)) if seconds > 0 else None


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


def post_report(cfg, payload, timeout=DEFAULT_TIMEOUT, urlopen=open_no_redirect):
    body = json.dumps(payload, separators=(",", ":")).encode()
    req = request.Request(cfg["endpoint"], data=body, method="POST", headers={
        "Authorization": "Bearer " + cfg["key"],
        "Content-Type": "application/json",
        "Accept": "application/json",
    })
    status, body, headers = _call(req, cfg.get("ca"), timeout, urlopen)
    _raise_for_status(status, body, headers)
    return status


def get_command(commands_url, key, ca_file=None, timeout=DEFAULT_TIMEOUT,
                urlopen=open_no_redirect):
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
    if not isinstance(decoded, dict):
        raise Invalid("command response is not an object")
    command = decoded["command"] if "command" in decoded else decoded
    if not command:
        return None
    if not isinstance(command, dict):
        raise Invalid("command is not an object")
    return command


def post_result(commands_url, key, command_id, status, result=None, error_text=None,
                ca_file=None, timeout=DEFAULT_TIMEOUT, urlopen=open_no_redirect):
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
