# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which addresses camera pictures, audio and API keys may go to over plain http.

A service on the user's own network may run without TLS; anything else gets https only, so a
picture or a bearer token never crosses the internet in the clear. Shared by the cloud consent
(ai/cloud/consent.py) and the settings the web console edits (core/env_schema.py).
"""
import ipaddress
import socket
import urllib.request
from urllib import parse as urlparse

_HOME_SUFFIXES = (".local", ".lan", ".home.arpa", ".internal")


def _numeric_host(host):
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    try:
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except (OSError, ValueError):
        return None


def home_host(host):
    """True for a loopback or private address, or a name that only resolves at home (no dot,
    as a compose service name, or a home-network suffix)."""
    host = (host or "").strip().lower()
    if not host:
        return False
    ip = _numeric_host(host)
    if ip is not None:
        return ip.is_private or ip.is_loopback
    return "." not in host or host.endswith(_HOME_SUFFIXES)


def has_userinfo(parts):
    """True when a split URL carries a user name or password, even an empty one."""
    return "@" in parts.netloc


def url_problem(url):
    """What is wrong with `url` as an address for pictures, audio and a bearer token, or ""."""
    parts = urlparse.urlsplit(str(url or "").strip())
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return "must be an http(s) URL"
    if has_userinfo(parts):
        return "must not carry a user name or password"
    if parts.scheme.lower() == "http" and not home_host(parts.hostname):
        return "may use plain http:// only for a host on your own network; use https://"
    return ""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib follows a redirect with the Authorization header attached, to any host and from
    https down to http; refusing it keeps the key and the picture at the address the user set."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def urlopen_no_redirect(req, timeout):
    """urllib.request.urlopen without redirects: a 3xx surfaces as an HTTPError."""
    return urllib.request.build_opener(_NoRedirect).open(req, timeout=timeout)
