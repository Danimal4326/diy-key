# SPDX-License-Identifier: AGPL-3.0-or-later
"""Who may use the web console: the access token for changes, the CSRF tokens the page carries,
and the Host names it answers (others get 421, which blocks DNS rebinding)."""
import ipaddress
import os
import secrets
import threading
from collections import OrderedDict


CSRF_MAX = 256


CSRF_TOKENS = OrderedDict()


CSRF_LOCK = threading.Lock()


TOKEN_FILE = "webui-token"


def _new_token():
    """Issue a page token; the oldest is dropped once CSRF_MAX are live, so page
    loads by someone else cannot flush the operator's token all at once."""
    token = secrets.token_urlsafe(24)
    with CSRF_LOCK:
        CSRF_TOKENS[token] = True
        while len(CSRF_TOKENS) > CSRF_MAX:
            CSRF_TOKENS.popitem(last=False)
    return token


def _check_token(token):
    with CSRF_LOCK:
        return token in CSRF_TOKENS


def load_ui_token(state_dir):
    """DIYKEY_WEBUI_TOKEN, else <state-dir>/webui-token, created (0600) when missing."""
    env = (os.environ.get("DIYKEY_WEBUI_TOKEN") or "").strip()
    if env:
        return env
    path = os.path.join(state_dir, TOKEN_FILE)
    try:
        with open(path) as f:
            token = f.read().strip()
        if token:
            return token
    except FileNotFoundError:
        pass
    token = secrets.token_urlsafe(24)
    os.makedirs(state_dir, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(token + "\n")
    return token


def _host_allowed(host_header, extra_hosts=()):
    """Accept an IP literal, localhost, or a name listed in extra_hosts. A DNS
    rebinding attack always arrives with the attacker's DNS name in Host."""
    host = (host_header or "").strip().lower()
    if not host:
        return False
    if host.startswith("["):
        host = host[1:host.find("]")] if "]" in host else ""
    elif host.count(":") == 1:
        host = host.rsplit(":", 1)[0]
    if host == "localhost" or host in extra_hosts:
        return True
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def _is_loopback(bind):
    if bind in ("localhost", "::1"):
        return True
    try:
        return ipaddress.ip_address(bind).is_loopback
    except ValueError:
        return False
