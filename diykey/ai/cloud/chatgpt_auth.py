# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sign in with ChatGPT, so summaries can use the owner's ChatGPT plan instead of an API key.

OpenAI's flow for open-source, self-hosted apps (developers.openai.com/siwc/token-sharing-open-
source): a public client registered per user, PKCE, and a callback that must be on 127.0.0.1. That
is the computer with the browser, not this key, so the user pastes the address the browser ends up
on and finish() reads the code from it.

The web console signs in and the key core uses the tokens: two processes. Refresh tokens work
once, so every refresh happens under a file lock."""
import base64
import contextlib
import fcntl
import hashlib
import hmac
import json
import os
import secrets
import time
import uuid
from urllib import parse as urlparse

import requests

from diykey.ai.cloud import consent

ISSUER = "https://auth.openai.com"
AUTHORIZE = ISSUER + "/api/accounts/authorize"
TOKEN = ISSUER + "/api/accounts/oauth/token"
DISCOVERY = ISSUER + "/.well-known/openid-configuration"
RESOURCE = "https://api.openai.com/v1"
REDIRECT = "http://127.0.0.1:1455/auth/callback"
NEW_CLIENT = "dynamic_agent_client"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPE = "openid profile email offline_access resource.invoke " + PLAN_SCOPE
FILE_NAME = "chatgpt-auth.json"
PENDING_S = 1800
REFRESH_EARLY_S = 300
TIMEOUT_S = 15
# errors-and-recovery.md: the session is over and only a new sign-in helps.
_DEAD = {"invalid_grant", "invalid_refresh_token", "token_expired", "refresh_token_expired",
         "refresh_token_invalidated", "refresh_token_reused"}


class AuthError(Exception):
    """str() is safe to show: it never holds a token."""


def _path(state_dir):
    return os.path.join(state_dir, FILE_NAME)


@contextlib.contextmanager
def _locked(state_dir):
    with open(_path(state_dir) + ".lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield consent.read_json(_path(state_dir))


def _save(state_dir, data):
    consent.write_private(_path(state_dir), data)


def _b64(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _unb64(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def start(state_dir, another=False, now=None):
    """Begin a sign-in; returns the address to open in a browser. `another`: not the account
    used before, which needs a registration of its own."""
    now = time.time() if now is None else now
    verifier = secrets.token_urlsafe(64)
    with _locked(state_dir) as data:
        data.setdefault("host_id", f"urn:uuid:{uuid.uuid4()}")
        client = NEW_CLIENT if another else data.get("client_id") or NEW_CLIENT
        data["pending"] = {"state": secrets.token_urlsafe(32), "nonce": secrets.token_urlsafe(32),
                           "verifier": verifier, "client_id": client, "at": now}
        _save(state_dir, data)
    query = {"client_id": client, "ext_agent_host_id": data["host_id"], "response_type": "code",
             "redirect_uri": REDIRECT, "scope": SCOPE, "resource": RESOURCE,
             "state": data["pending"]["state"], "nonce": data["pending"]["nonce"],
             "code_challenge_method": "S256",
             "code_challenge": _b64(hashlib.sha256(verifier.encode()).digest())}
    if client == NEW_CLIENT:
        query["agent_name_hint"] = "diy-key"
    elif data.get("email"):
        query["login_hint"] = data["email"]
    return AUTHORIZE + "?" + urlparse.urlencode(query)


def _post(url, form):
    try:
        resp = requests.post(url, data=form, timeout=TIMEOUT_S, allow_redirects=False)
    except requests.RequestException:
        raise AuthError("OpenAI didn't answer") from None
    try:
        body = resp.json()
    except ValueError:
        body = {}
    if resp.status_code != 200 or not isinstance(body, dict):
        error = body.get("error") if isinstance(body, dict) else ""
        code = error.get("code") if isinstance(error, dict) else error
        failure = AuthError(f"OpenAI refused ({code or resp.status_code})")
        failure.code = str(code or "")
        raise failure
    return body


def _get_json(url):
    try:
        resp = requests.get(url, timeout=TIMEOUT_S, allow_redirects=False)
        resp.raise_for_status()
        return resp.json()
    except (requests.RequestException, ValueError):
        raise AuthError("OpenAI didn't answer") from None


def _verify_id_token(token, client_id, nonce, now):
    """The ID token's claims, after checking OpenAI signed it for this sign-in."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding, rsa
    bad = AuthError("OpenAI's answer could not be verified; try again")
    try:
        head, body, signature = str(token).split(".")
        header, claims = json.loads(_unb64(head)), json.loads(_unb64(body))
        # Fixed, not read from the token: a forged one could name a weaker algorithm.
        if header.get("alg") != "RS256":
            raise bad
        jwks_uri = str(_get_json(DISCOVERY).get("jwks_uri") or "")
        if not jwks_uri.startswith(ISSUER + "/"):
            raise bad
        key = next(k for k in _get_json(jwks_uri)["keys"]
                   if k.get("kid") == header.get("kid") and k.get("kty") == "RSA")
        numbers = rsa.RSAPublicNumbers(int.from_bytes(_unb64(key["e"]), "big"),
                                       int.from_bytes(_unb64(key["n"]), "big"))
        numbers.public_key().verify(_unb64(signature), f"{head}.{body}".encode(),
                                    padding.PKCS1v15(), hashes.SHA256())
    except (InvalidSignature, StopIteration, KeyError, TypeError, ValueError):
        raise bad from None
    audience = claims.get("aud")
    audience = audience if isinstance(audience, list) else [audience]
    if str(claims.get("iss") or "").rstrip("/") != ISSUER or client_id not in audience or \
            not claims.get("sub") or float(claims.get("exp") or 0) < now - 60 or \
            not hmac.compare_digest(str(claims.get("nonce") or ""), nonce):
        raise bad
    return claims


def _tokens(body, now):
    if not body.get("access_token") or not body.get("refresh_token"):
        raise AuthError("OpenAI sent no usable sign-in")
    return {"access_token": body["access_token"], "refresh_token": body["refresh_token"],
            "expires_at": now + float(body.get("expires_in") or 3600)}


def finish(state_dir, address, now=None):
    """Complete a sign-in from the address the browser ended up on."""
    now = time.time() if now is None else now
    parts = urlparse.urlsplit(str(address or "").strip())
    query = {k: v[0] for k, v in urlparse.parse_qs(parts.query).items()}
    if "state" not in query:
        raise AuthError("Paste the whole address; it starts with " + REDIRECT)
    with _locked(state_dir) as data:
        pending = data.get("pending") or {}
        if not pending or now - float(pending.get("at") or 0) > PENDING_S:
            raise AuthError("This sign-in has expired; start again")
        if not hmac.compare_digest(query["state"], pending["state"]):
            raise AuthError("That address is from another sign-in; start again")
        if query.get("error") or not query.get("code"):
            raise AuthError("ChatGPT didn't give permission")
        client = query.get("client_id") or pending["client_id"]
        if client == NEW_CLIENT or pending["client_id"] not in (NEW_CLIENT, client):
            raise AuthError("OpenAI didn't finish registering diy-key; start again")
        # A code works once, whatever the outcome.
        data.pop("pending")
        _save(state_dir, data)
        body = _post(TOKEN, {"grant_type": "authorization_code", "client_id": client,
                             "code": query["code"], "code_verifier": pending["verifier"],
                             "redirect_uri": REDIRECT, "resource": RESOURCE})
        claims = _verify_id_token(body.get("id_token"), client, pending["nonce"], now)
        if PLAN_SCOPE not in str(body.get("scope") or "").split():
            raise AuthError("Signed in, but without permission to use your ChatGPT plan")
        if data.get("client_id") == client and data.get("subject") not in (None, claims["sub"]):
            raise AuthError("That is another ChatGPT account; choose Use another account")
        data.update(_tokens(body, now), client_id=client, subject=claims["sub"],
                    email=str(claims.get("email") or ""))
        _save(state_dir, data)
    return public(state_dir)


def access_token(state_dir, now=None):
    """A working access token, refreshed when it is about to run out."""
    now = time.time() if now is None else now
    data = consent.read_json(_path(state_dir))
    if data.get("access_token") and data.get("expires_at", 0) - now > REFRESH_EARLY_S:
        return data["access_token"]
    with _locked(state_dir) as data:
        if not data.get("refresh_token"):
            raise AuthError("Sign in with ChatGPT again")
        if data.get("expires_at", 0) - now > REFRESH_EARLY_S:
            return data["access_token"]  # the other process refreshed it while we waited
        try:
            body = _post(TOKEN, {"grant_type": "refresh_token", "client_id": data["client_id"],
                                 "refresh_token": data["refresh_token"], "resource": RESOURCE})
        except AuthError as e:
            if getattr(e, "code", "") in _DEAD:
                for key in ("access_token", "refresh_token", "expires_at"):
                    data.pop(key, None)
                _save(state_dir, data)
                raise AuthError("Sign in with ChatGPT again") from None
            if data.get("access_token") and data["expires_at"] > now:
                return data["access_token"]
            raise
        data.update(_tokens(body, now))
        _save(state_dir, data)
        return data["access_token"]


def sign_out(state_dir):
    """Forget the tokens. Returns whether OpenAI confirmed the session is closed."""
    with _locked(state_dir) as data:
        token, confirmed = data.get("refresh_token"), True
        if token:
            try:
                url = str(_get_json(DISCOVERY).get("revocation_endpoint") or "")
                confirmed = url.startswith(ISSUER + "/") and requests.post(
                    url, data={"token": token, "token_type_hint": "refresh_token",
                               "client_id": data["client_id"]},
                    timeout=TIMEOUT_S, allow_redirects=False).status_code == 200
            except (AuthError, requests.RequestException):
                confirmed = False
        # OpenAI wants the registration reused when the same account signs in again.
        _save(state_dir, {k: data[k] for k in ("host_id", "client_id", "subject", "email")
                          if k in data})
    return confirmed


def public(state_dir):
    data = consent.read_json(_path(state_dir))
    return {"signed_in": bool(data.get("refresh_token")), "email": data.get("email") or ""}
