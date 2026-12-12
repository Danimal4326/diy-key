# SPDX-License-Identifier: AGPL-3.0-or-later
"""The AI services for summaries: what the page shows of them and the changes it posts
(/api/cloud/...). Keys and sign-ins are stored, never sent back."""
from diykey.ai.cloud import chatgpt_auth
from diykey.ai.cloud import consent
from diykey.ai.cloud import vision


def cloud_view(state_dir):
    """The AI services for the page: choices, sign-in and use so far, never a key or token."""
    out = consent.public(consent.load(state_dir))
    out["chatgpt"].update(chatgpt_auth.public(state_dir))
    for name in consent.SERVICES:
        row = out[name]
        row["connected"] = bool(row["url"] and row["model"]) if name == "other" else \
            bool(row["key_set"] or row.get("signed_in"))
    out["claude"]["model"] = out["claude"]["model"] or vision.CLAUDE_DEFAULT
    out["chatgpt"]["model"] = out["chatgpt"]["model"] or vision.OPENAI_DEFAULT
    out["status"] = vision.status(state_dir)
    return out


def cloud_post(path, body, state_dir):
    """(HTTP status, reply) for the /api/cloud routes."""
    try:
        if path == "/api/cloud":
            consent.update(state_dir, body)
        elif path == "/api/cloud/models":
            name = body.get("service")
            if name not in consent.SERVICES:
                return 400, {"ok": False, "error": "unknown service"}
            return 200, {"ok": True, "models": vision.models(state_dir, name)}
        elif path == "/api/cloud/chatgpt/start":
            return 200, {"ok": True, "url": chatgpt_auth.start(
                state_dir, another=body.get("another") is True)}
        elif path == "/api/cloud/chatgpt/finish":
            chatgpt_auth.finish(state_dir, body.get("address"))
            # A plan has its own model list; the API's default may not be on it.
            found = vision.models(state_dir, "chatgpt")
            chosen = consent.load(state_dir)["chatgpt"]["model"]
            if found and chosen not in {m["id"] for m in found}:
                consent.update(state_dir, {"chatgpt": {"model": found[0]["id"]}})
        elif path == "/api/cloud/chatgpt/signout":
            confirmed = chatgpt_auth.sign_out(state_dir)
            return 200, {"ok": True, "confirmed": confirmed, "cloud": cloud_view(state_dir)}
        else:
            return 404, {"ok": False, "error": "not found"}
    except ValueError as e:
        return 400, {"ok": False, "error": str(e)}
    except (chatgpt_auth.AuthError, vision.CloudError) as e:
        return 409, {"ok": False, "error": str(e), "cloud": cloud_view(state_dir)}
    except OSError as e:
        return 500, {"ok": False, "error": f"cannot save: {e.strerror or e}"}
    return 200, {"ok": True, "cloud": cloud_view(state_dir)}
