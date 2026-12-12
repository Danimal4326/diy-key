# SPDX-License-Identifier: AGPL-3.0-or-later
"""The converter routes: the exporters it offers, its jobs, starting and cancelling one."""
import logging
from diykey.library import converter
from diykey import targets

from diykey.webui import responses

log = logging.getLogger("diykey.webui")


# --- Converter routes (library/converter.py): GET /api/convert/exporters, GET /api/convert/jobs,
# POST /api/convert, POST /api/convert/cancel. do_POST has already checked token and CSRF.
def _convert_ctx(state_dir, environ, platform):
    return {"state_dir": state_dir, "environ": environ,
            "docker": targets.detect(state_dir, environ, platform)["kind"] == "docker"}


def convert_get(handler, path, state_dir, environ, platform):
    """True when path was a converter route (answered)."""
    if path == "/api/convert/exporters":
        responses._json(handler, 200, {"ok": True, "exporters": converter.exporters()})
        return True
    if path == "/api/convert/jobs":
        responses._json(handler, 200, {"ok": True, "jobs": converter.recent(
            n=10, **_convert_ctx(state_dir, environ, platform))})
        return True
    return False


def convert_post(handler, path, state_dir, environ, platform):
    """True when path was a converter route (answered)."""
    if path not in ("/api/convert", "/api/convert/cancel"):
        return False
    body, error = responses._read_body(handler)
    if error:
        responses._json(handler, 413 if "large" in error else 400, {"ok": False, "error": error})
        return True
    ctx = _convert_ctx(state_dir, environ, platform)
    try:
        if path == "/api/convert":
            job = converter.create(body.get("exporter"), body.get("ack") is True, **ctx)
        else:
            job = converter.cancel(body.get("id"), **ctx)
    except converter.JobError as e:
        responses._json(handler, e.status, {"ok": False, "error": str(e)})
        return True
    except OSError as e:
        log.warning("conversion job folder: %s", e)
        responses._json(handler, 500, {"ok": False, "error": f"cannot write the jobs folder: {e}"})
        return True
    responses._json(handler, 200, {"ok": True, "job": job})
    return True
