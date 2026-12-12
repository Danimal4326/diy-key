# SPDX-License-Identifier: AGPL-3.0-or-later
"""enhanceImage: Face Enhance for single faces and groups."""
import logging
import os
import re
import requests
from diykey.ai import clip_fetch
from diykey.ai import face_enhance

from diykey.ai.handlers import common as handler_common
from diykey.protocol.ucp4 import flags as feature_flags
from diykey.protocol.ucp4 import state as ucp4_state

log = logging.getLogger("diykey.ucp4")


def _handle_enhance_image(console_host, mac_nosep, body):
    """enhanceImage: fetch reqUrl (the face JPEG), enhance it, upload to resUrl.

    The upload is the firmware's upload_image (aikey-fw 2.2.8 syswrapper.sh:3716-3735):
    multipart file + camera + type=face + smartDetectObject, which Protect's
    /aiprocessors/image/enhanced requires (400 without smartDetectObject, type != face or no
    file: M/761379:150-170). Like the firmware, the original goes up when enhancement is off or
    fails (syswrapper.sh:1623-1628) -- face_enhance.enhance already returns it on failure."""
    body = body or {}
    req_url, obj = body.get("reqUrl"), body.get("smartDetectObject")
    res_url = body.get("resUrl") or "/internal/aiprocessors/image/enhanced"
    if not req_url or not obj or not ucp4_state.STATE_DIR:
        log.warning("enhanceImage without reqUrl/smartDetectObject (or state dir): %s", body)
        return
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", str(body.get("imageId") or obj))
    got = _fetch_and_enhance(console_host, mac_nosep, req_url, name)
    if not got:
        return
    original, jpeg = got
    files = {
        "file": (f"{name}.jpg", jpeg, "image/jpeg"),
        "camera": (None, str(body.get("camera") or "")),
        "type": (None, "face", "text/plain"),
        "smartDetectObject": (None, str(obj), "text/plain"),
    }
    _post_enhanced("enhanceImage", f"object={obj}", console_host, mac_nosep, res_url, files,
                   original, jpeg)


def _fetch_and_enhance(console_host, mac_nosep, req_url, name):
    """(original, jpeg) for the face image at req_url, or None when the fetch fails."""
    path = os.path.join(ucp4_state.STATE_DIR, "clips", "enhance", f"{name}.jpg")
    if not clip_fetch.fetch_image(handler_common._abs_url(console_host, req_url), handler_common._callback_headers(mac_nosep),
                                  (ucp4_state.CERT_PATH, ucp4_state.KEY_PATH), path):
        return None
    try:
        with open(path, "rb") as f:
            original = f.read()
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    jpeg = face_enhance.enhance(original) if feature_flags._enabled(os.environ, "DIYKEY_FACE_ENHANCE") \
        else original
    return original, jpeg


def _post_enhanced(kind, ident, console_host, mac_nosep, res_url, files, original, jpeg):
    url = handler_common._abs_url(console_host, res_url)
    try:
        resp = requests.post(url, headers=handler_common._callback_headers(mac_nosep), files=files,
                             cert=(ucp4_state.CERT_PATH, ucp4_state.KEY_PATH), verify=False, timeout=15)
        log.info("%s %s %s (%s, %d -> %d bytes): POST %s -> %s: %s", kind, handler_common._result_ids(res_url),
                 ident, "enhanced" if jpeg is not original else "original", len(original),
                 len(jpeg), url, resp.status_code, resp.text[:300])
    except requests.RequestException as e:
        log.warning("%s %s: POST %s failed: %r", kind, handler_common._result_ids(res_url), url, e)


def _handle_enhance_image_group(console_host, mac_nosep, body):
    """enhanceImageGroup: the face-group portrait variant of enhanceImage.

    Firmware download_image_to_enhance_group_from_json (aikey-fw 2.2.8 syswrapper.sh:1672-1704)
    reads reqUrl, resUrl, smartDetectObjectGroup and imageUpdatedAt, downloads reqUrl and
    upload_image_group (SW:3747-3780) posts multipart file + imageUpdatedAt + type=face +
    smartDetectObjectGroup. No camera and no smartDetectObject (the single-object route needs
    both, M/761379:150-170). imageUpdatedAt is echoed verbatim so Protect can tell whether the
    group's image changed while we worked. The original goes up when enhancement is off or
    fails, as for enhanceImage (SW:1884-1888). Protect 7.3.70 has no dispatcher for this
    action (not found in M); it exists in the firmware, so it is handled for a newer Protect."""
    body = body or {}
    req_url, group = body.get("reqUrl"), body.get("smartDetectObjectGroup")
    res_url = body.get("resUrl")
    if not req_url or not group or not res_url or not ucp4_state.STATE_DIR:
        log.warning("enhanceImageGroup without reqUrl/resUrl/smartDetectObjectGroup (or state "
                    "dir): %s", body)
        return
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", f"group-{group}")
    got = _fetch_and_enhance(console_host, mac_nosep, req_url, name)
    if not got:
        return
    original, jpeg = got
    files = {
        "file": (f"{name}.jpg", jpeg, "image/jpeg"),
        "imageUpdatedAt": (None, str(body.get("imageUpdatedAt") if
                                     body.get("imageUpdatedAt") is not None else "")),
        "type": (None, "face", "text/plain"),
        "smartDetectObjectGroup": (None, str(group), "text/plain"),
    }
    _post_enhanced("enhanceImageGroup", f"group={group}", console_host, mac_nosep, res_url,
                   files, original, jpeg)
