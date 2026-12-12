# SPDX-License-Identifier: AGPL-3.0-or-later
"""What every AI task handler needs to post its result back to the console."""
import re
from diykey.protocol.ucp4 import state as ucp4_state


def _callback_headers(mac_nosep):
    return {
        "x-ident": mac_nosep.upper(),
        "x-type": "UP-AI-KEY",
        "x-sysid": "0xa5f0",
    }


def _abs_url(console_host, url):
    """A console-relative callback URL made absolute on the internal API port."""
    return url if url.startswith("http") else \
        f"https://{console_host}:{ucp4_state.CONSOLE_INTERNAL_API_PORT}{url}"


def _result_ids(res_url=None, event=None):
    """'task=<id> event=<id>' for a result POST log line, '-' for what is not known."""
    # Of Protect's result routes only descriptions/:taskId and embeddings/:taskId name the task.
    m = re.search(r"/(?:descriptions|embeddings)/([^/?#]+)", str(res_url or ""))
    return f"task={m.group(1) if m else '-'} event={event or '-'}"
