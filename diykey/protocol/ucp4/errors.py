# SPDX-License-Identifier: AGPL-3.0-or-later
"""How a ucp4 action fails: the error actions.py and the task handlers raise, and its codes.

Kept apart from actions.py so a handler that refuses a task (speech.py) can raise it without
importing the module that dispatches to it.
"""


class ActionError(Exception):
    """handle_action's way to fail a request: _consume sends it as the response head's
    errorCode/error (ucpv4_send_response's {"errorCode":%d,"error":"%m"} shape)."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


UNKNOWN_ACTION_CODE = -95


# EPERM: a speechToText for a camera outside DIYKEY_STT_CAMERAS.
STT_REFUSED_CODE = -1


# Protect does not read the reply, so the code for a refused body only has to be non-zero.
INVALID_ARGUMENT_CODE = -22


IO_ERROR_CODE = -5  # EIO, errno-style like the codes above
