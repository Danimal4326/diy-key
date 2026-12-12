# SPDX-License-Identifier: AGPL-3.0-or-later
"""The systemd instance manager lives in diykey/targets/systemd.py. This path stays because
the Linux guide and existing setups run it by path."""
import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from diykey.targets.systemd import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
