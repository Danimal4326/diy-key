# SPDX-License-Identifier: AGPL-3.0-or-later
"""`python -m diykey` runs the supervisor, the same as `python -m diykey.run_all`."""
import sys

from diykey.run_all import main

if __name__ == "__main__":
    sys.exit(main())
