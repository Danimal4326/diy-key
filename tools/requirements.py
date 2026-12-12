#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Print the requirements in pyproject.toml, core plus the named extras, one per line.

Docker installs from this so its dependency layers only depend on pyproject.toml:
  python tools/requirements.py lpr > /tmp/req.txt && pip install -r /tmp/req.txt
--only-extras leaves the core requirements out.
"""
import argparse
import os
import sys
import tomllib


def requirements(pyproject, extras, only_extras=False):
    with open(pyproject, "rb") as f:
        project = tomllib.load(f)["project"]
    out = [] if only_extras else list(project["dependencies"])
    optional = project.get("optional-dependencies", {})
    for extra in extras:
        if extra not in optional:
            raise SystemExit(f"no extra {extra!r} in {pyproject} (have: {', '.join(sorted(optional))})")
        out += optional[extra]
    return list(dict.fromkeys(out))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("extras", nargs="*")
    ap.add_argument("--only-extras", action="store_true")
    ap.add_argument("--pyproject", default=os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "pyproject.toml"))
    args = ap.parse_args(argv)
    print("\n".join(requirements(args.pyproject, args.extras, args.only_extras)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
