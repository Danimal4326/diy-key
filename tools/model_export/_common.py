# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared steps of the model export scripts: a pinned git checkout, a checksummed download, and
removing the stack traces torch.onnx records in an exported file.

Both exports build from the original projects' published code and weights rather than a
ready-made ONNX file, so the source has to be exactly the one the export was validated with:
the clone is checked out at a full commit hash and every download is compared with its sha256
before it is used. torch.onnx stores each node's Python stack trace, with the builder's
absolute paths, so the file's sha256 would otherwise depend on where it was built.
"""
import hashlib
import os
import subprocess
import sys
import urllib.request

import onnx


def checkout(url, ref, dest):
    """Clone url into dest (once) and check out the full commit hash ref."""
    if not os.path.isdir(os.path.join(dest, ".git")):
        subprocess.run(["git", "clone", "--quiet", url, dest], check=True)
    subprocess.run(["git", "-C", dest, "checkout", "--quiet", ref], check=True)
    head = subprocess.run(["git", "-C", dest, "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    if head != ref:
        sys.exit(f"{dest} is at {head}, expected {ref}")
    return dest


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, dest, digest):
    """Download url to dest unless a file with the right sha256 is already there."""
    if os.path.exists(dest) and sha256(dest) == digest:
        return dest
    print(f"downloading {url}")
    tmp = dest + ".part"
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        for block in iter(lambda: r.read(1 << 20), b""):
            f.write(block)
    got = sha256(tmp)
    if got != digest:
        os.remove(tmp)
        sys.exit(f"{url}: sha256 {got}, expected {digest}")
    os.replace(tmp, dest)
    return dest


def strip_stack_traces(model_path):
    """Remove torch.onnx's per-node stack traces from the ONNX file at model_path, in place."""
    m = onnx.load(model_path)
    for n in m.graph.node:
        keep = [p for p in n.metadata_props if p.key != "pkg.torch.onnx.stack_trace"]
        del n.metadata_props[:]
        n.metadata_props.extend(keep)
    onnx.save(m, model_path)
