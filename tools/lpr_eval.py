# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure licence-plate reading on a labelled photo set, the way the key sees plates.

Each photo becomes one passing vehicle: a few frames with the plate at different sizes, blur and
JPEG loss, as from a camera clip. Every method reads the same frames, so the numbers compare
the reading, not the luck of the sample.

The photo sets use OpenALPR's benchmark layout (https://github.com/openalpr/benchmarks,
endtoend/<region>/): <name>.jpg next to <name>.txt holding "<file> <x> <y> <w> <h> <plate>".

Methods: baseline (the best single read), fused (all frames fused into one plate) and known
(fused, with the key's memory of plates it has sent). With --visits N every vehicle passes N
times, all vehicles once before any comes again, so the memory fills as it would on a key; the
numbers are given per visit.

  python3 tools/lpr_eval.py --data <benchmarks>/endtoend/us --data <benchmarks>/endtoend/eu
  python3 tools/lpr_eval.py ... --method baseline --method fused --frames 4 --seed 1
  python3 tools/lpr_eval.py ... --method fused --method known --visits 5
"""
import argparse
import collections
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import zlib

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from diykey.ai import lpr  # noqa: E402

COORD_END = 1000


def load_set(folder):
    """[(image path, (x, y, w, h), plate)] from an OpenALPR-style folder."""
    out = []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".txt"):
            continue
        parts = open(os.path.join(folder, name), encoding="utf-8").read().split()
        if len(parts) < 6:
            continue
        plate = re.sub(r"[^A-Z0-9]", "", parts[5].upper())
        path = os.path.join(folder, parts[0])
        if plate and os.path.exists(path):
            out.append((path, tuple(int(v) for v in parts[1:5]), plate))
    return out


def degrade(img, plate_w, target_w, rng):
    """The photo as one camera frame with the plate `target_w` pixels wide."""
    s = min(1.0, target_w / max(plate_w, 1))
    frame = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img.copy()
    if rng.random() < 0.6:
        k = rng.choice((3, 5))
        frame = cv2.GaussianBlur(frame, (k, k), rng.uniform(0.4, 1.2))
    if rng.random() < 0.3:  # motion blur along the direction of travel
        k = rng.choice((5, 7, 9))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        frame = cv2.filter2D(frame, -1, kernel)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 85)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), s


def vehicle_coord(box, s, fw, fh):
    """A vehicle-sized box around the plate, in Protect's 0..1000 frame coordinates."""
    x, y, w, h = (v * s for v in box)
    x0, y0 = max(0.0, x - 1.6 * w), max(0.0, y - 2.6 * h)
    x1, y1 = min(fw, x + 2.6 * w), min(fh, y + 2.0 * h)
    return [x0 * COORD_END / fw, y0 * COORD_END / fh, (x1 - x0) * COORD_END / fw,
            (y1 - y0) * COORD_END / fh]


def track(item, frames, rng):
    """(frames {ts: BGR}, vehicle_meta) for one simulated passing vehicle."""
    path, box, _ = item
    img = cv2.imread(path)
    base = rng.uniform(40, 150)
    out, meta = {}, []
    for i in range(frames):
        target = base * (0.75 + 0.15 * i) * rng.uniform(0.9, 1.1)
        frame, s = degrade(img, box[2], target, rng)
        ts = 1_000 + 200 * i
        fh, fw = frame.shape[:2]
        out[ts] = frame
        meta.append({"ts": ts, "roi": {"trackerId": 7, "objectType": "vehicle",
                                        "coord": vehicle_coord(box, s, fw, fh)}})
    return out, meta


_reads = {}


def cached_reader(crop):
    """lpr._fusion_reader, once per crop: fused and known read the same frames."""
    key = hashlib.sha1(crop.tobytes() + str(crop.shape).encode()).hexdigest()
    if key not in _reads:
        _reads[key] = lpr._fusion_reader(crop)
    return _reads[key]


def read(method, frames, meta, state_dir=None):
    """The plate a method reports for the track, and its confidence 0-100, or (None, None)."""
    if method == "baseline":
        os.environ.pop("DIYKEY_LPR_FUSION", None)
        res = lpr.build_lpr("cam", "evt", frames, meta)
    else:
        res = lpr.build_lpr("cam", "evt", frames, meta, fusion_reader=cached_reader,
                            state_dir=state_dir if method == "known" else None)
    if not res:
        return None, None
    a = res[0]["lprAttrs"].get("7") or {}
    tc = (a.get("topKCandidate") or [{}])[0]
    return a.get("matchedName"), tc.get("confidence")


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", action="append", required=True, help="an OpenALPR-style folder")
    ap.add_argument("--method", action="append", choices=("baseline", "fused", "known"))
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--visits", type=int, default=1, help="times each vehicle passes")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--json", help="write per-plate results here")
    args = ap.parse_args()
    methods = args.method or ["baseline"]
    # Every pass is a new event at the same spot: the parked-car pause would skip them.
    os.environ.update({"DIYKEY_LPR_COOLDOWN_MIN": "0", "DIYKEY_LPR_KNOWN": "1"})
    memory = tempfile.TemporaryDirectory()
    sets = [(os.path.basename(os.path.normpath(f)), load_set(f)) for f in args.data]
    rows, stats = [], {m: collections.defaultdict(collections.Counter) for m in methods}
    for visit in range(args.visits):
        for region, items in sets:
            for item in items:
                name = os.path.basename(item[0])
                tag = f"{args.seed}:{name}" if visit == 0 else f"{args.seed}:{visit}:{name}"
                frames, meta = track(item, args.frames, random.Random(zlib.crc32(tag.encode())))
                row = {"file": name, "region": region, "truth": item[2], "visit": visit + 1}
                for m in methods:
                    got, conf = read(m, frames, meta, memory.name)
                    key = region if args.visits == 1 else f"{region} {visit + 1}"
                    count(stats[m][key], got, item[2])
                    row[m] = {"read": got, "conf": conf}
                rows.append(row)
    print(f"{'method':<9} {'set':<6} {'plates':>6} {'exact':>7} {'wrong':>7} {'none':>7} {'CER':>6}")
    for m in methods:
        for region, c in sorted(stats[m].items(), key=lambda kv: (kv[0].split()[0],
                                                                  len(kv[0]), kv[0])):
            n = c["plates"]
            print(f"{m:<9} {region:<6} {n:>6} {c['exact'] / n:>7.1%} {c['wrong'] / n:>7.1%} "
                  f"{c['none'] / n:>7.1%} {c['errors'] / c['chars']:>6.1%}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)
    memory.cleanup()


def count(c, got, truth):
    c["plates"] += 1
    if got is None:
        c["none"] += 1
    elif got == truth:
        c["exact"] += 1
    else:
        c["wrong"] += 1
    c["chars"] += len(truth)
    c["errors"] += edit_distance(got or "", truth)


if __name__ == "__main__":
    main()
