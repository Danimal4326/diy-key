# SPDX-License-Identifier: AGPL-3.0-or-later
"""More frames of each vehicle for fused plate reads, taken where the plate is large and sharp.

Protect's vehicleMeta places a vehicle at only a few moments of an event, so the plate reader
sees a few frames of it, often with motion blur. A fused read (plate_fusion) gains from every
good frame, so with fusion on the key also reads frames between those moments: the vehicle's
box is interpolated along its track, frames where the box is large are decoded from the clip,
and the sharpest of them, spread out in time, go to the reader. Caps on the candidates, the
frames kept and the decoding time bound the extra work.
"""
import bisect
import logging
import os
import time

from diykey.ai import clip_fetch

log = logging.getLogger("diykey.lpr")

DEFAULT_FRAMES = 6         # extra frames read per vehicle
STEP_MS = 100              # spacing of the candidate frames
HOLD_MS = 300              # how far past a track's first and last box frames are taken
LARGE = 0.6                # of the track's largest box area: smaller boxes are farther away
CANDIDATES_PER_FRAME = 4   # candidates decoded per frame kept
MIN_GAP_MS = 150           # between frames kept: neighbours share each other's blur
MARGIN = 0.15              # around a box Protect gave, as lpr.CROP_MARGIN
# A box between or past Protect's is a guess, so its crop grows with the distance in time.
MARGIN_PER_S = 0.5
MAX_MARGIN = 0.5
MIN_CROP_PX = 16
SHARP_WIDTH = 256          # crops are measured at one width, so their sizes compare
DECODE_BUDGET_S = 3.0      # per event; the frames decoded by then are used


def frame_count(env=None):
    """DIYKEY_LPR_FUSION_FRAMES: extra frames read per vehicle; 0 reads Protect's frames only."""
    env = os.environ if env is None else env
    try:
        return max(0, int(str(env.get("DIYKEY_LPR_FUSION_FRAMES", "")).strip() or DEFAULT_FRAMES))
    except ValueError:
        return DEFAULT_FRAMES


def tracks(points):
    """{tracker id (int): [(ms, coord)] in time order, one box per ms} from (ms, tracker id,
    coord [x, y, w, h] 0..1000) points; points without a usable id or box are left out."""
    out = {}
    for ms, tid, coord in points:
        try:
            tid, ms = int(tid), int(float(ms))
            coord = [float(v) for v in coord[:4]]
        except (TypeError, ValueError):
            continue
        if len(coord) == 4:
            out.setdefault(tid, {})[ms] = coord
    return {tid: sorted(boxes.items()) for tid, boxes in out.items()}


def _area(coord):
    return max(0.0, coord[2]) * max(0.0, coord[3])


def box_at(path, ms):
    """(box, ms to the nearest box Protect gave) on a track: linear between its boxes, the end
    box held before the first and after the last."""
    if ms <= path[0][0]:
        return list(path[0][1]), path[0][0] - ms
    if ms >= path[-1][0]:
        return list(path[-1][1]), ms - path[-1][0]
    i = bisect.bisect_right([t for t, _ in path], ms)
    (t0, c0), (t1, c1) = path[i - 1], path[i]
    f = (ms - t0) / (t1 - t0)
    return [a + (b - a) * f for a, b in zip(c0, c1)], min(ms - t0, t1 - ms)


def _near(sorted_ms, ms, tol):
    i = bisect.bisect_left(sorted_ms, ms - tol)
    return i < len(sorted_ms) and sorted_ms[i] <= ms + tol


def plan(paths, taken_ms, per_vehicle):
    """{tracker: [(ms, box, crop margin)]}: each track's candidate frames, every STEP_MS where
    its box is at least LARGE of its largest, skipping moments already grabbed (taken_ms), at
    most per_vehicle * CANDIDATES_PER_FRAME of them spread over the track."""
    out = {}
    if per_vehicle <= 0:
        return out
    taken = sorted(int(t) for t in taken_ms)
    cap = per_vehicle * CANDIDATES_PER_FRAME
    for tid, path in paths.items():
        if not path:
            continue
        biggest = max(_area(c) for _, c in path)
        if biggest <= 0:
            continue
        cands, t = [], path[0][0] - HOLD_MS
        while t <= path[-1][0] + HOLD_MS:
            box, dt = box_at(path, t)
            if _area(box) >= LARGE * biggest and not _near(taken, t, STEP_MS // 2):
                cands.append((t, box, min(MAX_MARGIN, MARGIN + MARGIN_PER_S * dt / 1000)))
            t += STEP_MS
        if len(cands) > cap:
            cands = [cands[round(i * (len(cands) - 1) / (cap - 1))] for i in range(cap)]
        if cands:
            out[tid] = cands
    return out


def crop(frame, coord, margin):
    """(crop, (x0, y0) of the crop in the frame) for a 0..1000 box grown by margin on each side,
    or None when the crop is under MIN_CROP_PX."""
    fh, fw = frame.shape[:2]
    x, y, w, h = (float(v) * s / 1000 for v, s in zip(coord[:4], (fw, fh, fw, fh)))
    x0, y0 = max(0, int(x - w * margin)), max(0, int(y - h * margin))
    x1, y1 = min(fw, int(x + w * (1 + margin))), min(fh, int(y + h * (1 + margin)))
    if x1 - x0 < MIN_CROP_PX or y1 - y0 < MIN_CROP_PX:
        return None
    return frame[y0:y1, x0:x1].copy(), (x0, y0)


def sharpness(img):
    """Variance of the Laplacian at SHARP_WIDTH wide: higher is sharper. A small crop is
    enlarged to that width and so scores lower, as its plate also reads worse."""
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape[:2]
    if w != SHARP_WIDTH:
        gray = cv2.resize(gray, (SHARP_WIDTH, max(1, round(h * SHARP_WIDTH / w))),
                          interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def pick(cands, n, min_gap=MIN_GAP_MS):
    """The n sharpest candidates ({ms, sharp, ...}), no two closer than min_gap ms, in time
    order."""
    chosen = []
    for c in sorted(cands, key=lambda c: -c["sharp"]):
        if len(chosen) >= n:
            break
        if all(abs(c["ms"] - o["ms"]) >= min_gap for o in chosen):
            chosen.append(c)
    return sorted(chosen, key=lambda c: c["ms"])


def collect(clip_path, start_ms, planned, per_vehicle, read=None, budget_s=DECODE_BUDGET_S):
    """{tracker: [{ms, crop, origin, shape, coord, sharp}]}: the per_vehicle sharpest planned
    frames of each track, cropped to its box. shape is the frame's (height, width). read:
    callable like clip_fetch.read_frames (tests)."""
    read = read or clip_fetch.read_frames
    wanted = {}
    for tid, cands in planned.items():
        for ms, coord, margin in cands:
            wanted.setdefault(ms, []).append((tid, coord, margin))
    found = {}
    for ms, frame in read(clip_path, start_ms, sorted(wanted),
                          deadline=time.monotonic() + budget_s):
        for tid, coord, margin in wanted.get(ms, ()):
            c = crop(frame, coord, margin)
            if c is None:
                continue
            found.setdefault(tid, []).append({"ms": ms, "crop": c[0], "origin": c[1],
                                              "shape": frame.shape[:2], "coord": coord,
                                              "sharp": sharpness(c[0])})
    return {tid: pick(cands, per_vehicle) for tid, cands in found.items()}
