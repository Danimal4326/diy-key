# SPDX-License-Identifier: AGPL-3.0-or-later
"""Plates the key has reported, kept per instance, for fused plate reads.

Known plates. Protect groups vehicles by the exact plate text, so a one-character misread of a
car that comes every day makes a second vehicle on the License Plates page. A plate the key has
reported often is likely the one in view again: when a read is one character away from it and
the fused slots give the known plate nearly the read's probability, the known plate is reported.
The probabilities decide, not the string distance alone, so a different car whose plate really
differs in one character keeps its own plate while the OCR is sure of that character. For the
same reason a read too unsure to send alone is sent when it is, or is that close to, a known
plate.

Parked cars. A parked car becomes the event's own vehicle again and again (someone walks past
it, the light changes), and Protect saves the plate onto the vehicle at every event
(saveLicensePlateRecognition, Protect 7.4.114). The same plate at the same spot on the same
camera is sent once per cooldown.

A plate counts as sent once Protect has accepted the result that carries it: until then it is
only held (hold, settle), so a failed upload neither counts towards a known plate nor starts a
parked car's pause.
"""
import contextlib
import json
import logging
import math
import os
import threading
import time

from diykey.ai import plate_fusion
from diykey.core import config

log = logging.getLogger("diykey.lpr")

FILE = "plate_memory.json"
VERSION = 1
MAX_PLATES = 500
MAX_CAMERAS = 16           # per plate
KEEP_MS = 90 * 86400000    # a plate not seen for this long is forgotten
# A plate reported at least this often is known.
KNOWN_MIN = 3
# How far below the read (sum of log-probabilities) a known plate may score and still be
# reported instead. log(0.2): the known plate's differing character may have a fifth of the
# probability the read's character has.
KNOWN_MARGIN = math.log(0.2)
# Boxes overlapping this much (IoU, 0..1000 frame coordinates) are the same spot.
SAME_IOU = 0.5
DEFAULT_COOLDOWN_MIN = 60
# A hold that is never settled (an error between building the result and the upload) lapses.
HOLD_MS = 10 * 60000

_lock = threading.Lock()
# Separate from _lock: hold() runs inside opened(), which holds _lock.
_holds_lock = threading.Lock()
_holds = {}  # event id -> [(plate, camera id, coord, ms)], until settle()


def known_enabled(env=None):
    env = os.environ if env is None else env
    return str(env.get("DIYKEY_LPR_KNOWN", "")).strip().lower() not in ("0", "off", "false", "no")


def cooldown_ms(env=None):
    """DIYKEY_LPR_COOLDOWN_MIN in ms; 0 sends every read."""
    env = os.environ if env is None else env
    raw = str(env.get("DIYKEY_LPR_COOLDOWN_MIN", "")).strip()
    try:
        minutes = float(raw) if raw else DEFAULT_COOLDOWN_MIN
    except ValueError:
        minutes = DEFAULT_COOLDOWN_MIN
    return max(0, int(minutes * 60000))


def _empty():
    return {"version": VERSION, "plates": {}}


def load(state_dir):
    path = os.path.join(state_dir, FILE)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("version") == VERSION and isinstance(data.get("plates"), dict):
            return data
        log.warning("plate memory %s has an unknown format; starting again", path)
    except FileNotFoundError:
        pass
    except (OSError, ValueError, AttributeError) as e:
        log.warning("plate memory %s unreadable (%r); starting again", path, e)
    return _empty()


def save(state_dir, store, now_ms):
    prune(store, now_ms)
    config.atomic_write_json(os.path.join(state_dir, FILE), store)


@contextlib.contextmanager
def opened(state_dir, now_ms):
    """The instance's store, held for one event and saved after it when changed. Held from load
    to save, so two events running alongside don't both send a parked car's plate."""
    with _lock:
        store = load(state_dir)
        before = json.dumps(store, sort_keys=True)
        yield store
        if json.dumps(store, sort_keys=True) != before:
            try:
                save(state_dir, store, now_ms)
            except OSError as e:  # the plate still goes out; only the memory misses it
                log.warning("plate memory not saved: %r", e)


def prune(store, now_ms, max_plates=None):
    """Forget plates not seen for KEEP_MS, then all but max_plates (MAX_PLATES): known plates
    first, then the most recent."""
    max_plates = MAX_PLATES if max_plates is None else max_plates
    plates = store["plates"]
    for text in [t for t, p in plates.items() if now_ms - p.get("last_ms", 0) > KEEP_MS]:
        del plates[text]
    if len(plates) > max_plates:
        keep = sorted(plates, key=lambda t: (plates[t].get("count", 0) >= KNOWN_MIN,
                                             plates[t].get("last_ms", 0)), reverse=True)
        for text in keep[max_plates:]:
            del plates[text]


def known(store, min_count=KNOWN_MIN):
    """{plate: count} of the plates reported at least min_count times."""
    return {t: p["count"] for t, p in store["plates"].items() if p.get("count", 0) >= min_count}


def one_apart(a, b):
    """True when b is a with exactly one character changed, added or removed."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    i = 0
    while i < len(short) and short[i] == long_[i]:
        i += 1
    return short[i:] == long_[i + 1:]


def match(logp, alphabet, pad, read, plates, margin=KNOWN_MARGIN):
    """The known plate to report instead of `read` (plate_fusion.decode's result), rated on the
    fused slots, or None. plates: {plate: count}. Of the plates one character from the read,
    the best-scoring one wins if it scores within margin of the read."""
    best = None
    for text, count in plates.items():
        if not one_apart(read["text"], text):
            continue
        r = plate_fusion.rate(logp, text, alphabet, pad)
        if r is None or r["score"] - read["score"] < margin:
            continue
        if best is None or (r["score"], count) > (best[0]["score"], best[1]):
            best = (r, count)
    return best[0] if best else None


def iou(a, b):
    ax, ay, aw, ah = (float(v) for v in a[:4])
    bx, by, bw, bh = (float(v) for v in b[:4])
    w = min(ax + aw, bx + bw) - max(ax, bx)
    h = min(ay + ah, by + bh) - max(ay, by)
    inter = max(0.0, w) * max(0.0, h)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def recent(store, plate, camera_id, coord, now_ms, cooldown):
    """True when this camera sent the plate at about this spot within the cooldown."""
    if cooldown <= 0 or not coord:
        return False
    seen = ((store["plates"].get(plate) or {}).get("cameras") or {}).get(str(camera_id))
    if not seen or not seen.get("coord"):
        return False
    return 0 <= now_ms - seen.get("last_ms", 0) < cooldown and iou(seen["coord"], coord) >= SAME_IOU


def record(store, plate, camera_id, coord, now_ms):
    """Note a plate the key sends: one more sighting, and where this camera saw it."""
    p = store["plates"].setdefault(plate, {"count": 0, "first_ms": now_ms, "cameras": {}})
    p["count"] = p.get("count", 0) + 1
    p["last_ms"] = now_ms
    cams = p.setdefault("cameras", {})
    cams[str(camera_id)] = {"last_ms": now_ms,
                            "coord": [round(float(v), 1) for v in coord[:4]] if coord else None}
    if len(cams) > MAX_CAMERAS:
        for cam in sorted(cams, key=lambda c: cams[c].get("last_ms", 0))[:len(cams) - MAX_CAMERAS]:
            del cams[cam]


def hold(event_id, plate, camera_id, coord, now_ms):
    """Note a plate an event is about to send; settle() records it once Protect has it."""
    with _holds_lock:
        _holds.setdefault(str(event_id), []).append(
            (plate, str(camera_id), [round(float(v), 1) for v in coord[:4]] if coord else None,
             now_ms))


def held(plate, camera_id, coord, now_ms):
    """True when another event holds this plate from the same spot: it is on its way to Protect,
    so sending it again would be the parked car's repeat."""
    with _holds_lock:
        for event_id in list(_holds):
            _holds[event_id] = [h for h in _holds[event_id] if 0 <= now_ms - h[3] < HOLD_MS]
            if not _holds[event_id]:
                del _holds[event_id]
                continue
            for p, cam, c, _ms in _holds[event_id]:
                if p == plate and cam == str(camera_id) and c and coord and iou(c, coord) >= SAME_IOU:
                    return True
    return False


def settle(state_dir, event_id, accepted, now_ms=None):
    """Record an event's held plates when Protect accepted its result; drop them otherwise."""
    with _holds_lock:
        plates = _holds.pop(str(event_id), [])
    if not (accepted and plates and state_dir):
        return
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    with opened(state_dir, now_ms) as store:
        for plate, camera_id, coord, ms in plates:
            record(store, plate, camera_id, coord, ms)
