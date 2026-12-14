# SPDX-License-Identifier: AGPL-3.0-or-later
"""One licence plate from several frames of a vehicle.

The OCR (fast-plate-ocr's CCT models) answers with a probability for every character in each of
a fixed number of slots, left-aligned and padded, and a probability for each plate region. So
frames line up slot by slot: averaging them, weighted, lets a sharp, large plate outvote a blurry
one, where keeping the single best read would trust one frame.

The fused plate is then decoded against the plate formats of the regions the OCR believes in. A
format only wins when it costs little against the unconstrained read, so a vanity or an old plate
the formats don't know stays as read instead of being forced into a legal look-alike.
"""
import itertools
import math
import re

import numpy as np

EPS = 1e-6
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"
# How far below the unconstrained read (sum of log-probabilities) a format may score and still
# win. log(0.2): a format may lean on a character the OCR gave a fifth of the top choice.
FORMAT_MARGIN = math.log(0.2)
# A region the OCR gives at least this probability brings its formats into the decode.
REGION_MIN = 0.25
# Plate lengths for regions without formats. North American plates vary by state and province
# and include vanity plates, and the OCR only knows the country, so they decode with this alone.
LOOSE = ("X{2,8}",)

# National formats with separators removed, as the OCR reads them. Regions not listed decode
# with LOOSE only. Each entry is a pattern: A letter, 9 digit, X either, [..] a set, {m,n} repeat.
FORMATS = {
    "United Kingdom": ("AA99AAA", "A9{1,3}AAA", "AAA9{1,3}A", "A{1,3}9{1,4}", "9{1,4}A{1,3}"),
    "France": ("AA999AA", "9{1,4}A{2,3}9{2}"),
    "Italy": ("AA999AA",),
    "Spain": ("9999[BCDFGHJKLMNPRSTVWXYZ]{3}", "A{1,2}9999A{1,2}"),
    "Germany": ("A{1,3}A{1,2}9{1,4}", "A{1,3}A{1,2}9{1,3}[EH]"),
    "Netherlands": ("AA9999", "9999AA", "99AA99", "AA99AA", "AAAA99", "99AAAA", "99AAA9",
                    "9AAA99", "AA999A", "A999AA", "AAA99A", "A99AAA", "9AA999", "999AA9"),
    "Belgium": ("9AAA999", "AAA999"),
    "Portugal": ("AA9999", "9999AA", "99AA99", "AA99AA"),
    "Poland": ("AAX{5}", "AAAX{4,5}"),
    "Switzerland": ("AA9{1,6}",),
    "Austria": ("A{1,2}X{3,6}",),
    "Sweden": ("AAA99X",),
    "Norway": ("AA99999",),
    "Denmark": ("AA99999",),
    "Finland": ("A{2,3}9{1,3}",),
    "Ireland": ("99A{1,2}9{1,6}", "999A{1,2}9{1,6}"),
    "Czech Republic": ("9AX9999",),
    "Slovakia": ("AA999AA",),
    "Hungary": ("AAA999", "AAAA999"),
    "Romania": ("A{1,2}99AAA", "A999AAA"),
    "Greece": ("AAA9999",),
    "Lithuania": ("AAA999",),
    "Latvia": ("AA9999",),
    "Estonia": ("999AAA",),
    "Luxembourg": ("AA9999",),
}

_TOKEN = re.compile(r"(\[[A-Z0-9-]+\]|[A9X])(?:\{(\d+)(?:,(\d+))?\})?")
_CLASS = {"A": LETTERS, "9": DIGITS, "X": LETTERS + DIGITS}


def _expand(spec):
    """"0-9A-HJ" -> "0123456789ABCDEFGHJ"."""
    out, i = "", 0
    while i < len(spec):
        if i + 2 < len(spec) and spec[i + 1] == "-":
            out += "".join(chr(c) for c in range(ord(spec[i]), ord(spec[i + 2]) + 1))
            i += 3
        else:
            out += spec[i]
            i += 1
    return out


def templates(pattern):
    """Every fixed-length template a pattern stands for: a list of allowed-character strings."""
    parts, pos = [], 0
    for m in _TOKEN.finditer(pattern):
        if m.start() != pos:
            raise ValueError(f"bad plate pattern {pattern!r} at {pos}")
        pos = m.end()
        cls, lo, hi = m.group(1), m.group(2), m.group(3)
        chars = _expand(cls[1:-1]) if cls.startswith("[") else _CLASS[cls]
        lo = int(lo) if lo else 1
        hi = int(hi) if hi else lo
        parts.append([[chars] * n for n in range(lo, hi + 1)])
    if pos != len(pattern):
        raise ValueError(f"bad plate pattern {pattern!r} at {pos}")
    return [sum(combo, []) for combo in itertools.product(*parts)]


_CACHE = {}


def _compiled(patterns, alphabet):
    """Templates as index arrays into the alphabet, cached per pattern set."""
    key = (patterns, alphabet)
    if key not in _CACHE:
        index = {c: i for i, c in enumerate(alphabet)}
        out = []
        for p in patterns:
            for t in templates(p):
                out.append([np.array([index[c] for c in cls if c in index]) for cls in t])
        _CACHE[key] = out
    return _CACHE[key]


def fuse(reads):
    """reads: [(probs (slots, vocab), region probs or None, weight)] -> (log-probs, region probs).

    A weighted mean of the probabilities per slot, as log-probabilities, and of the region
    probabilities. A mean rather than a product of the frames' beliefs: with a product one blurred
    frame that doubts the right character vetoes what the sharp frames agree on (measured: it
    halved the plates read)."""
    reads = [r for r in reads if r[2] > 0]
    if not reads:
        raise ValueError("no reads to fuse")
    w = np.array([r[2] for r in reads], dtype=np.float64)
    mean = sum(wi * np.asarray(r[0], dtype=np.float64) for wi, r in zip(w, reads)) / w.sum()
    logp = np.log(mean + EPS)
    regions = [(wi, np.asarray(r[1], dtype=np.float64)) for wi, r in zip(w, reads) if r[1] is not None]
    region = (sum(wi * p for wi, p in regions) / sum(wi for wi, _ in regions)) if regions else None
    return logp, region


def _best(logp, tmpl, pad_i):
    """(score, char indices) of the best plate a template allows."""
    n = len(tmpl)
    if n > logp.shape[0]:
        return -math.inf, None
    idx = [cls[np.argmax(logp[i, cls])] for i, cls in enumerate(tmpl)]
    score = sum(logp[i, c] for i, c in enumerate(idx)) + logp[n:, pad_i].sum()
    return float(score), idx


def decode(logp, alphabet, pad, region=None, region_names=None, formats=None):
    """The plate a fused read stands for.

    Returns {text, conf, min_conf, score, region, formatted}: conf is the geometric-mean
    probability of the plate's characters, min_conf its least certain one, score the plate's
    log-probability (rate), formatted whether a national format chose it."""
    formats = FORMATS if formats is None else formats
    pad_i = alphabet.index(pad)
    loose_score, loose_idx = max((_best(logp, t, pad_i) for t in _compiled(LOOSE, alphabet)),
                                 key=lambda s: s[0])
    choice, chosen_region, formatted = loose_idx, None, False
    if region is not None and region_names:
        order = np.argsort(region)[::-1]
        best_fmt = (-math.inf, None, None)
        for r in order:
            if region[r] < REGION_MIN:
                break
            name = region_names[r]
            if name not in formats:
                continue
            for t in _compiled(formats[name], alphabet):
                s, idx = _best(logp, t, pad_i)
                if s > best_fmt[0]:
                    best_fmt = (s, idx, name)
        if best_fmt[1] is not None and best_fmt[0] - loose_score >= FORMAT_MARGIN:
            choice, chosen_region, formatted = best_fmt[1], best_fmt[2], best_fmt[1] != loose_idx
        elif region[order[0]] >= REGION_MIN:
            chosen_region = region_names[order[0]]
    if choice is None:
        return None
    return {**_rating(logp, choice, alphabet, pad_i), "region": chosen_region,
            "formatted": formatted}


def _rating(logp, idx, alphabet, pad_i):
    char_lp = np.array([logp[i, c] for i, c in enumerate(idx)])
    return {"text": "".join(alphabet[c] for c in idx),
            "conf": float(np.exp(char_lp.mean())),
            "min_conf": float(np.exp(char_lp.min())),
            "score": float(char_lp.sum() + logp[len(idx):, pad_i].sum())}


def rate(logp, text, alphabet, pad):
    """How well fused slots support a given plate: {text, conf, min_conf, score} as decode
    gives them (score: the sum of log-probabilities, padding included), or None when the plate
    has a character the OCR doesn't know or is longer than its slots."""
    if not text or len(text) > logp.shape[0] or any(c not in alphabet or c == pad for c in text):
        return None
    return _rating(logp, [alphabet.index(c) for c in text], alphabet, alphabet.index(pad))


def weight(det_conf, plate_px):
    """How much one frame's read counts: the detector's confidence, discounted for small plates
    (the OCR resizes every plate to the same input, so a small one is mostly interpolation)."""
    return float(det_conf) * min(1.0, max(0.2, plate_px / 90.0))
