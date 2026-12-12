# SPDX-License-Identifier: AGPL-3.0-or-later
"""Face restoration for Protect's Faces page "Enhance" (ucp4 enhanceImage).

Protect sends ``enhanceImage`` with ``reqUrl`` (the face crop) and ``resUrl=/internal/
aiprocessors/image/enhanced``; the AI Key POSTs a JPEG back, which Protect stores as-is with
no size limit (dispatchEnhanceImageTaskForObject, saveEnhancedImageForObject, Protect 7.3.74).
The AI Key firmware never fails the task: it uploads the original when enhancement produces
nothing, so ``enhance()`` always returns JPEG bytes, the input unchanged on failure.

Model: GFPGAN v1.3 (TencentARC, Apache-2.0), exported by tools/model_export/export_gfpgan.py:
1x3x512x512 float32 RGB in [-1, 1] in and out. DIYKEY_FACE_ENHANCE_MODEL points at the .onnx;
unset or missing means pass-through. Do NOT swap in CodeFormer (S-Lab License) or GPEN
(non-commercial weights): neither can ship alongside this AGPL project.

GFPGAN only restores faces aligned the way FFHQ is, so this follows facexlib's
FaceRestoreHelper: YuNet's 5 landmarks (DIYKEY_FACE_MODELS, as face_recog uses) -> similarity
warp onto the 512 FFHQ template -> GFPGAN -> inverse warp, pasted with a feathered mask onto
the input upscaled by DIYKEY_FACE_ENHANCE_SCALE. A grey (IR) image stays grey. Without
landmarks the input goes back unchanged.

DIYKEY_FACE_ENHANCE_PROVIDER: "coreml" (default, then CPU), "mlprogram" (CoreML MLProgram,
compiled once into a cache next to the model; far less memory on Apple Silicon) or "cpu".
Sessions load lazily and run under one lock (ucp4 tasks run concurrently); idle_unload
drops them after DIYKEY_IDLE_UNLOAD_MIN unused.
"""
import logging
import os
import threading
import time

import cv2
import numpy as np

from diykey.ai import face_recog

log = logging.getLogger("diykey.face_enhance")

SIZE = 512
JPEG_QUALITY = 95
ENV_MODEL = "DIYKEY_FACE_ENHANCE_MODEL"
ENV_PROVIDER = "DIYKEY_FACE_ENHANCE_PROVIDER"
ENV_SCALE = "DIYKEY_FACE_ENHANCE_SCALE"
PROVIDER_CHOICES = ("coreml", "mlprogram", "cpu")

# facexlib FaceRestoreHelper's 512 FFHQ template, the alignment GFPGAN was trained on. Order:
# image-left eye, image-right eye, nose, image-left mouth corner, image-right mouth corner,
# which is also YuNet's landmark order. Do not reorder: a mirrored order cannot be fitted by a
# similarity and warps the face out of shape.
FFHQ_512 = np.array([
    [192.98138, 239.94708],
    [318.90277, 240.19360],
    [256.63416, 314.01935],
    [201.26117, 371.41043],
    [313.08905, 371.15118],
], dtype=np.float32)
# facexlib fills outside the source with this grey (BGR), not black, before GFPGAN.
BORDER_GREY = (135, 133, 132)

DEFAULT_SCALE = 2.0
MAX_SCALE = 4.0
# Upscaling stops at this output side: past it a 512 face is only being enlarged.
MAX_OUT_SIDE = 1024

# Protect already says the crop is a face, so a low YuNet floor; the best face wins.
DETECT_SCORE = 0.5
# YuNet misses faces that fill the image and places landmarks coarsely on faces of tens of
# pixels, so it looks at the crop with a margin added, enlarged to this side.
DETECT_SIDE = 640
DETECT_PAD = 0.25
UPRIGHT_DEG = 5.0
# Mean |B-G| + |G-R| under which an image counts as greyscale.
GREY_SPREAD = 3.0

_lock = threading.Lock()
_session = None
_load_failed = False
_key = None  # (path, mtime_ns) the current session or failure came from
_detector = None
_detector_key = None  # (path, mtime) the detector or its failure came from
_logged = set()
_last_used = 0.0  # time.monotonic() of the last enhance()


def _warn_once(kind, msg, *args):
    """One log line per failure kind, so a missing model doesn't spam every task."""
    if kind in _logged:
        return
    _logged.add(kind)
    log.warning(msg, *args)


def _model_key():
    """(path, mtime_ns) of the configured model; one os.stat per call. A missing
    file gives mtime None, so the key changes when the file appears."""
    path = os.environ.get(ENV_MODEL, "")
    try:
        return (path, os.stat(path).st_mtime_ns) if path else (path, None)
    except OSError:
        return (path, None)


def _providers(path, avail):
    """onnxruntime providers for DIYKEY_FACE_ENHANCE_PROVIDER (see the module docstring), or
    None for onnxruntime's own default. An unknown value warns once and means "coreml"."""
    choice = os.environ.get(ENV_PROVIDER, "coreml").strip().lower() or "coreml"
    if choice not in PROVIDER_CHOICES:
        _warn_once("provider", "face enhance: %s=%r unknown (want %s); using coreml",
                   ENV_PROVIDER, choice, "/".join(PROVIDER_CHOICES))
        choice = "coreml"
    coreml = "CoreMLExecutionProvider" in avail and choice != "cpu"
    if coreml and choice == "mlprogram":
        return [("CoreMLExecutionProvider", {
            "ModelFormat": "MLProgram", "MLComputeUnits": "ALL",
            "ModelCacheDirectory": os.path.join(os.path.dirname(os.path.abspath(path)),
                                                ".coreml_cache")}),
                "CPUExecutionProvider"]
    providers = [p for p in ("CoreMLExecutionProvider", "CPUExecutionProvider")
                 if p in avail and (coreml or p != "CoreMLExecutionProvider")]
    return providers or None


def _load_session():
    """Lazy ONNX load; caller holds _lock. Returns None when no usable model.
    A failed load is retried only when the model path or its mtime changes, so
    replacing the file (or fixing a missing one) takes effect without a restart."""
    global _session, _load_failed, _key
    key = _model_key()
    if key != _key:
        _key = key
        _session = None
        _load_failed = False
    if _session is not None or _load_failed:
        return _session
    path = key[0]
    if not path or not os.path.isfile(path):
        _warn_once("no_model", "face enhance: no model (%s=%r); returning originals",
                   ENV_MODEL, path)
        _load_failed = True
        return None
    try:
        import onnxruntime as ort
        from diykey.core import config
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = config.torch_threads()
        _session = ort.InferenceSession(path, sess_options=opts, providers=_providers(
            path, ort.get_available_providers()))
        log.info("face enhance: loaded %s (%s)", path, _session.get_providers())
    except Exception as e:  # noqa: BLE001 - any load failure means pass-through
        _warn_once("load", "face enhance: load %s failed: %s", path, e)
        _load_failed = True
        _session = None
    return _session


def _load_detector():
    """YuNet from face_recog's model folder; caller holds _lock. None when unavailable,
    retried when the file appears or changes."""
    global _detector, _detector_key
    path = os.path.join(face_recog.model_dir(), face_recog.YUNET_FILE)
    try:
        key = (path, os.path.getmtime(path))
    except OSError:
        key = (path, None)
    if key == _detector_key:
        return _detector
    _detector_key, _detector = key, None
    if key[1] is None:
        _warn_once("no_detector", "face enhance: no face detector at %s; returning originals",
                   path)
        return None
    try:
        _detector = cv2.FaceDetectorYN.create(path, "", (DETECT_SIDE, DETECT_SIDE),
                                              DETECT_SCORE)
    except Exception as e:  # noqa: BLE001
        _warn_once("detector", "face enhance: load %s failed: %s", path, e)
    return _detector


def output_scale(h, w, env=None):
    """Upscale factor for an h x w input: DIYKEY_FACE_ENHANCE_SCALE (default 2, 1-4), lowered
    so the longer output side stays within MAX_OUT_SIDE, but never below 1."""
    env = os.environ if env is None else env
    raw = (env.get(ENV_SCALE) or "").strip()
    try:
        scale = float(raw) if raw else DEFAULT_SCALE
        if not np.isfinite(scale):
            raise ValueError(raw)
    except ValueError:
        _warn_once("scale", "face enhance: %s=%r is not a number; using %g", ENV_SCALE, raw,
                   DEFAULT_SCALE)
        scale = DEFAULT_SCALE
    scale = min(max(scale, 1.0), MAX_SCALE)
    return max(1.0, min(scale, MAX_OUT_SIDE / float(max(h, w))))


def _detect_once(detector, img):
    """Landmarks of the best face in img (input pixels), or None."""
    h, w = img.shape[:2]
    pad = int(round(max(h, w) * DETECT_PAD))
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    f = max(1.0, DETECT_SIDE / float(max(padded.shape[:2])))
    if f > 1.0:
        padded = cv2.resize(padded, (int(round(padded.shape[1] * f)),
                                     int(round(padded.shape[0] * f))),
                            interpolation=cv2.INTER_CUBIC)
    detector.setInputSize((padded.shape[1], padded.shape[0]))
    _, faces = detector.detect(padded)
    if faces is None or len(faces) == 0:
        return None
    best = max(faces, key=lambda r: float(r[14]) * float(r[2]) * float(r[3]))
    lmk = np.asarray(best[4:14], dtype=np.float32).reshape(5, 2)
    # padded is the input shifted by pad then resized by f, both about pixel centres.
    return (lmk + 0.5) / np.float32(f) - 0.5 - pad


def _detect_flip_avg(detector, img):
    """Landmarks averaged with those of the mirrored image, which steadies YuNet on small
    faces. The mirror swaps left and right, hence the reorder."""
    a = _detect_once(detector, img)
    b = _detect_once(detector, np.ascontiguousarray(img[:, ::-1]))
    if b is not None:
        b = b[[1, 0, 2, 4, 3]]
        b[:, 0] = img.shape[1] - 1 - b[:, 0]
    if a is None or b is None:
        return a if b is None else b
    eye = float(np.linalg.norm(a[1] - a[0]))
    # Two different faces: keep the unmirrored one.
    return a if float(np.linalg.norm(a[2] - b[2])) > 0.5 * eye else (a + b) / 2


def detect_landmarks(detector, img):
    """5x2 landmarks (YuNet order, input pixels) of the best face in img, or None. YuNet's
    landmarks drift on a tilted face, so one tilted past UPRIGHT_DEG is turned upright and
    detected again."""
    lmk = _detect_flip_avg(detector, img)
    if lmk is None:
        return None
    dx, dy = lmk[1] - lmk[0]
    roll = float(np.degrees(np.arctan2(dy, dx)))
    if abs(roll) < UPRIGHT_DEG:
        return lmk
    centre = tuple(float(v) for v in (lmk[0] + lmk[1]) / 2)
    rot = cv2.getRotationMatrix2D(centre, roll, 1.0)
    upright = cv2.warpAffine(img, rot, (img.shape[1], img.shape[0]), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
    again = _detect_flip_avg(detector, upright)
    if again is None:
        return lmk
    back = cv2.invertAffineTransform(rot)
    return cv2.transform(again.reshape(1, 5, 2), back).reshape(5, 2).astype(np.float32)


def align_matrix(landmarks):
    """2x3 similarity transform taking the landmarks onto FFHQ_512, or None. LMEDS as in
    facexlib, so one bad landmark does not drag the whole face."""
    pts = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
    if pts.shape != (5, 2) or not np.all(np.isfinite(pts)):
        return None
    m, _ = cv2.estimateAffinePartial2D(pts, FFHQ_512, method=cv2.LMEDS)
    return None if m is None or not np.all(np.isfinite(m)) else m


def paste_matrix(m, sx, sy):
    """512-face -> upscaled-output transform: invert m, then scale input pixels by (sx, sy)
    about pixel centres, matching cv2.resize of the background (facexlib's +0.5*s is half
    a pixel off)."""
    inv = cv2.invertAffineTransform(m)
    inv[0] *= sx
    inv[1] *= sy
    inv[0, 2] += 0.5 * (sx - 1.0)
    inv[1, 2] += 0.5 * (sy - 1.0)
    return inv


def soft_mask(inv, out_w, out_h, scale):
    """facexlib's feathered paste mask (no face parser): the 512 square warped into the
    output, eroded, then eroded and blurred by a twentieth of its size. HxW float32 0..1."""
    mask = cv2.warpAffine(np.ones((SIZE, SIZE), np.float32), inv, (out_w, out_h))
    k = max(1, int(2 * scale))
    mask = cv2.erode(mask, np.ones((k, k), np.uint8))
    edge = int(float(mask.sum()) ** 0.5) // 20
    if edge > 0:
        mask = cv2.erode(mask, np.ones((2 * edge, 2 * edge), np.uint8))
        mask = cv2.GaussianBlur(mask, (2 * edge + 1, 2 * edge + 1), 0)
    return mask


def is_grey(img_bgr):
    """True for a night (IR) image: GFPGAN invents skin colour for those, which would
    look wrong pasted onto a grey frame. JPEG chroma leaves a little spread on grey input."""
    b, g, r = (img_bgr[:, :, i].astype(np.int16) for i in range(3))
    return float(np.abs(b - g).mean() + np.abs(g - r).mean()) < GREY_SPREAD


def _gfpgan(session, face_bgr):
    """One 512x512 BGR face through GFPGAN; returns 512x512 BGR uint8."""
    x = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    name = session.get_inputs()[0].name if hasattr(session, "get_inputs") else "input"
    out = session.run(None, {name: x})[0]
    out = np.asarray(out, dtype=np.float32).reshape(3, SIZE, SIZE).transpose(1, 2, 0)
    out = ((np.clip(out, -1.0, 1.0) + 1.0) * 127.5).round().astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def restore(session, img_bgr, landmarks, scale):
    """Aligned GFPGAN on one face, pasted onto img_bgr upscaled by scale; None if the
    landmarks give no transform."""
    m = align_matrix(landmarks)
    if m is None:
        return None
    h, w = img_bgr.shape[:2]
    out_w, out_h = int(round(w * scale)), int(round(h * scale))
    face = cv2.warpAffine(img_bgr, m, (SIZE, SIZE), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=BORDER_GREY)
    restored = _gfpgan(session, face)
    if is_grey(img_bgr):
        restored = cv2.cvtColor(cv2.cvtColor(restored, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    inv = paste_matrix(m, out_w / float(w), out_h / float(h))
    back = cv2.warpAffine(restored, inv, (out_w, out_h), flags=cv2.INTER_LINEAR)
    mask = soft_mask(inv, out_w, out_h, scale)[:, :, None]
    base = img_bgr if (out_w, out_h) == (w, h) else cv2.resize(
        img_bgr, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    out = mask * back.astype(np.float32) + (1.0 - mask) * base.astype(np.float32)
    return np.clip(out.round(), 0, 255).astype(np.uint8)


def warm_up():
    """Load GFPGAN and the face detector now. Raises when either is missing: enhance() then
    quietly returns the original, so a start-up check that only calls it can't tell."""
    global _last_used
    with _lock:
        _last_used = time.monotonic()
        if _load_session() is None:
            raise RuntimeError(f"no usable model at {ENV_MODEL}={_model_key()[0]!r}")
        if _load_detector() is None:
            raise RuntimeError("no face detector")


def enhance(jpeg_bytes, session=None, detector=None):
    """Return enhanced JPEG bytes, or ``jpeg_bytes`` unchanged on any failure or when no face
    landmarks are found (the firmware's upload-the-original fallback)."""
    global _last_used
    try:
        arr = np.frombuffer(jpeg_bytes or b"", dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None
    except Exception:  # noqa: BLE001
        img = None
    if img is None:
        _warn_once("decode", "face enhance: could not decode image (%d bytes)",
                   len(jpeg_bytes or b""))
        return jpeg_bytes
    with _lock:
        _last_used = time.monotonic()
        sess = session if session is not None else _load_session()
        if sess is None:
            return jpeg_bytes
        det = detector if detector is not None else _load_detector()
        if det is None:
            return jpeg_bytes
        try:
            landmarks = detect_landmarks(det, img)
            out = None if landmarks is None else restore(
                sess, img, landmarks, output_scale(*img.shape[:2]))
        except Exception as e:  # noqa: BLE001
            _warn_once("run", "face enhance: inference failed: %s", e)
            return jpeg_bytes
    if out is None:
        log.info("face enhance: no face landmarks in %dx%d image; returning the original",
                 img.shape[1], img.shape[0])
        return jpeg_bytes
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        _warn_once("encode", "face enhance: JPEG encode failed")
        return jpeg_bytes
    return buf.tobytes()


def unload_if_idle(idle_s, now=None):
    """Drop the GFPGAN session and the YuNet detector when unused for idle_s (idle_unload);
    True when dropped. Skips while an enhance holds the lock; the next enhance() loads both
    again."""
    global _session, _detector, _detector_key
    now = time.monotonic() if now is None else now
    if _session is None and _detector is None:
        return False
    if now - _last_used < idle_s or not _lock.acquire(blocking=False):
        return False
    try:
        if (_session is None and _detector is None) or now - _last_used < idle_s:
            return False
        # _key stays, so a failed model load is still not retried until the file changes;
        # _detector_key is cleared because _load_detector returns its cache for a known key.
        _session, _detector, _detector_key = None, None, None
        return True
    finally:
        _lock.release()
