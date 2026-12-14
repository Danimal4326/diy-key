# SPDX-License-Identifier: AGPL-3.0-or-later
"""Model conversion jobs: the folder protocol between the web console and the converter.

The exporters in tools/model_export/ need torch, which the key's runtime image does not have,
so they run in a separate converter process (a child of the Docker inference container, or the
export venv on macOS and Linux). The key never starts it: the console only writes a job folder,
and the converter (tools/model_export/run_job.py) picks it up. One folder per job under
DIYKEY_CONVERT_JOBS (default <state>/convert-jobs):

  job.json     written here: {"id", "exporter", "kind", "created", "ack"}
  status.json  written by the converter: {"state", "progress", "step", "error", "model_id",
               "started", "finished"}; missing means queued
  log.txt      appended by the converter
  cancel       touched here to cancel

The converter also refreshes converter.json in the jobs folder while it runs, so a queued job
that nobody picks up can say how to start it. Stdlib only: run_job.py imports this module for
the exporter table and the status writer, inside the converter image.
"""
import json
import os
import re
import secrets
import shutil
import time
from datetime import datetime, timezone

STEPS = ("download", "verify", "export", "rknn", "check", "install")
STATES = ("queued", "running", "done", "failed", "cancelled")
FINISHED = ("done", "failed", "cancelled")
HEARTBEAT = "converter.json"
# The converter writes its heartbeat every few seconds; a queued job waits this long before
# the page says to start one, and a running job's converter counts as gone after STALE_S.
QUEUE_GRACE_S = 8
STALE_S = 45
KEEP_JOBS = 30
LOG_TAIL_LINES = 20
_ID_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[a-z0-9_]+-[0-9a-f]{6}$")
MB = 1 << 20

DOCKER_START = "docker compose -f compose.all.yaml up -d"

# The seven exporters, from tools/model_export/README.md and each script's docstring and
# constants. `pins` are the scripts' own constants (test_library_converter checks them against the
# scripts); the scripts download and sha256-check the sources themselves. Sizes, downloads,
# memory and CPU time are the README's words; None where it states none.
EXPORTERS = (
    {
        "id": "yolov9", "script": "export_yolov9.py", "name": "YOLOv9-s 320",
        "kind": "coco-detector", "setting": "DIYKEY_RAM_MODEL",
        "output": "yolov9-s-320.onnx", "entry": "yolov9-s-320.onnx",
        "approx_bytes": 28 * MB, "download_bytes": None, "memory": None,
        "cpu_time": None, "approx_minutes": None,
        "licence": "GPL-3.0", "needs_ack": "gpl",
        "ack_text": "YOLOv9's code and weights are GPL-3.0, and so is the exported model. "
                    "Passing the file on means passing it on under GPL-3.0.",
        "source": "WongKinYiu/yolov9 on GitHub: the repository's export.py at a pinned commit, "
                  "release v0.1 weights yolov9-s-converted.pt",
        "pins": {"REF": "5b1ea9a8b3f0ffe4fe0e203ec6232d788bb3fcff",
                 "WEIGHTS_SHA256":
                     "09bf9ca4adef37944f4406455b5b81b451c1e67307916e4702da68cda4d3e46d"},
    },
    {
        "id": "ram_plus", "script": "export_ram_plus.py", "name": "RAM++ Swin-L",
        "kind": "ram-plus", "setting": "DIYKEY_RAM_PLUS_MODEL",
        "output": "ram_plus.onnx + ram_plus_tags.txt + ram_plus_thresholds.txt",
        "entry": "ram_plus.onnx",
        "approx_bytes": 1894 * MB, "download_bytes": 3072 * MB, "memory": "several GB",
        "cpu_time": "a few minutes", "approx_minutes": 5,
        "licence": "Apache-2.0", "needs_ack": "", "ack_text": "",
        "source": "xinyu1205/recognize-anything on GitHub at a pinned commit, checkpoint "
                  "ram_plus_swin_large_14m.pth from Hugging Face "
                  "xinyu1205/recognize-anything-plus-model at a pinned revision",
        "pins": {"REF": "7cb804a8609e9f4b1a50b7f31436d2df40bb9481",
                 "HF_REV": "84d4aee3a0265c4e0df1f714f0572011d1bf2ec3",
                 "CKPT_SHA256":
                     "497c178836ba66698ca226c7895317e6e800034be986452dbd2593298d50e87d"},
    },
    {
        "id": "clip", "script": "export_clip.py", "name": "CLIP ViT-L/14", "python": "clip",
        "kind": "clip", "setting": "DIYKEY_CLIP_MODEL",
        "output": "clip-vit-l-14-{image,text}.{xml,bin} + manifest.json (OpenVINO IR folder)",
        "entry": ".", "model_name": "clip-vit-l-14",
        "approx_bytes": 860 * MB, "download_bytes": 1741 * MB, "memory": "about 6 GB",
        "cpu_time": "a minute", "approx_minutes": 1,
        "licence": "MIT", "needs_ack": "", "ack_text": "",
        "source": "open_clip ViT-L-14-quickgelu with the OpenAI weights, from Hugging Face "
                  "timm/vit_large_patch14_clip_224.openai at a pinned revision",
        "pins": {"HF_REV": "18d0535469bb561bf468d76c1d73aa35156c922b",
                 "WEIGHTS_SHA256":
                     "9ce2e8a8ebfff3793d7d375ad6d3c35cb9aebf3de7ace0fc7308accab7cd207e"},
    },
    {
        "id": "osnet", "script": "export_osnet.py", "name": "OSNet-AIN x1.0 MSMT17",
        "kind": "reid", "setting": "DIYKEY_REID_MODEL",
        "output": "osnet_ain_x1_0_msmt17.onnx", "entry": "osnet_ain_x1_0_msmt17.onnx",
        "approx_bytes": int(9.5 * MB), "download_bytes": 17 * MB, "memory": None,
        "cpu_time": "a few seconds", "approx_minutes": 0.2,
        "licence": "MIT", "needs_ack": "", "ack_text": "",
        "source": "OSNet-AIN x1.0 as diykey/ai/reid_model.py builds it, MSMT17 weights "
                  "from Hugging Face kaiyangzhou/osnet at a pinned revision",
        "pins": {"HF_REV": "a5c5cc037c24235cda3b21085b93ad77c9616224",
                 "CKPT_SHA256":
                     "8a07e8da38946f7cee37f4561617bf8b6d2fe8f3a4027852893ea092e46d919f"},
    },
    {
        "id": "gfpgan", "script": "export_gfpgan.py", "name": "GFPGAN v1.3",
        "kind": "gfpgan", "setting": "DIYKEY_FACE_ENHANCE_MODEL",
        "output": "gfpgan_1.3.onnx", "entry": "gfpgan_1.3.onnx",
        "approx_bytes": 342 * MB, "download_bytes": 349 * MB, "memory": "about 3 GB",
        "cpu_time": "under a minute", "approx_minutes": 1,
        "licence": "Apache-2.0", "needs_ack": "notices",
        "ack_text": "the code is Apache-2.0 (its licence is saved beside the model), but the "
                    "weights were trained on NVIDIA's FFHQ photos, which are for non-commercial "
                    "use only. Using it is your choice.",
        "source": "TencentARC/GFPGAN on GitHub at tag v1.3.8, release v1.3.0 weights "
                  "GFPGANv1.3.pth",
        "pins": {"REF": "2eac2033893ca7f427f4035d80fe95b92649ac56",
                 "WEIGHTS_SHA256":
                     "c953a88f2727c85c3d9ae72e2bd4846bbaf59fe6972ad94130e23e7017524a70"},
    },
    {
        "id": "face_pair", "script": "export_face.py", "name": "YuNet + SFace",
        "kind": "face-pair", "setting": "DIYKEY_FACE_MODELS",
        "output": "YuNet + SFace + RetinaFace_mobile320.onnx (RKNN when enabled)",
        "entry": ".", "model_name": "YuNet + SFace",
        "approx_bytes": 40 * MB, "download_bytes": 40 * MB, "memory": None,
        "cpu_time": "a few seconds", "approx_minutes": 0.1,
        "licence": "MIT / Apache-2.0", "needs_ack": "", "ack_text": "",
        "source": "opencv/opencv_zoo at a pinned commit and Rockchip's rknn_model_zoo "
                  "RetinaFace ONNX; every file is sha256-checked",
        "pins": {"OPENCV_ZOO_REF": "48b10fa505aeb51fbd127fc60a5c660040e823b7",
                 "YUNET_SHA256":
                     "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
                 "SFACE_SHA256":
                     "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
                 "RETINAFACE_SHA256":
                     "1061ac88e7c833cf058c3e8eb50367dc5e3daadcc14967b5dede8ac4409b86fa"},
    },
    {
        "id": "owlv2", "script": "export_owlv2.py", "name": "OWLv2 B/16 (package prompts)",
        "kind": "owlv2", "setting": "DIYKEY_PACKAGE_MODEL",
        "output": "owlv2-package.onnx", "entry": "owlv2-package.onnx",
        "approx_bytes": 343 * MB, "download_bytes": 614 * MB, "memory": "about 4 GB",
        "cpu_time": "half a minute", "approx_minutes": 0.5,
        "licence": "Apache-2.0", "needs_ack": "", "ack_text": "",
        "source": "google/owlv2-base-patch16-ensemble on Hugging Face at a pinned revision, "
                  "every file checked against its sha256",
        "pins": {"REV": "cfd3195ba4ea9592eec887ded089f4c08eff231d"},
    },
)
BY_ID = {e["id"]: e for e in EXPORTERS}


class JobError(Exception):
    """A request the console refuses; status is the HTTP status to answer with."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def pin_text(exporter):
    """The pins as one short line: the manifest's converted_from."""
    e = BY_ID[exporter] if isinstance(exporter, str) else exporter
    parts = []
    for key, value in e["pins"].items():
        label = ("weights sha256" if key.endswith("SHA256") else
                 "commit" if key == "REF" else "revision")
        parts.append(f"{label} {value[:12]}")
    return f"{e['script']}: " + ", ".join(parts)


def exporters():
    """The table GET /api/convert/exporters returns."""
    out = []
    for e in EXPORTERS:
        row = {k: v for k, v in e.items() if k not in ("python", "model_name")}
        row["pin"] = pin_text(e)
        out.append(row)
    return out


def _now_iso(now=None):
    now = now or datetime.now(timezone.utc)
    return now.isoformat(timespec="seconds").replace("+00:00", "Z")


def _parse_iso(value):
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _is_docker():
    return os.path.exists("/.dockerenv")


def jobs_root(state_dir, environ=None):
    environ = os.environ if environ is None else environ
    return os.path.abspath((environ.get("DIYKEY_CONVERT_JOBS") or "").strip()
                           or os.path.join(state_dir, "convert-jobs"))


def library_root(state_dir, environ=None, docker=None):
    """DIYKEY_MODEL_LIBRARY, else /models-lib in Docker and <state>/models elsewhere."""
    environ = os.environ if environ is None else environ
    value = (environ.get("DIYKEY_MODEL_LIBRARY") or "").strip()
    if value:
        return os.path.abspath(value)
    docker = _is_docker() if docker is None else docker
    return "/models-lib" if docker else os.path.join(state_dir, "models")


def start_hint(docker, root, library):
    if docker:
        return f"The converter isn't running. On the host, start it with: {DOCKER_START}"
    return ("Start the converter from a checkout, in the export venv (tools/model_export/"
            f"README.md): python tools/model_export/run_job.py --jobs {root} "
            f"--library {library}")


def write_json(path, obj):
    """Atomic: the other side may read the file at any moment."""
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def blank_status():
    return {"state": "queued", "progress": 0.0, "step": "", "error": "", "model_id": "",
            "started": "", "finished": ""}


def read_heartbeat(root):
    return read_json(os.path.join(root, HEARTBEAT))


def converter_alive(root, now=None):
    beat = read_heartbeat(root) or {}
    at = _parse_iso(beat.get("beat"))
    now = now if now is not None else time.time()
    return at is not None and now - at <= STALE_S


def _log_tail(path, lines=LOG_TAIL_LINES, max_bytes=16 << 10):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            raw = f.read()
    except OSError:
        return []
    text = raw.decode("utf-8", "replace").splitlines()
    if size > max_bytes and text:
        text = text[1:]  # the first line is likely cut
    return text[-lines:]


def read_job(root, job_id, *, now=None, alive=None, docker=False, library=""):
    """One job record: job.json + status.json + the log's last lines + a hint if stuck."""
    folder = os.path.join(root, job_id)
    job = read_json(os.path.join(folder, "job.json"))
    if job is None:
        return None
    status = {**blank_status(), **(read_json(os.path.join(folder, "status.json")) or {})}
    cancel_asked = os.path.exists(os.path.join(folder, "cancel"))
    # Cancelled before any converter took it: the converter writes "cancelled" when it does.
    if status["state"] == "queued" and cancel_asked:
        status["state"] = "cancelled"
    now = now if now is not None else time.time()
    alive = converter_alive(root, now) if alive is None else alive
    hint = ""
    created = _parse_iso(job.get("created")) or now
    if status["state"] == "queued" and not alive and now - created >= QUEUE_GRACE_S:
        hint = start_hint(docker, root, library)
    elif status["state"] == "running" and not alive:
        hint = ("The converter stopped during this job. "
                + start_hint(docker, root, library)
                + "; it marks the job failed, then Retry runs it again.")
    exporter = BY_ID.get(job.get("exporter"), {})
    return {
        "id": job_id,
        "exporter": job.get("exporter", ""),
        "kind": job.get("kind", ""),
        "created": job.get("created", ""),
        "ack": bool(job.get("ack")),
        "script": exporter.get("script", ""),
        "name": exporter.get("name", ""),
        "state": status["state"] if status["state"] in STATES else "failed",
        "progress": max(0.0, min(1.0, float(status.get("progress") or 0))),
        "step": status["step"] if status["step"] in STEPS else "",
        "error": str(status.get("error") or ""),
        "model_id": str(status.get("model_id") or ""),
        "started": status.get("started") or "",
        "finished": status.get("finished") or "",
        "cancel_requested": cancel_asked,
        "log": _log_tail(os.path.join(folder, "log.txt")),
        "hint": hint,
    }


def job_ids(root):
    """Job folders, newest first (ids start with their UTC creation time)."""
    try:
        names = os.listdir(root)
    except OSError:
        return []
    return sorted((n for n in names if _ID_RE.match(n)
                   and os.path.isdir(os.path.join(root, n))), reverse=True)


def _context(root, state_dir, environ, docker):
    """(jobs root, environ, library, docker) from whatever the caller gave."""
    environ = os.environ if environ is None else environ
    docker = _is_docker() if docker is None else docker
    if root is None:
        if state_dir is None:
            from diykey.core import config  # the key's own state dir, only when nothing is given
            state_dir = config.state_dir_path()
        root = jobs_root(state_dir, environ)
    library = library_root(state_dir or os.path.dirname(root), environ, docker)
    return root, environ, library, docker


def recent(state_dir=None, n=10, *, root=None, environ=None, docker=None, now=None):
    """The last n job records, newest first (GET /api/convert/jobs, /api/status "jobs").

    state_dir gives the default jobs folder, <state>/convert-jobs, when DIYKEY_CONVERT_JOBS is
    unset; root overrides both."""
    root, environ, library, docker = _context(root, state_dir, environ, docker)
    now = now if now is not None else time.time()
    alive = converter_alive(root, now)
    out = []
    for job_id in job_ids(root):
        rec = read_job(root, job_id, now=now, alive=alive, docker=docker, library=library)
        if rec:
            out.append(rec)
        if len(out) >= n:
            break
    return out


def _prune(root):
    """Keep the newest KEEP_JOBS finished jobs; never touch a queued or running one."""
    for job_id in job_ids(root)[KEEP_JOBS:]:
        folder = os.path.join(root, job_id)
        status = read_json(os.path.join(folder, "status.json")) or {}
        if status.get("state") in FINISHED:
            shutil.rmtree(folder, ignore_errors=True)


def create(exporter, ack=False, *, root=None, state_dir=None, environ=None, docker=None,
           library=None, now=None):
    """Queue a conversion (POST /api/convert); returns its record."""
    root, environ, default_library, docker = _context(root, state_dir, environ, docker)
    e = BY_ID.get(str(exporter or ""))
    if e is None:
        raise JobError("unknown exporter")
    if e["needs_ack"] and ack is not True:
        raise JobError("this exporter's licence note must be acknowledged (ack: true)")
    library = library or default_library
    if os.path.isdir(library) and not os.access(library, os.W_OK):
        raise JobError("the model library folder is read-only; mount it read-write to "
                       "convert models", 409)
    for rec in recent(n=KEEP_JOBS, root=root, environ=environ, docker=docker):
        if rec["exporter"] == e["id"] and rec["state"] in ("queued", "running"):
            raise JobError(f"{e['script']} is already {rec['state']}", 409)
    os.makedirs(root, exist_ok=True)
    now = now or datetime.now(timezone.utc)
    job_id = f"{now.strftime('%Y%m%d-%H%M%S')}-{e['id']}-{secrets.token_hex(3)}"
    # Written under a dot name and renamed, so the converter never sees half a job.
    tmp = os.path.join(root, f".new-{job_id}")
    os.makedirs(tmp)
    write_json(os.path.join(tmp, "job.json"), {
        "id": job_id, "exporter": e["id"], "kind": e["kind"], "created": _now_iso(now),
        "ack": bool(ack)})
    os.rename(tmp, os.path.join(root, job_id))
    _prune(root)
    return read_job(root, job_id, docker=docker, library=library)


def cancel(job_id, *, root=None, state_dir=None, environ=None, docker=None):
    """Ask the converter to stop a job (POST /api/convert/cancel); returns its record."""
    root, environ, library, docker = _context(root, state_dir, environ, docker)
    job_id = str(job_id or "")
    if not _ID_RE.match(job_id):
        raise JobError("unknown job", 404)
    rec = read_job(root, job_id, docker=docker, library=library)
    if rec is None:
        raise JobError("unknown job", 404)
    if rec["state"] in FINISHED:
        raise JobError(f"the job is already {rec['state']}", 409)
    with open(os.path.join(root, job_id, "cancel"), "w", encoding="utf-8") as f:
        f.write(_now_iso() + "\n")
    return read_job(root, job_id, docker=docker, library=library)
