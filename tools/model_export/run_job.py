# SPDX-License-Identifier: AGPL-3.0-or-later
"""The converter: runs the conversion jobs the web console queues, one at a time.

The console (diykey/library/converter.py, which also documents the job folder) cannot
run the exporters itself: they need torch, and the key's image has none. This watches the jobs
folder, takes the oldest queued job, runs its exporter under `nice -n 15` with at most 8
threads, and installs the result into the model library as <library>/<id>/ with a model.json.
The exporters pin their sources and check every download's sha256 themselves; this only
watches them. Each exporter runs through this same file (--exec), which wraps _common.fetch,
_common.checkout and onnxruntime's session to report the download, verify, export and check
steps on stdout, then runs the script unchanged.

  python run_job.py [--jobs DIR] [--library DIR] [--work DIR]

In Docker this is a child of the inference container.
On macOS and Linux run it from a checkout in the export venv (README.md); export_clip.py needs
its own venv, given with --clip-python.
"""
import argparse
import fcntl
import hashlib
import json
import os
import queue
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from datetime import datetime, timezone

import rknn_convert

HERE = os.path.dirname(os.path.abspath(__file__))
MARK = "@@diykey "
THREADS = 8
NICE = 15
POLL_S = 1.0
STATUS_EVERY_S = 1.0
BEAT_EVERY_S = 5.0
LOG_MAX_BYTES = 8 << 20
# The share of the bar each step fills. Export time is a guess from the exporter's
# approx_minutes, so its share only creeps towards the next step.
SPAN = {"download": (0.0, 0.28), "verify": (0.28, 0.33), "export": (0.33, 0.78),
        "rknn": (0.78, 0.90), "check": (0.90, 0.96), "install": (0.96, 1.0)}


def _import_converter():
    # The repository root: the converter image copies diykey/library/converter.py there too.
    root = os.path.abspath(os.path.join(HERE, "..", ".."))
    if root not in sys.path:
        sys.path.insert(0, root)
    from diykey.library import converter
    return converter


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48] or "model"


# ----------------------------------------------------------------------------------------------
# --exec: runs inside the exporter's process


def _mark(**fields):
    print(MARK + json.dumps(fields), flush=True)


class _Counted:
    """A urlopen response that reports bytes read; _common.fetch reads it to the end."""

    def __init__(self, resp, url):
        self._resp = resp
        self._url = url
        self._done = 0
        self._last = 0.0
        try:
            self._total = int(resp.headers.get("Content-Length") or 0)
        except (TypeError, ValueError):
            self._total = 0

    def read(self, *args):
        block = self._resp.read(*args)
        self._done += len(block)
        t = time.monotonic()
        if not block or t - self._last >= 0.5:
            self._last = t
            _mark(event="bytes", done=self._done, total=self._total)
        if not block:
            _mark(step="verify")
        return block

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._resp.close()
        return False

    def __getattr__(self, name):
        return getattr(self._resp, name)


def _install_hooks():
    real_urlopen = urllib.request.urlopen

    def urlopen(url, *args, **kwargs):
        return _Counted(real_urlopen(url, *args, **kwargs), url)

    urllib.request.urlopen = urlopen
    try:
        import _common
    except ImportError:
        _common = None
    if _common is not None:
        real_fetch, real_checkout = _common.fetch, _common.checkout

        def fetch(url, dest, digest):
            _mark(step="download", file=os.path.basename(dest))
            out = real_fetch(url, dest, digest)  # exits on a sha256 mismatch
            _mark(step="export")
            print(f"verify: {os.path.basename(dest)} matches its pinned sha256 {digest[:12]}",
                  flush=True)
            return out

        def checkout(url, ref, dest):
            _mark(step="download", file=os.path.basename(dest))
            print(f"download: {url} at {ref[:12]}", flush=True)
            out = real_checkout(url, ref, dest)  # exits unless HEAD is ref
            _mark(step="verify")
            print(f"verify: {os.path.basename(dest)} is at the pinned commit {ref[:12]}",
                  flush=True)
            return out

        _common.fetch, _common.checkout = fetch, checkout
    try:
        import onnxruntime as ort
    except ImportError:
        return

    class Session(ort.InferenceSession):
        def __init__(self, *args, **kwargs):
            _mark(step="check")
            super().__init__(*args, **kwargs)

    ort.InferenceSession = Session


def exec_exporter(script, argv):
    """Run script as __main__ with the hooks above; the exporter never knows."""
    import runpy
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    sys.argv = [script, *argv]
    _install_hooks()
    _mark(step="download")
    runpy.run_path(script, run_name="__main__")


# ----------------------------------------------------------------------------------------------
# The job loop


class Stop(Exception):
    pass


def _onnx_io(path):
    """Inputs and outputs as onnxruntime reads them, without optimising the graph."""
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])

    def rows(items):
        return [{"name": i.name, "shape": list(i.shape), "type": i.type} for i in items]
    return {"inputs": rows(sess.get_inputs()), "outputs": rows(sess.get_outputs())}


def _ir_io(folder):
    """export_clip.py's manifest.json lists each tower's input and output."""
    with open(os.path.join(folder, "manifest.json"), encoding="utf-8") as f:
        m = json.load(f)
    ins, outs = [], []
    for tower in ("image", "text"):
        t = m[tower]
        ins.append({"name": t["input"], "shape": t["shape"], "type": t["dtype"],
                    "file": t["xml"]})
        outs.append({"name": t["output"], "shape": [t["shape"][0], m["embedding"]["dim"]],
                     "type": "float32", "file": t["xml"]})
    return {"inputs": ins, "outputs": outs}


def check_output(folder, entry):
    path = os.path.normpath(os.path.join(folder, entry))
    if not os.path.exists(path):
        raise RuntimeError(f"the exporter wrote no {entry}")
    if os.path.isdir(path):
        if os.path.exists(os.path.join(path, "manifest.json")):
            return _ir_io(path)
        return {"inputs": [], "outputs": []}
    if path.endswith(".onnx"):
        return _onnx_io(path)
    return {"inputs": [], "outputs": []}


def build_manifest(folder, exporter, converter, checked):
    files, total = [], 0
    for base, dirs, names in os.walk(folder):
        dirs.sort()
        for name in sorted(names):
            if name == "model.json":
                continue
            full = os.path.join(base, name)
            rel = os.path.relpath(full, folder)
            files.append((rel, sha256_file(full)))
            total += os.path.getsize(full)
    entry = exporter["entry"]
    entry_path = os.path.normpath(os.path.join(folder, entry))
    if os.path.isfile(entry_path):
        digest = dict(files)[os.path.relpath(entry_path, folder)]
        name = os.path.basename(entry_path)
    else:
        # A folder model: the sha256 of its file list in sha256sum's format.
        digest = hashlib.sha256("".join(f"{h}  {n}\n" for n, h in files).encode()).hexdigest()
        name = exporter.get("model_name") or exporter["id"]
    stem = os.path.splitext(name)[0] if os.path.isfile(entry_path) else name
    id_digest = digest
    if exporter["kind"] == "face-pair":
        # The RKNN file is optional; do not create a second library entry when it appears
        # later. Keep the id tied to the ONNX pair (and RetinaFace's source ONNX).
        required = [(n, h) for n, h in files
                    if n.endswith(".onnx") and not n.endswith(".rknn19.onnx")]
        id_digest = hashlib.sha256(
            "".join(f"{h}  {n}\n" for n, h in required).encode()).hexdigest()
    return {
        "id": f"{slug(stem)}-{id_digest[:8]}",
        "name": name,
        "kind": exporter["kind"],
        "files": [n for n, _ in files],
        "entry": entry,
        "size_bytes": total,
        "sha256": digest,
        "source": f"convert:{exporter['id']}",
        "licence": exporter["licence"],
        "added": now_iso(),
        "converted_from": converter.pin_text(exporter),
        "checked": checked,
    }


class Converter:
    def __init__(self, jobs, library, work=None, *, exporters=None, scripts_dir=HERE,
                 clip_python=None, python=sys.executable, threads=THREADS, nice=NICE,
                 poll_s=POLL_S, rknn_target=None, rknn_python=None):
        self.cj = _import_converter()
        self.jobs = os.path.abspath(jobs)
        self.library = os.path.abspath(library)
        self.work = os.path.abspath(work or os.path.join(self.jobs, ".work"))
        self.exporters = exporters or self.cj.BY_ID
        self.scripts_dir = scripts_dir
        self.clip_python = clip_python
        self.python = python
        self.threads = threads
        self.nice = nice
        self.poll_s = poll_s
        self.rknn_target = (rknn_target or os.environ.get("DIYKEY_RKNN_TARGET") or "").strip()
        self.rknn_python = (rknn_python or os.environ.get("DIYKEY_RKNN_PYTHON") or "").strip()
        if self.rknn_python and not os.path.exists(self.rknn_python):
            self.rknn_python = ""
        self.stopping = False
        self.started = now_iso()
        self.current = ""
        self._beat_at = 0.0
        self._lock = None

    # --- shared files

    def lock(self):
        """One converter per jobs folder; a second one exits."""
        os.makedirs(self.jobs, exist_ok=True)
        self._lock = open(os.path.join(self.jobs, ".converter.lock"), "w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True

    def beat(self, force=False):
        t = time.monotonic()
        if not force and t - self._beat_at < BEAT_EVERY_S:
            return
        self._beat_at = t
        self.cj.write_json(os.path.join(self.jobs, self.cj.HEARTBEAT), {
            "pid": os.getpid(), "host": socket.gethostname(), "started": self.started,
            "beat": now_iso(), "job": self.current})

    def log(self, folder, line):
        path = os.path.join(folder, "log.txt")
        try:
            if os.path.getsize(path) > LOG_MAX_BYTES and not line.startswith("converter:"):
                return
        except OSError:
            pass
        with open(path, "a", encoding="utf-8") as f:
            f.write(line.rstrip("\n") + "\n")

    def set_status(self, folder, status, **fields):
        status.update(fields)
        self.cj.write_json(os.path.join(folder, "status.json"), status)

    # --- queue

    def recover(self):
        """A job left running by a converter that was stopped can never finish: fail it."""
        for job_id in self.cj.job_ids(self.jobs):
            folder = os.path.join(self.jobs, job_id)
            status = self.cj.read_json(os.path.join(folder, "status.json"))
            if status and status.get("state") == "running":
                self.log(folder, "converter: the converter stopped during this job")
                self.set_status(folder, status, state="failed", finished=now_iso(),
                                error="The converter stopped during this job. Retry to run it "
                                      "again.")
                shutil.rmtree(self._staging(job_id), ignore_errors=True)

    def next_job(self):
        for job_id in sorted(self.cj.job_ids(self.jobs)):
            folder = os.path.join(self.jobs, job_id)
            status = self.cj.read_json(os.path.join(folder, "status.json"))
            if status is None or status.get("state") == "queued":
                if self.cj.read_json(os.path.join(folder, "job.json")) is not None:
                    return job_id
        return None

    def _rknn(self, folder, staging, kind):
        calib = os.path.join(self.work, "rknn-calibration")
        if not self.rknn_python:
            made = rknn_convert.convert_folder(staging, kind, self.rknn_target, calib)
        else:
            done = subprocess.run(
                [self.rknn_python, os.path.abspath(rknn_convert.__file__), staging, kind,
                 self.rknn_target, "--calib-dir", calib],
                capture_output=True, text=True, check=False)
            for line in (done.stdout + done.stderr).splitlines():
                self.log(folder, line)
            if done.returncode != 0:
                raise RuntimeError(f"RKNN conversion failed with code {done.returncode}")
            made = [ln.strip() for ln in done.stdout.splitlines() if ".rknn" in ln]
        for path in made:
            self.log(folder, f"rknn: wrote {os.path.basename(path)}")

    def serve(self, once=False):
        """Run queued jobs until stopped; with once, until the queue is empty."""
        self.recover()
        while not self.stopping:
            self.beat(force=True)
            job_id = self.next_job()
            if job_id:
                self.run(job_id)
                continue
            if once:
                break
            time.sleep(self.poll_s)

    # --- one job

    def _staging(self, job_id):
        # In the library's own filesystem, so the install is one rename; a dot name keeps it
        # out of the library listing.
        return os.path.join(self.library, f".convert-{job_id}")

    def _command(self, exporter, work, out):
        python = self.python
        if exporter.get("python") == "clip":
            python = self.clip_python
            if not python or not os.path.exists(python):
                raise RuntimeError("export_clip.py needs its own venv (requirements-clip.txt); "
                                   "start the converter with --clip-python <venv>/bin/python")
        cmd = [python, "-u", os.path.abspath(__file__), "--exec",
               os.path.join(self.scripts_dir, exporter["script"]), work, out]
        if self.nice and shutil.which("nice"):
            cmd = ["nice", "-n", str(self.nice), *cmd]
        return cmd

    def _env(self):
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_MAX_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[key] = str(self.threads)
        return env

    def run(self, job_id):
        folder = os.path.join(self.jobs, job_id)
        job = self.cj.read_json(os.path.join(folder, "job.json")) or {}
        status = {**self.cj.blank_status(), "state": "running", "step": "download",
                  "started": now_iso()}
        self.current = job_id
        if os.path.exists(os.path.join(folder, "cancel")):
            self.log(folder, "converter: cancelled before it started")
            self.set_status(folder, status, state="cancelled", step="", started="",
                            finished=now_iso())
            self.current = ""
            return
        exporter = self.exporters.get(job.get("exporter"))
        if exporter is None:
            self.set_status(folder, status, state="failed", step="", finished=now_iso(),
                            error=f"unknown exporter {job.get('exporter')!r}")
            self.current = ""
            return
        self.set_status(folder, status)
        staging = self._staging(job_id)
        work = os.path.join(self.work, exporter["id"])
        outcome = "failed"
        try:
            self._prepare(exporter, staging, work)
            cmd = self._command(exporter, work, staging)
            self.log(folder, f"converter: job {job_id}: {exporter['script']} on up to "
                             f"{self.threads} threads, nice {self.nice}")
            self._watch(folder, status, exporter, cmd)
            if self.rknn_target and exporter["kind"] in ("coco-detector", "face-pair"):
                self.set_status(folder, status, step="rknn",
                                progress=max(status["progress"], SPAN["rknn"][0]))
                self.log(folder, f"rknn: converting for {self.rknn_target}")
                try:
                    self._rknn(folder, staging, exporter["kind"])
                except Exception as e:  # noqa: BLE001 - the ONNX model is still good
                    for name in os.listdir(staging):
                        if ".rknn" in name:
                            os.remove(os.path.join(staging, name))
                    self.log(folder, f"rknn: failed, installing the ONNX model only: {e}")
            self.set_status(folder, status, step="check",
                            progress=max(status["progress"], SPAN["check"][0]))
            self.log(folder, "check: opening the output")
            checked = check_output(staging, exporter["entry"])
            for row in checked["inputs"] + checked["outputs"]:
                self.log(folder, f"check: {row['name']} {row['shape']}")
            self.set_status(folder, status, step="install", progress=SPAN["install"][0])
            model_id = self._install(folder, staging, exporter, checked)
            shutil.rmtree(work, ignore_errors=True)
            self.set_status(folder, status, state="done", progress=1.0, model_id=model_id,
                            finished=now_iso())
            outcome = "done"
        except Stop as e:
            outcome = "cancelled" if str(e) == "cancel" else "failed"
            if outcome == "cancelled":
                shutil.rmtree(work, ignore_errors=True)
                self.log(folder, "converter: cancelled; partial files removed")
                self.set_status(folder, status, state="cancelled", finished=now_iso())
            else:
                self.log(folder, "converter: stopped during the job; partial files removed")
                self.set_status(folder, status, state="failed", finished=now_iso(),
                                error="The converter was stopped during this job. Retry to run "
                                      "it again.")
        except Exception as e:  # noqa: BLE001 - every failure must end up in status.json
            msg = str(e) or type(e).__name__
            self.log(folder, f"converter: failed: {msg}")
            self.set_status(folder, status, state="failed", finished=now_iso(), error=msg)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
            self.current = ""
            if outcome == "failed" and os.path.isdir(work):
                self.log(folder, f"converter: kept the verified downloads in {work} for a retry")

    def _prepare(self, exporter, staging, work):
        os.makedirs(self.library, exist_ok=True)
        if not os.access(self.library, os.W_OK):
            raise RuntimeError(f"the model library {self.library} is read-only")
        free = shutil.disk_usage(self.library).free
        need = int(exporter.get("approx_bytes") or 0) * 6 // 5
        if need and free < need:
            raise RuntimeError(f"not enough space in the model library: {free >> 20} MB free, "
                               f"about {need >> 20} MB needed")
        shutil.rmtree(staging, ignore_errors=True)
        os.makedirs(staging)
        os.makedirs(work, exist_ok=True)

    def _watch(self, folder, status, exporter, cmd):
        """Run the exporter; follow its steps; stop it on cancel or shutdown."""
        lines = queue.Queue()
        proc = subprocess.Popen(cmd, cwd=self.scripts_dir, env=self._env(),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)

        def pump():
            for raw in proc.stdout:
                lines.put(raw.decode("utf-8", "replace"))
            lines.put(None)

        pumper = threading.Thread(target=pump, daemon=True)
        pumper.start()
        cancel = os.path.join(folder, "cancel")
        dl_total = exporter.get("download_bytes") or 0
        dl_before = 0      # bytes of the files fetched before the current one
        dl_now = 0
        export_from = None
        minutes = exporter.get("approx_minutes") or 2
        last_line = ""
        written = 0.0
        eof = False
        try:
            while not eof or proc.poll() is None:
                if os.path.exists(cancel):
                    raise Stop("cancel")
                if self.stopping:
                    raise Stop("shutdown")
                try:
                    line = lines.get(timeout=0.2)
                except queue.Empty:
                    line = ""
                if line is None:
                    eof = True
                    if proc.poll() is None:
                        try:
                            proc.wait(timeout=0.2)
                        except subprocess.TimeoutExpired:
                            pass
                    line = ""
                progress = status["progress"]
                if line.startswith(MARK):
                    try:
                        m = json.loads(line[len(MARK):])
                    except ValueError:
                        m = {}
                    step = m.get("step")
                    if step in SPAN and step != status["step"]:
                        written = 0.0  # a new step is written at once
                    if step == "download" and status["step"] != "download":
                        dl_before += dl_now
                        dl_now = 0
                    if step in SPAN:
                        status["step"] = step
                        progress = max(progress, SPAN[step][0])
                        if step == "export":
                            export_from = time.monotonic()
                    if m.get("event") == "bytes":
                        dl_now = int(m.get("done") or 0)
                        total = dl_total or int(m.get("total") or 0)
                        if total:
                            lo, hi = SPAN["download"]
                            progress = max(progress, lo + (hi - lo) * min(
                                1.0, (dl_before + dl_now) / total if dl_total else
                                dl_now / total))
                elif line.strip():
                    last_line = line.strip()
                    self.log(folder, line)
                if status["step"] == "export" and export_from is not None:
                    lo, hi = SPAN["export"]
                    guess = (time.monotonic() - export_from) / (minutes * 60)
                    progress = max(progress, lo + (hi - lo) * min(0.95, guess))
                status["progress"] = round(progress, 3)
                t = time.monotonic()
                if t - written >= STATUS_EVERY_S:
                    written = t
                    self.set_status(folder, status)
                self.beat()
        except Stop:
            self._kill(proc)
            raise
        finally:
            pumper.join(5)
            proc.stdout.close()
        code = proc.wait()
        if code != 0:
            if code in (-9, 137):
                raise RuntimeError(f"{exporter['script']} was killed, most likely out of "
                                   f"memory (it needs {exporter.get('memory') or 'more'}); "
                                   "free some memory or give the converter more, then retry")
            raise RuntimeError(f"{exporter['script']} exited with code {code}: "
                               f"{last_line or 'no output'}")

    def _kill(self, proc):
        """The exporter and its children (export_yolov9.py runs export.py)."""
        for sig, wait in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                return
            try:
                proc.wait(timeout=wait)
                return
            except subprocess.TimeoutExpired:
                continue

    def _install(self, folder, staging, exporter, checked):
        manifest = build_manifest(staging, exporter, self.cj, checked)
        dest = os.path.join(self.library, manifest["id"])
        if os.path.exists(os.path.join(dest, "model.json")):
            # The ONNX entry is reproducible, so the id stays. A later job can add the RKNN
            # files or a corrected check file; merge those into the existing folder.
            old = self.cj.read_json(os.path.join(dest, "model.json")) or {}
            changed = [name for name in manifest["files"]
                       if not os.path.isfile(os.path.join(dest, name))
                       or os.path.islink(os.path.join(dest, name))
                       or sha256_file(os.path.join(staging, name))
                       != sha256_file(os.path.join(dest, name))]
            if changed:
                for name in changed:
                    target = os.path.join(dest, name)
                    source = os.path.join(staging, name)
                    fd, tmp = tempfile.mkstemp(dir=dest, prefix=".model-")
                    try:
                        with os.fdopen(fd, "wb") as out:
                            with open(source, "rb") as src:
                                shutil.copyfileobj(src, out)
                            os.fchmod(out.fileno(), os.stat(source).st_mode & 0o7777)
                        os.replace(tmp, target)
                        if not stat.S_ISREG(os.lstat(target).st_mode) or \
                                sha256_file(target) != sha256_file(source):
                            os.unlink(target)
                            raise RuntimeError(f"installed {name} does not match the staged model")
                    finally:
                        if os.path.exists(tmp):
                            os.unlink(tmp)
                manifest["added"] = old.get("added") or manifest["added"]
                self.cj.write_json(os.path.join(dest, "model.json"), manifest)
                self.log(folder, f"install: updated {dest} with {', '.join(changed)}")
            else:
                self.log(folder, f"install: {manifest['id']} is already in the library")
            return manifest["id"]
        shutil.rmtree(dest, ignore_errors=True)
        self.cj.write_json(os.path.join(staging, "model.json"), manifest)
        os.rename(staging, dest)
        self.log(folder, f"install: wrote {dest} ({manifest['size_bytes'] >> 20} MB, "
                         f"{len(manifest['files'])} files) and its model.json")
        return manifest["id"]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--exec"]:
        if len(argv) < 2:
            sys.exit("--exec <script> [args...]")
        exec_exporter(argv[1], argv[2:])
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", default=os.environ.get("DIYKEY_CONVERT_JOBS"),
                    help="the jobs folder the console writes (DIYKEY_CONVERT_JOBS)")
    ap.add_argument("--library", default=os.environ.get("DIYKEY_MODEL_LIBRARY"),
                    help="the model library (DIYKEY_MODEL_LIBRARY)")
    ap.add_argument("--work", default=None,
                    help="checkouts and downloads (default <jobs>/.work); removed after a job "
                         "that succeeds")
    default_clip = os.environ.get("DIYKEY_CLIP_EXPORT_PYTHON") or (
        "/clip-venv/bin/python" if os.path.exists("/clip-venv/bin/python") else None)
    ap.add_argument("--clip-python", default=default_clip,
                    help="the python of export_clip.py's own venv")
    ap.add_argument("--once", action="store_true", help="exit when the queue is empty")
    ap.add_argument("--rknn-target", default=os.environ.get("DIYKEY_RKNN_TARGET"),
                    help="also build an RKNN model of a COCO detector or face export for this "
                         "target (DIYKEY_RKNN_TARGET, e.g. rk3588)")
    ap.add_argument("--rknn-python", default=os.environ.get("DIYKEY_RKNN_PYTHON"),
                    help="Python of the RKNN Toolkit2 venv (DIYKEY_RKNN_PYTHON); defaults to "
                         "this interpreter")
    args = ap.parse_args(argv)
    if not args.jobs or not args.library:
        ap.error("--jobs and --library (or DIYKEY_CONVERT_JOBS and DIYKEY_MODEL_LIBRARY) are "
                 "required")
    conv = Converter(args.jobs, args.library, args.work, clip_python=args.clip_python,
                     rknn_target=args.rknn_target, rknn_python=args.rknn_python)
    if not conv.lock():
        print(f"another converter is already serving {conv.jobs}", file=sys.stderr)
        return 1

    def stop(*_):
        conv.stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    print(f"converter: watching {conv.jobs}, installing into {conv.library}", flush=True)
    conv.serve(once=args.once)
    return 0


if __name__ == "__main__":
    sys.exit(main())
