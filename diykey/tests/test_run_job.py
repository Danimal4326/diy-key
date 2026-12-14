# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the converter (tools/model_export/run_job.py) with fake exporter scripts: no
torch, no downloads (the fake fetch reads a file:// URL)."""
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_SCRIPTS = os.path.join(os.path.dirname(_ROOT), "tools", "model_export")
# run_job is a tool run by path in the converter container, not part of the package.
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from diykey.library import converter  # noqa: E402
import run_job  # noqa: E402

HAS_ORT = importlib.util.find_spec("onnxruntime") is not None


def _varint(n):
    out = bytearray()
    while True:
        b, n = n & 0x7F, n >> 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _field(num, payload):
    if isinstance(payload, int):
        return _varint(num << 3) + _varint(payload)
    if isinstance(payload, str):
        payload = payload.encode()
    return _varint(num << 3 | 2) + _varint(len(payload)) + payload


def tiny_onnx():
    """An Identity model, input x [batch, 3] -> output y, written as raw protobuf (no onnx)."""
    def value_info(name):
        dims = _field(1, _field(2, "batch")) + _field(1, _field(1, 3))
        tensor = _field(1, 1) + _field(2, dims)
        return _field(1, name) + _field(2, _field(1, tensor))
    node = _field(1, "x") + _field(2, "y") + _field(4, "Identity")
    graph = (_field(1, node) + _field(2, "g") + _field(11, value_info("x"))
             + _field(12, value_info("y")))
    return _field(1, 8) + _field(7, graph) + _field(8, _field(2, 17))


FAKE_COMMON = '''
import hashlib, os, sys, urllib.request

def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()

def fetch(url, dest, digest):
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as r, open(dest + ".part", "wb") as f:
        for block in iter(lambda: r.read(1 << 12), b""):
            f.write(block)
    if sha256(dest + ".part") != digest:
        os.remove(dest + ".part")
        sys.exit(f"{url}: sha256 mismatch")
    os.replace(dest + ".part", dest)
    return dest

def checkout(url, ref, dest):
    os.makedirs(dest, exist_ok=True)
    return dest
'''

EXPORT_OK = '''
import os, shutil, sys
from _common import fetch, checkout
work, out = sys.argv[1], sys.argv[2]
checkout("https://example.invalid/repo.git", "0123456789abcdef0123", os.path.join(work, "src"))
src = fetch(os.environ["FAKE_URL"], os.path.join(work, "weights.bin"), os.environ["FAKE_SHA"])
print("exporting with", os.environ.get("OMP_NUM_THREADS"), "threads")
shutil.copyfile(src, os.path.join(out, "fake.onnx"))
open(os.path.join(out, "FAKE-LICENSE"), "w").write("MIT\\n")
import onnxruntime
onnxruntime.InferenceSession(os.path.join(out, "fake.onnx"), providers=["CPUExecutionProvider"])
print("wrote fake.onnx")
'''

EXPORT_FAIL = '''
import os, sys
open(os.path.join(sys.argv[2], "half.onnx"), "w").write("x")
print("checking against torch")
sys.exit("export does not match the original; nothing written")
'''

EXPORT_SLOW = '''
import os, sys, time
open(os.path.join(sys.argv[2], "half.onnx"), "w").write("x")
open(os.path.join(sys.argv[1], "pid"), "w").write(str(os.getpid()))
print("started", flush=True)
time.sleep(60)
'''

EXPORT_KILLED = '''
import os, signal
os.kill(os.getpid(), signal.SIGKILL)
'''

EXPORT_NOTHING = '''
print("done, but wrote nothing")
'''


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # a zombie child of ours counts as gone
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return True


class Recording(run_job.Converter):
    """Keeps a copy of every status written, to check the step order."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.history = []

    def set_status(self, folder, status, **fields):
        super().set_status(folder, status, **fields)
        self.history.append((os.path.basename(folder), dict(status)))


class TestRunJob(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        t = self.tmp.name
        self.jobs, self.lib = os.path.join(t, "jobs"), os.path.join(t, "lib")
        self.scripts = os.path.join(t, "scripts")
        os.makedirs(self.scripts)
        with open(os.path.join(self.scripts, "_common.py"), "w") as f:
            f.write(FAKE_COMMON)
        for name, body in (("export_ok.py", EXPORT_OK), ("export_fail.py", EXPORT_FAIL),
                           ("export_slow.py", EXPORT_SLOW), ("export_killed.py", EXPORT_KILLED),
                           ("export_nothing.py", EXPORT_NOTHING)):
            with open(os.path.join(self.scripts, name), "w") as f:
                f.write(textwrap.dedent(body))
        weights = os.path.join(t, "weights.onnx")
        self.onnx = tiny_onnx()
        with open(weights, "wb") as f:
            f.write(self.onnx)
        os.environ["FAKE_URL"] = "file://" + weights
        os.environ["FAKE_SHA"] = hashlib.sha256(self.onnx).hexdigest()
        self.addCleanup(os.environ.pop, "FAKE_URL", None)
        self.addCleanup(os.environ.pop, "FAKE_SHA", None)

        def exporter(id_, script, entry="fake.onnx"):
            return {"id": id_, "script": script, "name": "Fake", "kind": "reid",
                    "entry": entry, "licence": "MIT", "needs_ack": "", "approx_bytes": 1000,
                    "download_bytes": None, "approx_minutes": 0.05, "memory": "about 1 GB",
                    "pins": {"REF": "0123456789abcdef0123", "WEIGHTS_SHA256": "ab" * 32}}
        self.exporters = {"ok": exporter("ok", "export_ok.py"),
                          "fail": exporter("fail", "export_fail.py"),
                          "slow": exporter("slow", "export_slow.py"),
                          "killed": exporter("killed", "export_killed.py"),
                          "nothing": exporter("nothing", "export_nothing.py")}
        converter.BY_ID.update(self.exporters)
        self.addCleanup(lambda: [converter.BY_ID.pop(k, None) for k in self.exporters])

    def converter(self):
        conv = Recording(self.jobs, self.lib, exporters=self.exporters,
                         scripts_dir=self.scripts, nice=0)
        self.assertTrue(conv.lock())
        self.addCleanup(conv._lock.close)
        return conv

    def queue(self, exporter):
        return converter.create(exporter, True, root=self.jobs, docker=True,
                                   environ={"DIYKEY_MODEL_LIBRARY": self.lib})["id"]

    def status(self, job_id):
        return converter.read_json(os.path.join(self.jobs, job_id, "status.json"))

    def log(self, job_id):
        with open(os.path.join(self.jobs, job_id, "log.txt")) as f:
            return f.read()

    def leftovers(self):
        return [n for n in os.listdir(self.lib) if n.startswith(".")]

    def test_a_failed_rknn_conversion_is_only_logged(self):
        with mock.patch.object(run_job.rknn_convert, "convert_folder",
                               side_effect=RuntimeError("boom")):
            conv = self.converter()
            conv.rknn_target = "rk3588"
            with self.assertRaises(RuntimeError):
                conv._rknn(self.lib, self.lib, "coco-detector")

    def test_face_pair_runs_the_rknn_step(self):
        face = dict(self.exporters["ok"], id="face_pair", kind="face-pair", entry=".")
        self.exporters["face_pair"] = face
        converter.BY_ID["face_pair"] = face
        self.addCleanup(converter.BY_ID.pop, "face_pair", None)
        job_id = self.queue("face_pair")
        conv = self.converter()
        conv.rknn_target = "rk3588"
        with mock.patch.object(run_job.rknn_convert, "convert_folder",
                               return_value=[]) as convert:
            conv.serve(once=True)
        convert.assert_called_once()
        self.assertEqual(self.status(job_id)["state"], "done", self.log(job_id))

    def test_existing_file_is_replaced_when_its_content_changes(self):
        os.makedirs(self.lib, exist_ok=True)
        conv = self.converter()
        exporter = dict(self.exporters["ok"], id="face_pair", kind="face-pair",
                        entry=".", model_name="YuNet + SFace")
        first = os.path.join(self.tmp.name, "staging1")
        os.makedirs(first)
        with open(os.path.join(first, "fake.onnx"), "wb") as f:
            f.write(self.onnx)
        with open(os.path.join(first, "RetinaFace_mobile320.rknn"), "wb") as f:
            f.write(b"old")
        model_id = conv._install(self.jobs, first, exporter, {"inputs": [], "outputs": []})
        dest = os.path.join(self.lib, model_id)
        second = os.path.join(self.tmp.name, "staging2")
        os.makedirs(second)
        with open(os.path.join(second, "fake.onnx"), "wb") as f:
            f.write(self.onnx)
        with open(os.path.join(second, "RetinaFace_mobile320.rknn"), "wb") as f:
            f.write(b"new")
        second_id = conv._install(self.jobs, second, exporter, {"inputs": [], "outputs": []})
        self.assertEqual(second_id, model_id)
        with open(os.path.join(dest, "RetinaFace_mobile320.rknn"), "rb") as f:
            self.assertEqual(f.read(), b"new")

    def test_replacing_a_symlinked_model_file_does_not_write_through_it(self):
        os.makedirs(self.lib, exist_ok=True)
        conv = self.converter()
        exporter = dict(self.exporters["ok"], id="face_pair", kind="face-pair",
                        entry=".", model_name="YuNet + SFace")
        first = os.path.join(self.tmp.name, "staging1")
        os.makedirs(first)
        with open(os.path.join(first, "fake.onnx"), "wb") as f:
            f.write(self.onnx)
        with open(os.path.join(first, "RetinaFace_mobile320.rknn"), "wb") as f:
            f.write(b"old")
        model_id = conv._install(self.jobs, first, exporter, {"inputs": [], "outputs": []})
        dest = os.path.join(self.lib, model_id)
        target = os.path.join(self.tmp.name, "target")
        with open(target, "wb") as f:
            f.write(b"target-old")
        os.unlink(os.path.join(dest, "RetinaFace_mobile320.rknn"))
        os.symlink(target, os.path.join(dest, "RetinaFace_mobile320.rknn"))
        second = os.path.join(self.tmp.name, "staging2")
        os.makedirs(second)
        with open(os.path.join(second, "fake.onnx"), "wb") as f:
            f.write(self.onnx)
        with open(os.path.join(second, "RetinaFace_mobile320.rknn"), "wb") as f:
            f.write(b"new")
        conv._install(self.jobs, second, exporter, {"inputs": [], "outputs": []})
        self.assertFalse(os.path.islink(os.path.join(dest, "RetinaFace_mobile320.rknn")))
        with open(os.path.join(dest, "RetinaFace_mobile320.rknn"), "rb") as f:
            self.assertEqual(f.read(), b"new")
        with open(target, "rb") as f:
            self.assertEqual(f.read(), b"target-old")

    def test_existing_model_gets_the_new_rknn_files(self):
        os.makedirs(self.lib, exist_ok=True)
        conv = self.converter()
        exporter = self.exporters["ok"]
        first = os.path.join(self.tmp.name, "staging1")
        os.makedirs(first)
        with open(os.path.join(first, "fake.onnx"), "wb") as f:
            f.write(self.onnx)
        model_id = conv._install(self.jobs, first, exporter, {"inputs": [], "outputs": []})
        dest = os.path.join(self.lib, model_id)
        second = os.path.join(self.tmp.name, "staging2")
        os.makedirs(second)
        with open(os.path.join(second, "fake.onnx"), "wb") as f:
            f.write(self.onnx)
        with open(os.path.join(second, "fake.onnx.rknn"), "wb") as f:
            f.write(b"rknn")
        second_id = conv._install(self.jobs, second, exporter, {"inputs": [], "outputs": []})
        self.assertEqual(second_id, model_id)
        self.assertTrue(os.path.isfile(os.path.join(dest, "fake.onnx.rknn")))
        with open(os.path.join(dest, "model.json")) as f:
            self.assertIn("fake.onnx.rknn", json.load(f)["files"])

    @unittest.skipUnless(HAS_ORT, "onnxruntime not installed")
    def test_success_installs_model_and_manifest(self):
        job_id = self.queue("ok")
        conv = self.converter()
        conv.serve(once=True)
        st = self.status(job_id)
        self.assertEqual(st["state"], "done", self.log(job_id))
        self.assertEqual((st["progress"], st["step"], st["error"]), (1.0, "install", ""))
        self.assertTrue(st["started"] and st["finished"])
        steps = []
        for _, h in conv.history:
            if h["step"] and h["step"] not in steps:
                steps.append(h["step"])
        self.assertEqual(steps, [s for s in converter.STEPS if s != "rknn"])
        progress = [h["progress"] for _, h in conv.history]
        self.assertEqual(progress, sorted(progress))

        digest = hashlib.sha256(self.onnx).hexdigest()
        self.assertEqual(st["model_id"], f"fake-{digest[:8]}")
        folder = os.path.join(self.lib, st["model_id"])
        with open(os.path.join(folder, "model.json")) as f:
            m = json.load(f)
        self.assertEqual(set(m), {"id", "name", "kind", "files", "entry", "size_bytes", "sha256",
                                  "source", "licence", "added", "converted_from", "checked"})
        self.assertEqual(m["id"], st["model_id"])
        self.assertEqual((m["name"], m["kind"], m["entry"], m["source"], m["licence"]),
                         ("fake.onnx", "reid", "fake.onnx", "convert:ok", "MIT"))
        self.assertEqual(m["files"], ["FAKE-LICENSE", "fake.onnx"])
        self.assertEqual(m["sha256"], digest)
        self.assertEqual(m["size_bytes"], len(self.onnx) + 4)
        self.assertEqual(m["converted_from"],
                         "export_ok.py: commit 0123456789ab, weights sha256 abababababab")
        self.assertEqual(m["checked"]["inputs"],
                         [{"name": "x", "shape": ["batch", 3], "type": "tensor(float)"}])
        self.assertEqual(m["checked"]["outputs"][0]["name"], "y")
        self.assertEqual(self.leftovers(), [])
        self.assertFalse(os.path.exists(os.path.join(self.jobs, ".work", "ok")))
        log = self.log(job_id)
        for text in ("exporting with 8 threads", "verify: weights.bin matches its pinned sha256",
                     "verify: src is at the pinned commit", "check: x ['batch', 3]",
                     "install: wrote"):
            self.assertIn(text, log)
        self.assertNotIn(run_job.MARK, log)

        again = self.queue("ok")
        conv.serve(once=True)
        self.assertEqual(self.status(again)["model_id"], st["model_id"])
        self.assertIn("already in the library", self.log(again))

    def test_failure_keeps_the_error_and_removes_partial_output(self):
        job_id = self.queue("fail")
        self.converter().serve(once=True)
        st = self.status(job_id)
        self.assertEqual(st["state"], "failed")
        self.assertIn("export does not match the original; nothing written", st["error"])
        self.assertIn("export_fail.py exited with code 1", st["error"])
        self.assertIn("checking against torch", self.log(job_id))
        self.assertEqual(os.listdir(self.lib), [])

    def test_killed_exporter_reads_as_out_of_memory(self):
        job_id = self.queue("killed")
        self.converter().serve(once=True)
        st = self.status(job_id)
        self.assertEqual(st["state"], "failed")
        self.assertIn("out of memory", st["error"])
        self.assertIn("about 1 GB", st["error"])

    def test_missing_output_fails(self):
        job_id = self.queue("nothing")
        self.converter().serve(once=True)
        self.assertIn("wrote no fake.onnx", self.status(job_id)["error"])
        self.assertEqual(self.leftovers(), [])

    def test_cancel_stops_the_exporter_and_cleans_up(self):
        job_id = self.queue("slow")
        conv = self.converter()
        runner = threading.Thread(target=conv.serve, kwargs={"once": True})
        runner.start()
        pid_file = os.path.join(self.jobs, ".work", "slow", "pid")
        deadline = time.time() + 20
        while not os.path.exists(pid_file) and time.time() < deadline:
            time.sleep(0.05)
        with open(pid_file) as f:
            pid = int(f.read())
        self.assertEqual(self.status(job_id)["state"], "running")
        converter.cancel(job_id, root=self.jobs, docker=True, environ={})
        runner.join(20)
        self.assertFalse(runner.is_alive())
        st = self.status(job_id)
        self.assertEqual(st["state"], "cancelled")
        self.assertFalse(_alive(pid))
        self.assertEqual(self.leftovers(), [])
        self.assertFalse(os.path.exists(os.path.join(self.jobs, ".work", "slow")))
        self.assertIn("cancelled; partial files removed", self.log(job_id))

    def test_shutdown_fails_the_running_job(self):
        job_id = self.queue("slow")
        conv = self.converter()
        runner = threading.Thread(target=conv.serve)
        runner.start()
        deadline = time.time() + 20
        while (self.status(job_id) or {}).get("state") != "running" and time.time() < deadline:
            time.sleep(0.05)
        conv.stopping = True
        runner.join(20)
        self.assertFalse(runner.is_alive())
        st = self.status(job_id)
        self.assertEqual(st["state"], "failed")
        self.assertIn("stopped during this job", st["error"])

    def test_cancelled_before_start_never_runs(self):
        job_id = self.queue("fail")
        converter.cancel(job_id, root=self.jobs, docker=True, environ={})
        self.converter().serve(once=True)
        self.assertEqual(self.status(job_id)["state"], "cancelled")
        self.assertNotIn("checking against torch", self.log(job_id))

    def test_jobs_run_oldest_first_and_unknown_exporters_fail(self):
        first = self.queue("nothing")
        time.sleep(1.1)  # ids sort by their creation second
        second = self.queue("fail")
        os.makedirs(os.path.join(self.jobs, "20200101-000000-gone-abcdef"))
        converter.write_json(os.path.join(self.jobs, "20200101-000000-gone-abcdef",
                                             "job.json"), {"exporter": "gone"})
        conv = self.converter()
        conv.serve(once=True)
        order = []
        for job_id, _ in conv.history:
            if job_id not in order:
                order.append(job_id)
        self.assertEqual(order, ["20200101-000000-gone-abcdef", first, second])
        self.assertIn("unknown exporter", self.status(order[0])["error"])
        self.assertEqual(self.status(first)["state"], "failed")
        self.assertEqual(self.status(second)["state"], "failed")

    def test_recover_fails_jobs_left_running(self):
        job_id = self.queue("fail")
        converter.write_json(os.path.join(self.jobs, job_id, "status.json"),
                                {**converter.blank_status(), "state": "running"})
        os.makedirs(os.path.join(self.lib, f".convert-{job_id}"))
        self.converter().serve(once=True)
        st = self.status(job_id)
        self.assertEqual(st["state"], "failed")
        self.assertIn("stopped during this job", st["error"])
        self.assertEqual(self.leftovers(), [])

    def test_one_converter_per_folder_and_heartbeat(self):
        conv = self.converter()
        other = run_job.Converter(self.jobs, self.lib)
        self.assertFalse(other.lock())
        other._lock.close()
        conv.serve(once=True)
        self.assertTrue(converter.converter_alive(self.jobs))
        self.assertEqual(converter.read_heartbeat(self.jobs)["pid"], os.getpid())

    def test_clip_needs_its_own_python(self):
        clip = dict(self.exporters["ok"], id="clipish", python="clip")
        self.exporters["clipish"] = clip
        converter.BY_ID["clipish"] = clip
        self.addCleanup(converter.BY_ID.pop, "clipish", None)
        job_id = self.queue("clipish")
        self.converter().serve(once=True)
        self.assertIn("--clip-python", self.status(job_id)["error"])


class TestHelpers(unittest.TestCase):
    def test_slug(self):
        self.assertEqual(run_job.slug("OSNet_ain x1.0"), "osnet-ain-x1-0")
        self.assertEqual(run_job.slug("..//"), "model")

    def test_face_pair_id_ignores_the_optional_rknn_file(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("face_detection_yunet_2023mar.onnx",
                         "face_recognition_sface_2021dec.onnx",
                         "RetinaFace_mobile320.onnx"):
                with open(os.path.join(d, name), "wb") as f:
                    f.write(name.encode())
            exporter = {"id": "face_pair", "kind": "face-pair", "entry": ".",
                        "model_name": "YuNet + SFace", "licence": "MIT / Apache-2.0",
                        "script": "export_face.py", "pins": {"REF": "x"}}
            first = run_job.build_manifest(d, exporter, converter,
                                           {"inputs": [], "outputs": []})
            with open(os.path.join(d, "RetinaFace_mobile320.rknn"), "wb") as f:
                f.write(b"rknn")
            second = run_job.build_manifest(d, exporter, converter,
                                            {"inputs": [], "outputs": []})
        self.assertEqual(first["id"], second["id"])
        self.assertNotEqual(first["sha256"], second["sha256"])

    def test_folder_manifest_hashes_the_file_list(self):
        with tempfile.TemporaryDirectory() as d:
            for name, text in (("a.xml", "a"), ("b.bin", "bb")):
                with open(os.path.join(d, name), "w") as f:
                    f.write(text)
            exp = {"id": "clip", "entry": ".", "model_name": "clip-vit-l-14", "kind": "clip",
                   "licence": "MIT", "script": "export_clip.py", "pins": {"HF_REV": "f" * 40}}
            m = run_job.build_manifest(d, exp, converter, {"inputs": [], "outputs": []})
        listing = "".join(f"{hashlib.sha256(t.encode()).hexdigest()}  {n}\n"
                          for n, t in (("a.xml", "a"), ("b.bin", "bb")))
        self.assertEqual(m["sha256"], hashlib.sha256(listing.encode()).hexdigest())
        self.assertEqual((m["name"], m["entry"], m["size_bytes"]), ("clip-vit-l-14", ".", 3))
        self.assertTrue(m["id"].startswith("clip-vit-l-14-"))

    def test_clip_ir_inputs_from_its_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "manifest.json"), "w") as f:
                json.dump({"embedding": {"dim": 768},
                           "image": {"xml": "i.xml", "input": "pixel_values",
                                     "shape": [-1, 3, 224, 224], "dtype": "float32",
                                     "output": "embeds"},
                           "text": {"xml": "t.xml", "input": "input_ids", "shape": [-1, 77],
                                    "dtype": "int64", "output": "embeds"}}, f)
            checked = run_job.check_output(d, ".")
        self.assertEqual([i["name"] for i in checked["inputs"]], ["pixel_values", "input_ids"])
        self.assertEqual(checked["outputs"][0]["shape"], [-1, 768])


if __name__ == "__main__":
    unittest.main()
