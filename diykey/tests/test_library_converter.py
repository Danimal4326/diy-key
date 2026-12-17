# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the conversion job folder (convert_jobs.py) and the web UI's converter routes."""
import ast
import json
import os
import re
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from http.server import ThreadingHTTPServer
from unittest import mock
from urllib import error, request

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_REPO = os.path.dirname(_ROOT)
_SCRIPTS = os.path.join(_REPO, "tools", "model_export")

from diykey.library import converter
from diykey.webui import server as webui


def _script_constants(path):
    """Module-level string constants of an exporter, without importing it (torch)."""
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    out = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
            out[node.targets[0].id] = node.value.value
    return out


class TestExporterTable(unittest.TestCase):
    def test_seven_exporters_with_the_fields_the_page_shows(self):
        rows = converter.exporters()
        self.assertEqual([r["id"] for r in rows],
                         ["yolov9", "ram_plus", "clip", "osnet", "gfpgan", "face_pair",
                          "owlv2"])
        for r in rows:
            for key in ("id", "kind", "output", "approx_bytes", "approx_minutes", "licence",
                        "needs_ack", "source", "pin", "script", "entry", "setting"):
                self.assertIn(key, r)
            self.assertNotIn("python", r)
        acks = {r["id"]: r["needs_ack"] for r in rows if r["needs_ack"]}
        self.assertEqual(acks, {"yolov9": "gpl", "gfpgan": "notices"})

    @unittest.skipUnless(os.path.isdir(_SCRIPTS), "tools/model_export not in this checkout")
    def test_pins_match_the_scripts(self):
        for e in converter.EXPORTERS:
            consts = _script_constants(os.path.join(_SCRIPTS, e["script"]))
            for key, value in e["pins"].items():
                self.assertEqual(consts.get(key), value, f"{e['script']} {key}")

    @unittest.skipUnless(os.path.isdir(_SCRIPTS) and os.path.isfile(os.path.join(_REPO, "docs", "reference", "models.md")),
                         "tools/model_export or docs/ not in this checkout")
    def test_entries_and_licences_match_the_scripts_and_readme(self):
        with open(os.path.join(_SCRIPTS, "README.md"), encoding="utf-8") as f:
            readme = f.read()
        with open(os.path.join(_REPO, "docs", "reference", "models.md"), encoding="utf-8") as f:
            models_doc = f.read()
        rows = {m.group(1): m.group(0) for m in re.finditer(r"^\| `(export_\w+\.py)` \|.*$",
                                                             readme, re.M)}
        for e in converter.EXPORTERS:
            with open(os.path.join(_SCRIPTS, e["script"]), encoding="utf-8") as f:
                source = f.read()
            if e["entry"] != ".":
                stem = os.path.splitext(e["entry"])[0]
                self.assertTrue(stem in source or stem.replace("-320", "-") in source,
                                f"{e['script']} does not write {e['entry']}")
            self.assertIn(e["licence"].split(" ")[0], rows[e["script"]])
            self.assertIn(f"`{e['setting']}`", models_doc)
            self.assertIn(e["script"], models_doc)

    def test_pin_text(self):
        self.assertEqual(converter.pin_text("osnet"),
                         "export_osnet.py: revision a5c5cc037c24, weights sha256 8a07e8da3894")


class JobsCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = os.path.join(self.tmp.name, "jobs")
        self.lib = os.path.join(self.tmp.name, "lib")
        self.kw = {"root": self.root, "environ": {"DIYKEY_MODEL_LIBRARY": self.lib},
                   "docker": True}

    def status(self, job_id, **fields):
        converter.write_json(os.path.join(self.root, job_id, "status.json"),
                                {**converter.blank_status(), **fields})

    def beat(self, age_s=0):
        at = datetime.now(timezone.utc) - timedelta(seconds=age_s)
        converter.write_json(os.path.join(self.root, converter.HEARTBEAT),
                                {"pid": 1, "beat": at.isoformat()})


class TestCreate(JobsCase):
    def test_writes_job_json_and_starts_queued(self):
        rec = converter.create("osnet", **self.kw)
        self.assertRegex(rec["id"], r"^\d{8}-\d{6}-osnet-[0-9a-f]{6}$")
        with open(os.path.join(self.root, rec["id"], "job.json")) as f:
            job = json.load(f)
        self.assertEqual(set(job), {"id", "exporter", "kind", "created", "ack"})
        self.assertEqual((job["exporter"], job["kind"], job["ack"]), ("osnet", "reid", False))
        self.assertEqual(rec["state"], "queued")
        self.assertFalse(os.path.exists(os.path.join(self.root, rec["id"], "status.json")))
        self.assertEqual([n for n in os.listdir(self.root) if n.startswith(".")], [])

    def test_licence_ack_required(self):
        with self.assertRaises(converter.JobError) as cm:
            converter.create("yolov9", False, **self.kw)
        self.assertEqual(cm.exception.status, 400)
        with self.assertRaises(converter.JobError):
            converter.create("gfpgan", "yes", **self.kw)
        self.assertEqual(converter.create("gfpgan", True, **self.kw)["ack"], True)

    def test_unknown_exporter(self):
        for bad in ("nope", "", None, "../osnet"):
            with self.assertRaises(converter.JobError):
                converter.create(bad, True, **self.kw)

    def test_one_active_job_per_exporter(self):
        first = converter.create("osnet", **self.kw)
        with self.assertRaises(converter.JobError) as cm:
            converter.create("osnet", **self.kw)
        self.assertEqual(cm.exception.status, 409)
        converter.create("owlv2", **self.kw)
        self.status(first["id"], state="running")
        with self.assertRaises(converter.JobError):
            converter.create("osnet", **self.kw)
        self.status(first["id"], state="failed")
        self.assertEqual(converter.create("osnet", **self.kw)["state"], "queued")

    def test_read_only_library_refused(self):
        os.makedirs(self.lib)
        with mock.patch.object(converter.os, "access", return_value=False):
            with self.assertRaises(converter.JobError) as cm:
                converter.create("osnet", **self.kw)
        self.assertEqual(cm.exception.status, 409)
        self.assertIn("read-only", str(cm.exception))

    def test_old_finished_jobs_pruned(self):
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        ids = []
        for i in range(converter.KEEP_JOBS + 3):
            rec = converter.create("osnet", **self.kw, now=base + timedelta(minutes=i))
            self.status(rec["id"], state="done")
            ids.append(rec["id"])
        left = converter.job_ids(self.root)
        self.assertEqual(len(left), converter.KEEP_JOBS)
        self.assertNotIn(ids[0], left)


class TestCancel(JobsCase):
    def test_queued_job_reads_cancelled_at_once(self):
        rec = converter.create("osnet", **self.kw)
        out = converter.cancel(rec["id"], **self.kw)
        self.assertTrue(os.path.exists(os.path.join(self.root, rec["id"], "cancel")))
        self.assertEqual(out["state"], "cancelled")
        self.assertTrue(out["cancel_requested"])

    def test_running_job_stays_running_until_the_converter_stops_it(self):
        rec = converter.create("osnet", **self.kw)
        self.status(rec["id"], state="running", step="export", progress=0.5)
        out = converter.cancel(rec["id"], **self.kw)
        self.assertEqual(out["state"], "running")
        self.assertTrue(out["cancel_requested"])

    def test_finished_and_unknown_jobs(self):
        rec = converter.create("osnet", **self.kw)
        self.status(rec["id"], state="done")
        with self.assertRaises(converter.JobError) as cm:
            converter.cancel(rec["id"], **self.kw)
        self.assertEqual(cm.exception.status, 409)
        for bad in ("../../etc", "20260101-000000-osnet-abcdef", "", None):
            with self.assertRaises(converter.JobError) as cm:
                converter.cancel(bad, **self.kw)
            self.assertEqual(cm.exception.status, 404)


class TestRecent(JobsCase):
    def test_newest_first_with_status_and_log_tail(self):
        base = datetime.now(timezone.utc) - timedelta(minutes=5)
        a = converter.create("osnet", **self.kw, now=base)
        b = converter.create("owlv2", **self.kw, now=base + timedelta(seconds=1))
        self.status(a["id"], state="done", progress=1, step="install", model_id="m-1")
        with open(os.path.join(self.root, a["id"], "log.txt"), "w") as f:
            f.write("".join(f"line {i}\n" for i in range(50)))
        self.beat()
        jobs = converter.recent(**self.kw)
        self.assertEqual([j["id"] for j in jobs], [b["id"], a["id"]])
        self.assertEqual(jobs[1]["state"], "done")
        self.assertEqual(jobs[1]["model_id"], "m-1")
        self.assertEqual(jobs[1]["log"][-1], "line 49")
        self.assertEqual(len(jobs[1]["log"]), converter.LOG_TAIL_LINES)
        self.assertEqual(jobs[0]["hint"], "")
        self.assertEqual(len(converter.recent(n=1, **self.kw)), 1)

    def test_missing_folder_is_empty(self):
        self.assertEqual(converter.recent(**self.kw), [])

    def test_queued_job_without_a_converter_says_how_to_start_one(self):
        rec = converter.create("osnet", **self.kw)
        created = datetime.now(timezone.utc).timestamp()
        early = converter.recent(**self.kw, now=created + 1)[0]
        self.assertEqual(early["hint"], "")
        late = converter.recent(**self.kw, now=created + converter.QUEUE_GRACE_S + 1)[0]
        self.assertEqual(late["id"], rec["id"])
        self.assertIn(converter.DOCKER_START, late["hint"])
        host = dict(self.kw, docker=False)
        late = converter.recent(**host, now=created + converter.QUEUE_GRACE_S + 1)[0]
        self.assertIn("run_job.py --jobs " + self.root, late["hint"])
        self.assertIn("--library " + self.lib, late["hint"])
        self.beat(age_s=converter.STALE_S + 5)
        stale = converter.recent(**self.kw, now=created + 60)[0]
        self.assertIn(converter.DOCKER_START, stale["hint"])
        self.beat()
        busy = converter.recent(**self.kw, now=time.time() + 1)[0]
        self.assertEqual(busy["hint"], "")

    def test_running_job_whose_converter_went_away(self):
        rec = converter.create("osnet", **self.kw)
        self.status(rec["id"], state="running", step="export", progress=0.4)
        self.beat(age_s=converter.STALE_S + 5)
        job = converter.recent(**self.kw)[0]
        self.assertEqual(job["state"], "running")
        self.assertIn("stopped during this job", job["hint"])

    def test_garbage_is_ignored(self):
        os.makedirs(os.path.join(self.root, "not-a-job"))
        os.makedirs(os.path.join(self.root, "20260101-000000-osnet-abcdef"))  # no job.json
        rec = converter.create("osnet", **self.kw)
        with open(os.path.join(self.root, rec["id"], "status.json"), "w") as f:
            f.write("{broken")
        self.assertEqual([j["id"] for j in converter.recent(**self.kw)], [rec["id"]])
        self.assertEqual(converter.recent(**self.kw)[0]["state"], "queued")

    def test_state_dir_positional_picks_the_default_folder(self):
        state = self.tmp.name
        rec = converter.create("osnet", state_dir=state, environ={}, docker=False)
        self.assertEqual([j["id"] for j in converter.recent(state, environ={})], [rec["id"]])
        self.assertTrue(os.path.isdir(os.path.join(state, "convert-jobs", rec["id"])))

    def test_default_roots(self):
        self.assertEqual(converter.jobs_root("/s", {}), "/s/convert-jobs")
        self.assertEqual(converter.jobs_root("/s", {"DIYKEY_CONVERT_JOBS": "/j"}), "/j")
        self.assertEqual(converter.library_root("/s", {}, docker=True), "/models-lib")
        self.assertEqual(converter.library_root("/s", {}, docker=False), "/s/models")
        self.assertEqual(converter.library_root("/s", {"DIYKEY_MODEL_LIBRARY": "/l"}), "/l")


class TestRoutes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name
        self.environ = {"DIYKEY_ENV_FILE": os.path.join(self.d, "diykey.env"),
                        "DIYKEY_MODEL_LIBRARY": os.path.join(self.d, "lib")}
        handler = webui.make_handler(self.d, "diy-key-1", "dev-1", {},
                                     '<meta name="csrf" content="{{CSRF}}">',
                                     ui_token="ui-secret", environ=self.environ,
                                     platform="linux")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        with request.urlopen(self.base + "/", timeout=5) as r:
            self.csrf = re.search(rb'content="([^"]+)"', r.read()).group(1).decode()

    def get(self, path):
        with request.urlopen(self.base + path, timeout=5) as r:
            return r.status, json.load(r)

    def post(self, path, body, ui_token="ui-secret", csrf=None):
        req = request.Request(self.base + path, data=json.dumps(body).encode(), method="POST",
                              headers={"Content-Type": "application/json",
                                       "X-CSRF-Token": self.csrf if csrf is None else csrf,
                                       "X-UI-Token": ui_token})
        try:
            with request.urlopen(req, timeout=5) as r:
                return r.status, json.load(r)
        except error.HTTPError as e:
            return e.code, json.load(e)

    def test_exporters(self):
        status, out = self.get("/api/convert/exporters")
        self.assertEqual(status, 200)
        self.assertEqual(len(out["exporters"]), 7)

    def test_writes_need_token_and_csrf(self):
        self.assertEqual(self.post("/api/convert", {"exporter": "osnet"}, ui_token="x")[0], 401)
        self.assertEqual(self.post("/api/convert", {"exporter": "osnet"}, csrf="x")[0], 403)
        self.assertEqual(self.post("/api/convert/cancel", {"id": "x"}, ui_token="")[0], 401)
        self.assertEqual(self.get("/api/convert/jobs")[1]["jobs"], [])

    def test_create_list_cancel(self):
        status, out = self.post("/api/convert", {"exporter": "osnet", "ack": False})
        self.assertEqual(status, 200)
        job = out["job"]
        self.assertEqual(job["state"], "queued")
        self.assertTrue(os.path.isdir(os.path.join(self.d, "convert-jobs", job["id"])))
        status, out = self.post("/api/convert", {"exporter": "osnet"})
        self.assertEqual((status, out["ok"]), (409, False))
        status, out = self.post("/api/convert", {"exporter": "yolov9"})
        self.assertEqual(status, 400)
        self.assertIn("licence", out["error"])
        self.assertEqual([j["id"] for j in self.get("/api/convert/jobs")[1]["jobs"]],
                         [job["id"]])
        status, out = self.post("/api/convert/cancel", {"id": job["id"]})
        self.assertEqual((status, out["job"]["state"]), (200, "cancelled"))
        self.assertEqual(self.post("/api/convert/cancel", {"id": job["id"]})[0], 409)
        self.assertEqual(self.post("/api/convert/cancel", {"id": "../x"})[0], 404)


if __name__ == "__main__":
    unittest.main()
