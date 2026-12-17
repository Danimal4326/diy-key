# SPDX-License-Identifier: AGPL-3.0-or-later
"""models_lib: listing, used_by, upload (zip safety, size limit), delete refusals, the model
server cache, and the webui.py routes."""
import importlib.util
import io
import json
import os
import re
import stat
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock
from urllib import request


from diykey.library import model_kinds
from diykey.library import store
from diykey.tests import tiny_onnx
from diykey.webui import server as webui
from diykey.webui import status_api
from diykey.webui import responses
from diykey.host import activity
from diykey.host import system_stats

HAS_ORT = importlib.util.find_spec("onnxruntime") is not None
GFPGAN = ([("input", [1, 3, 512, 512])], [("output", [1, 3, 512, 512])])
REID = ([("images", ["batch", 3, 256, 128])], [("reid", ["batch", 512])])
COCO_NAMES = repr({i: ("person" if i == 0 else f"class{i}") for i in range(80)})


def onnx_bytes(spec, metadata=None):
    return tiny_onnx.model(spec[0], spec[1], metadata)


def zip_bytes(entries):
    """entries: [(name, data)] or [(ZipInfo, data)]."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in entries:
            z.writestr(name, data)
    return buf.getvalue()


class LibCase(unittest.TestCase):
    """A state dir, an empty built-in folder and no extra mounts, so tests see only their own
    models whatever the host has."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name
        self.state = os.path.join(self.d, "state")
        self.builtin = os.path.join(self.d, "builtin")
        os.makedirs(self.state)
        os.makedirs(self.builtin)
        self.root = os.path.join(self.state, "models")
        self.env_file = os.path.join(self.state, "diykey.env")
        self.environ = {}
        for name, value in (("BUILTIN_DIR", self.builtin),
                            ("LPR_CACHE", os.path.join(self.d, "lpr-cache")),
                            ("EXTRA_DIRS", ())):
            patcher = mock.patch.object(store, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_env(self, text):
        with open(self.env_file, "w") as f:
            f.write(text)

    def listing(self, **kw):
        kw.setdefault("with_servers", False)
        return store.listing(self.state, self.env_file, self.environ, **kw)

    def item(self, listing, name):
        return next(i for i in listing["items"] if i["name"] == name)

    def add_library_model(self, model_id, kind="coco-detector", entry="model.onnx",
                          files=(("model.onnx", b"x" * 10),), checked=None):
        folder = os.path.join(self.root, model_id)
        os.makedirs(folder)
        for name, data in files:
            with open(os.path.join(folder, name), "wb") as f:
                f.write(data)
        with open(os.path.join(folder, "model.json"), "w") as f:
            json.dump({"id": model_id, "name": model_id, "kind": kind, "entry": entry,
                       "files": [{"path": n, "size_bytes": len(d)} for n, d in files],
                       "size_bytes": sum(len(d) for _, d in files), "sha256": "ab",
                       "source": "upload", "checked": checked or {"inputs": [],
                                                                  "outputs": []}}, f)
        return folder

    def upload(self, data, kind="gfpgan", name="model.onnx", length=None):
        return store.upload(io.BytesIO(data), len(data) if length is None else length,
                                 kind, name, self.state, environ=self.environ)


class TestSettings(unittest.TestCase):
    def test_library_root(self):
        self.assertEqual(store.library_root("/s", {}, docker=True), "/models-lib")
        self.assertEqual(store.library_root("/s", {}, docker=False), "/s/models")
        self.assertEqual(store.library_root("/s", {"DIYKEY_MODEL_LIBRARY": "/lib"}),
                         "/lib")

    def test_upload_max(self):
        self.assertEqual(store.upload_max({}), 4 << 30)
        self.assertEqual(store.upload_max({"DIYKEY_MODEL_UPLOAD_MAX": "512M"}), 512 << 20)
        self.assertEqual(store.upload_max({"DIYKEY_MODEL_UPLOAD_MAX": "1GiB"}), 1 << 30)
        self.assertEqual(store.upload_max({"DIYKEY_MODEL_UPLOAD_MAX": "1000"}), 1000)
        self.assertEqual(store.upload_max({"DIYKEY_MODEL_UPLOAD_MAX": "lots"}), 4 << 30)

    def test_safe_name(self):
        self.assertEqual(store.safe_name("../../etc/passwd"), "passwd")
        self.assertEqual(store.safe_name("..\\x\\.hidden"), "hidden")
        self.assertEqual(store.safe_name("a b;c.onnx"), "a_b_c.onnx")
        self.assertEqual(store.safe_name(""), "model.onnx")

    def test_models_url(self):
        self.assertEqual(store.models_url("http://192.0.2.5:8000/v3/chat/completions"),
                         "http://192.0.2.5:8000/v3/models")
        self.assertEqual(store.models_url("http://192.0.2.5:8001/v1/audio/transcriptions"),
                         "http://192.0.2.5:8001/v1/models")
        self.assertEqual(store.models_url("https://192.0.2.5/chat"),
                         "https://192.0.2.5/v1/models")


class TestListing(LibCase):
    def test_builtin_and_library_items(self):
        for name in (model_kinds.YUNET_FILE, model_kinds.SFACE_FILE, "yolov9-s-320.onnx"):
            open(os.path.join(self.builtin, name), "wb").close()
        os.makedirs(os.path.join(self.builtin, "reid"))
        for name in ("osnet_ain_x1_0_msmt17.onnx", "osnet_ain_x1_0_msmt17.json"):
            open(os.path.join(self.builtin, "reid", name), "wb").close()
        os.makedirs(os.path.join(self.d, "lpr-cache", "cct-s-v2-global-model"))
        self.add_library_model("yolo-t-1234abcd")
        out = self.listing()
        kinds = {i["name"]: (i["kind"], i["location"]) for i in out["items"]}
        self.assertEqual(kinds["YuNet + SFace"], ("face-pair", "built-in"))
        self.assertEqual(kinds["yolov9-s-320.onnx"], ("coco-detector", "built-in"))
        self.assertEqual(kinds["reid"], ("reid", "built-in"))
        self.assertEqual(kinds["cct-s-v2-global-model"], ("lpr-ocr", "built-in"))
        self.assertEqual(kinds["yolo-t-1234abcd"], ("coco-detector", "library"))
        reid = self.item(out, "reid")
        self.assertEqual(reid["entry"], os.path.join(self.builtin, "reid",
                                                     "osnet_ain_x1_0_msmt17.onnx"))
        self.assertTrue(reid["recommended"])
        builtin = self.item(out, "yolov9-s-320.onnx")
        self.assertFalse(builtin["deletable"])
        self.assertEqual(builtin["why_not"], "Part of the image")
        lib = self.item(out, "yolo-t-1234abcd")
        self.assertTrue(lib["deletable"], lib["why_not"])
        self.assertEqual(lib["entry"], os.path.join(self.root, "yolo-t-1234abcd", "model.onnx"))
        self.assertEqual(out["library"]["path"], self.root)
        self.assertEqual(out["library"]["used_bytes"], 10)
        self.assertEqual(out["settings"]["DIYKEY_RERANK_MODEL"], "reranker")
        self.assertNotIn("root", lib)

    def test_converter_manifest_and_staging(self):
        folder = os.path.join(self.root, "clip-vit-l-14-0123abcd")
        os.makedirs(folder)
        for name in ("clip-image.xml", "manifest.json"):
            with open(os.path.join(folder, name), "w") as f:
                f.write("{}")
        with open(os.path.join(folder, "model.json"), "w") as f:
            json.dump({"id": "clip-vit-l-14-0123abcd", "name": "clip-vit-l-14", "kind": "clip",
                       "files": ["clip-image.xml", "manifest.json"], "entry": ".",
                       "size_bytes": 4, "sha256": "0123abcd" * 8,
                       "source": "convert:clip", "checked": {"inputs": [], "outputs": []}}, f)
        os.makedirs(os.path.join(self.root, ".convert-20261205-000000-clip-abcdef"))
        out = self.listing()
        self.assertEqual([i["id"] for i in out["items"]], ["clip-vit-l-14-0123abcd"])
        item = out["items"][0]
        self.assertEqual(item["entry"], folder)
        self.assertEqual(item["files"], [{"path": "clip-image.xml", "size_bytes": 2},
                                         {"path": "manifest.json", "size_bytes": 2}])
        self.assertEqual(item["source"], "convert:clip")

    def test_folder_hash_matches_sha256sum(self):
        folder = os.path.join(self.d, "f")
        os.makedirs(os.path.join(folder, "onnx"))
        for name, data in (("tokenizer.json", b"t"), ("onnx/model.onnx", b"m")):
            with open(os.path.join(folder, name), "wb") as f:
                f.write(data)
        import hashlib
        h = {n: hashlib.sha256(d).hexdigest() for n, d in ((b"t", b"t"), (b"m", b"m"))}
        listing = f"{h[b't']}  tokenizer.json\n{h[b'm']}  onnx/model.onnx\n"
        self.assertEqual(store._sha256_folder(folder, store._files(folder)),
                         hashlib.sha256(listing.encode()).hexdigest())

    def test_loose_files_in_the_library_are_listed(self):
        os.makedirs(self.root)
        with open(os.path.join(self.root, "ram_tags.csv"), "w") as f:
            f.write("1\tperson\ttrue\n")
        with open(os.path.join(self.root, "notes.txt"), "w") as f:
            f.write("x")
        out = self.listing()
        self.assertEqual([i["kind"] for i in out["items"]], ["ram-tags"])
        self.assertTrue(out["items"][0]["deletable"])

    def test_configured_external_face_folder_is_listed(self):
        external = os.path.join(self.d, "models")
        os.makedirs(external)
        for name in (model_kinds.YUNET_FILE, model_kinds.SFACE_FILE):
            open(os.path.join(external, name), "wb").close()
        self.write_env(f"DIYKEY_FACE_MODELS={external}\n")
        face = self.item(self.listing(), "YuNet + SFace")
        self.assertEqual(face["kind"], "face-pair")
        self.assertEqual(face["location"], "library")
        self.assertEqual(face["path"], external)
        self.assertEqual(face["used_by"], ["enhance", "face"])
        self.assertFalse(face["deletable"])
        self.assertEqual(face["why_not"], "Set in diykey.env")

    def test_configured_external_detector_is_listed(self):
        external = os.path.join(self.d, "models")
        os.makedirs(external)
        detector = os.path.join(external, "yolov8n-640.onnx")
        open(detector, "wb").close()
        self.write_env(f"DIYKEY_RAM_MODEL={detector}\n")
        item = self.item(self.listing(), "yolov8n-640.onnx")
        self.assertEqual(item["kind"], "coco-detector")
        self.assertEqual(item["location"], "library")
        self.assertEqual(item["entry"], detector)
        self.assertEqual(item["used_by"], ["tags"])
        self.assertFalse(item["deletable"])

    def test_configured_external_model_wins_over_unknown_library_file(self):
        os.makedirs(self.root)
        model = os.path.join(self.root, "model.onnx")
        open(model, "wb").close()
        self.write_env(f"DIYKEY_RAM_MODEL={model}\n")
        out = self.listing()
        found = [i for i in out["items"]
                 if i["kind"] == "coco-detector" and i["path"] == model]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["entry"], model)
        self.assertEqual(found[0]["used_by"], ["tags"])

    def test_configured_local_lpr_folder_is_listed(self):
        folder = os.path.join(self.d, "plate-reader")
        os.makedirs(folder)
        open(os.path.join(folder, "ocr.onnx"), "wb").close()
        open(os.path.join(folder, "config.yaml"), "wb").close()
        self.write_env(f"DIYKEY_LPR_OCR_MODEL={folder}\n")
        item = self.item(self.listing(), "plate-reader")
        self.assertEqual(item["kind"], "lpr-ocr")
        self.assertEqual(item["path"], folder)
        self.assertEqual(item["used_by"], ["lpr"])
        self.assertFalse(item["deletable"])

    def test_configured_lpr_file_inside_the_listed_folder_is_not_duplicated(self):
        folder = os.path.join(self.root, "plate-reader")
        os.makedirs(folder)
        entry = os.path.join(folder, "ocr.onnx")
        open(entry, "wb").close()
        open(os.path.join(folder, "config.yaml"), "wb").close()
        self.write_env(f"DIYKEY_LPR_OCR_MODEL={entry}\n")
        found = [i for i in self.listing()["items"] if i["kind"] == "lpr-ocr"]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["path"], folder)

    def test_configured_file_beside_a_manifest_folder_entry_is_listed(self):
        folder = os.path.join(self.root, "multi")
        os.makedirs(folder)
        for name in ("yolov9-s-320.onnx", "yolov8n-640.onnx"):
            open(os.path.join(folder, name), "wb").close()
        with open(os.path.join(folder, "model.json"), "w") as f:
            json.dump({"id": "multi", "kind": "coco-detector",
                       "entry": "yolov9-s-320.onnx",
                       "files": ["yolov9-s-320.onnx", "yolov8n-640.onnx"]}, f)
        entry = os.path.join(folder, "yolov8n-640.onnx")
        self.write_env(f"DIYKEY_RAM_MODEL={entry}\n")
        found = [i for i in self.listing()["items"]
                 if i["kind"] == "coco-detector" and i["entry"] == entry]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["path"], entry)

    def test_configured_model_dedupes_through_a_symlinked_library(self):
        actual = os.path.join(self.d, "actual-models")
        os.makedirs(actual)
        os.symlink(actual, self.root)
        self.add_library_model("yolo-t-1234abcd")
        entry = os.path.join(self.root, "yolo-t-1234abcd", "model.onnx")
        self.write_env(f"DIYKEY_RAM_MODEL={entry}\n")
        found = [i for i in self.listing()["items"] if i["kind"] == "coco-detector"]
        self.assertEqual(len(found), 1)

    def test_configured_builtin_face_folder_is_not_duplicated(self):
        for name in (model_kinds.YUNET_FILE, model_kinds.SFACE_FILE):
            open(os.path.join(self.builtin, name), "wb").close()
        out = self.listing()
        faces = [i for i in out["items"] if i["kind"] == "face-pair"]
        self.assertEqual(len(faces), 1)
        self.assertEqual(faces[0]["location"], "built-in")

    def test_docker_library_must_be_mounted(self):
        out = store.listing(self.state, self.env_file, {"DIYKEY_MODEL_LIBRARY": ""},
                                 docker=True, with_servers=False)
        self.assertFalse(out["library"]["writable"])

    def test_loaded_models_come_from_the_runtime(self):
        out = self.listing(runtime={"models": ["yolov9_s"]})
        self.assertEqual(out["loaded"], ["yolov9_s"])


class TestUsedBy(LibCase):
    def setUp(self):
        super().setUp()
        self.folder = self.add_library_model("yolo-t-1234abcd")
        self.entry = os.path.join(self.folder, "model.onnx")

    def model(self, **kw):
        return self.item(self.listing(**kw), "yolo-t-1234abcd")

    def test_unused(self):
        item = self.model()
        self.assertEqual(item["used_by"], [])
        self.assertTrue(item["deletable"])

    def test_saved_env(self):
        self.write_env(f"DIYKEY_RAM_MODEL={self.entry}\n")
        item = self.model()
        self.assertEqual(item["used_by"], ["tags"])
        self.assertTrue(all(r["saved"] and not r["running"] for r in item["used_in"]))
        self.assertFalse(item["deletable"])
        self.assertIn("In use by", item["why_not"])
        self.assertIn("diykey.env", item["why_not"])

    def test_folder_value_counts(self):
        self.write_env(f"DIYKEY_RAM_MODEL={self.folder}\n")
        self.assertEqual(self.model()["used_by"], ["tags"])

    def test_off_value_does_not_count(self):
        self.write_env("DIYKEY_RAM_MODEL=0\n")
        self.assertEqual(self.model()["used_by"], [])

    def test_running_core(self):
        self.environ["DIYKEY_RAM_MODEL"] = self.entry
        self.write_env("DIYKEY_RAM_MODEL=\n")
        item = self.model(runtime={"modules": {"tags": True}})
        self.assertEqual(item["used_by"], ["tags"])
        self.assertTrue(all(r["running"] and not r["saved"] for r in item["used_in"]))
        self.assertIn("the running key", item["why_not"])
        off = self.model(runtime={"modules": {"tags": False}})
        self.assertEqual(off["used_by"], [])

    def test_pending_edit(self):
        item = self.model(pending={"DIYKEY_RAM_MODEL": self.entry})
        self.assertEqual(item["used_by"], ["tags"])
        self.assertTrue(all(r["pending"] for r in item["used_in"]))
        self.assertIn("unsaved changes", item["why_not"])

    def test_other_kind_settings_ignore_it(self):
        self.write_env(f"DIYKEY_REID_MODEL={self.entry}\n")
        self.assertEqual(self.model()["used_by"], [])

    def test_face_folder_default(self):
        for name in (model_kinds.YUNET_FILE, model_kinds.SFACE_FILE):
            open(os.path.join(self.builtin, name), "wb").close()
        face = self.item(self.listing(), "YuNet + SFace")
        self.assertEqual(face["used_by"], ["enhance", "face"])
        self.write_env("DIYKEY_FACE=0\nDIYKEY_FACE_ENHANCE=0\n")
        self.environ.update(DIYKEY_FACE="0", DIYKEY_FACE_ENHANCE="0")
        self.assertEqual(self.item(self.listing(), "YuNet + SFace")["used_by"], [])

    def test_lpr_name(self):
        os.makedirs(os.path.join(self.d, "lpr-cache", "cct-xs-v2-global-model"))
        os.makedirs(os.path.join(self.d, "lpr-cache", "cct-s-v2-global-model"))
        self.write_env("DIYKEY_LPR_OCR_MODEL=cct-xs-v2-global-model\n")
        self.environ["DIYKEY_LPR_OCR_MODEL"] = "cct-xs-v2-global-model"
        out = self.listing()
        self.assertEqual(self.item(out, "cct-xs-v2-global-model")["used_by"], ["lpr"])
        self.assertEqual(self.item(out, "cct-s-v2-global-model")["used_by"], [])


class TestServerFolders(LibCase):
    URLS = {"vlm": "DIYKEY_VLM_URL=http://192.0.2.5:8000/v3/chat/completions\n",
            "stt": "DIYKEY_STT_URL=http://192.0.2.5:8001/v3/audio/transcriptions\n"}

    def setUp(self):
        super().setUp()
        for kind in ("vlm", "stt", "reid"):
            self.add_library_model(f"{kind}-folder", kind=kind)

    def may_use(self, **kw):
        return {i["name"]: i["server_may_use"] for i in self.listing(**kw)["items"]
                if i["server_may_use"]}

    def test_no_server_means_unused(self):
        self.assertEqual(self.may_use(), {})
        self.assertTrue(self.item(self.listing(), "vlm-folder")["deletable"])

    def test_each_server_covers_its_own_kind(self):
        for kind, line in self.URLS.items():
            self.write_env(line)
            self.assertEqual(self.may_use(), {f"{kind}-folder": kind})

    def test_running_and_pending_urls_count(self):
        url = self.URLS["vlm"].strip().split("=", 1)
        self.assertEqual(self.may_use(pending=dict([url])), {"vlm-folder": "vlm"})
        self.environ[url[0]] = url[1]
        self.write_env("DIYKEY_VLM_URL=\n")
        self.assertEqual(self.may_use(), {"vlm-folder": "vlm"})

    def test_delete_is_refused(self):
        self.write_env(self.URLS["vlm"])
        with self.assertRaisesRegex(store.ModelError, "may be loading it") as ctx:
            store.delete(self.state, self.env_file, "vlm-folder", self.environ)
        self.assertEqual(ctx.exception.status, 409)
        self.assertTrue(os.path.isdir(os.path.join(self.root, "vlm-folder")))
        store.delete(self.state, self.env_file, "stt-folder", self.environ)


class TestDelete(LibCase):
    def setUp(self):
        super().setUp()
        self.folder = self.add_library_model("yolo-t-1234abcd")
        self.entry = os.path.join(self.folder, "model.onnx")

    def delete(self, model_id, **kw):
        return store.delete(self.state, self.env_file, model_id, self.environ, **kw)

    def refused(self, model_id, status, pattern, **kw):
        with self.assertRaisesRegex(store.ModelError, pattern) as ctx:
            self.delete(model_id, **kw)
        self.assertEqual(ctx.exception.status, status)

    def test_delete_frees_the_folder(self):
        manifest = os.path.getsize(os.path.join(self.folder, "model.json"))
        out = self.delete("yolo-t-1234abcd")
        self.assertEqual(out, {"ok": True, "freed_bytes": 10 + manifest})
        self.assertFalse(os.path.exists(self.folder))
        self.assertEqual(os.listdir(self.root), [])

    def test_refusals(self):
        open(os.path.join(self.builtin, "yolov9-s-320.onnx"), "wb").close()
        builtin = self.item(self.listing(), "yolov9-s-320.onnx")["id"]
        self.refused(builtin, 409, "Part of the image")
        self.refused("server-vlm-qwen-1234", 409, "Remove it on the server")
        self.refused("no-such-id", 404, "no such model")
        self.refused("", 400, "id is required")
        self.refused("yolo-t-1234abcd", 409, "unsaved changes",
                     pending={"DIYKEY_RAM_MODEL": self.entry})
        self.write_env(f"DIYKEY_RAM_MODEL={self.entry}\n")
        self.refused("yolo-t-1234abcd", 409, "In use by .*Object tags")
        self.write_env("")
        self.environ["DIYKEY_RAM_MODEL"] = self.entry
        self.refused("yolo-t-1234abcd", 409, "the running key")
        self.assertTrue(os.path.isdir(self.folder))

    def test_read_only_library(self):
        os.chmod(self.root, stat.S_IRUSR | stat.S_IXUSR)
        self.addCleanup(os.chmod, self.root, stat.S_IRWXU)
        if os.access(self.root, os.W_OK):
            self.skipTest("running as root: permissions are not enforced")
        self.refused("yolo-t-1234abcd", 409, "read-only")

    def test_pending_clear_does_not_hide_the_saved_use(self):
        self.write_env(f"DIYKEY_RAM_MODEL={self.entry}\n")
        self.refused("yolo-t-1234abcd", 409, "diykey.env", pending={"DIYKEY_RAM_MODEL": None})


@unittest.skipUnless(HAS_ORT, "onnxruntime is not installed")
class TestUpload(LibCase):
    def assertClean(self):
        leftovers = [n for n in os.listdir(self.root) if n.startswith(".")]
        self.assertEqual(leftovers, [])

    def test_single_file(self):
        data = onnx_bytes(GFPGAN)
        out = self.upload(data, name="gfpgan_1.3.onnx")
        self.assertTrue(out["ok"])
        self.assertRegex(out["id"], r"^gfpgan-1-3-[0-9a-f]{8}$")
        folder = os.path.join(self.root, out["id"])
        self.assertEqual(out["entry"], os.path.join(folder, "gfpgan_1.3.onnx"))
        self.assertEqual(out["kind"], "gfpgan")
        self.assertEqual(out["checked"]["inputs"][0]["shape"], [1, 3, 512, 512])
        self.assertTrue(out["recommended"])
        with open(os.path.join(folder, "model.json")) as f:
            manifest = json.load(f)
        self.assertEqual(manifest["entry"], "gfpgan_1.3.onnx")
        self.assertEqual(manifest["files"], ["gfpgan_1.3.onnx"])
        self.assertEqual(out["id"], "gfpgan-1-3-" + manifest["sha256"][:8])
        self.assertEqual(manifest["source"], "upload")
        self.assertEqual(manifest["size_bytes"], len(data))
        self.assertEqual(len(manifest["sha256"]), 64)
        self.assertIsNone(manifest["converted_from"])
        self.assertClean()
        listed = self.item(self.listing(), "gfpgan_1.3.onnx")
        self.assertTrue(listed["deletable"])
        again = self.upload(data, name="gfpgan_1.3.onnx")
        self.assertTrue(again["existing"])

    def test_bad_model_is_refused_and_leaves_nothing(self):
        data = onnx_bytes(([("input", [1, 3, 256, 256])], [("output", [1, 3, 256, 256])]))
        with self.assertRaisesRegex(store.ModelError, "Not a GFPGAN model") as ctx:
            self.upload(data)
        self.assertEqual(ctx.exception.status, 422)
        self.assertEqual(os.listdir(self.root), [])

    def test_kind_is_guessed_from_the_name(self):
        data = onnx_bytes(REID)
        out = self.upload(data, kind="auto", name="osnet_custom.onnx")
        self.assertEqual(out["kind"], "reid")
        with self.assertRaisesRegex(store.ModelError, "pick the model kind"):
            self.upload(data, kind="", name="mystery.onnx")
        with self.assertRaisesRegex(store.ModelError, "unknown model kind"):
            self.upload(data, kind="bogus")

    def test_zip_of_a_folder(self):
        model = onnx_bytes(([("images", [1, 3, 320, 320])], [("output0", [1, 84, 2100])]),
                           {"names": COCO_NAMES})
        data = zip_bytes([("yolov9-t/yolov9-t-320.onnx", model), ("yolov9-t/LICENSE", b"GPL"),
                          ("__MACOSX/yolov9-t/._x", b"junk")])
        out = self.upload(data, kind="coco-detector", name="yolov9-t.zip")
        self.assertEqual(out["name"], "yolov9-t-320.onnx")
        self.assertRegex(out["id"], r"^yolov9-t-320-[0-9a-f]{8}$")
        self.assertEqual(os.path.basename(out["entry"]), "yolov9-t-320.onnx")
        self.assertEqual(sorted(f["path"] for f in out["files"]),
                         ["LICENSE", "yolov9-t-320.onnx"])
        self.assertClean()

    def test_size_limit(self):
        self.environ["DIYKEY_MODEL_UPLOAD_MAX"] = "100"
        stream = mock.Mock()
        with self.assertRaises(store.ModelError) as ctx:
            store.upload(stream, 101, "gfpgan", "x.onnx", self.state, environ=self.environ)
        self.assertEqual(ctx.exception.status, 413)
        stream.read.assert_not_called()
        with self.assertRaises(store.ModelError) as ctx:
            store.upload(stream, 0, "gfpgan", "x.onnx", self.state, environ=self.environ)
        self.assertEqual(ctx.exception.status, 411)

    def test_short_body(self):
        with self.assertRaisesRegex(store.ModelError, "ended early"):
            self.upload(b"abc", length=10)
        self.assertClean()

    def test_zip_unpacked_size_limit(self):
        self.environ["DIYKEY_MODEL_UPLOAD_MAX"] = "4096"
        info = zipfile.ZipInfo("big.onnx")
        info.compress_type = zipfile.ZIP_DEFLATED
        data = zip_bytes([(info, b"\0" * 100000)])
        self.assertLess(len(data), 4096)
        with self.assertRaisesRegex(store.ModelError, "unpacks to more than 4096"):
            self.upload(data, name="bomb.zip")
        self.assertClean()

    def test_zip_needs_room_for_what_it_unpacks_to(self):
        info = zipfile.ZipInfo("big.onnx")
        info.compress_type = zipfile.ZIP_DEFLATED
        data = zip_bytes([(info, b"\0" * 100000)])
        real = store.shutil.disk_usage

        def room_for_the_upload_only(path):
            # Enough for the compressed upload, not for the 100 kB it unpacks to.
            return real(path)._replace(free=len(data) * 4)

        with mock.patch.object(store.shutil, "disk_usage", side_effect=room_for_the_upload_only):
            with self.assertRaisesRegex(store.ModelError, "not enough free space") as ctx:
                self.upload(data, name="big.zip")
        self.assertEqual(ctx.exception.status, 507)
        self.assertClean()

    def test_zip_attacks(self):
        link = zipfile.ZipInfo("link.onnx")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        fifo = zipfile.ZipInfo("fifo")
        fifo.external_attr = (stat.S_IFIFO | 0o644) << 16
        cases = [
            ([("/etc/model.onnx", b"x")], "absolute path"),
            ([("C:/model.onnx", b"x")], "absolute path"),
            ([("a/../../model.onnx", b"x")], "outside its folder"),
            ([("..\\model.onnx", b"x")], "outside its folder"),
            ([(link, "/etc/passwd")], "symbolic link"),
            ([(fifo, b"")], "special file"),
            ([("a.onnx", b"1"), ("./a.onnx", b"2")], "twice"),
        ]
        for entries, pattern in cases:
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(store.ModelError, pattern):
                    self.upload(zip_bytes(entries), name="m.zip")
                self.assertClean()
        with mock.patch.object(store, "ZIP_MAX_ENTRIES", 3):
            with self.assertRaisesRegex(store.ModelError, "entries; at most 3"):
                self.upload(zip_bytes([(f"f{i}", b"x") for i in range(4)]), name="m.zip")
        with self.assertRaisesRegex(store.ModelError, "not a usable zip"):
            self.upload(b"PK not really", name="m.zip")
        self.assertClean()

    def test_read_only_library(self):
        os.makedirs(self.root)
        os.chmod(self.root, stat.S_IRUSR | stat.S_IXUSR)
        self.addCleanup(os.chmod, self.root, stat.S_IRWXU)
        if os.access(self.root, os.W_OK):
            self.skipTest("running as root: permissions are not enforced")
        with self.assertRaisesRegex(store.ModelError, "read-only") as ctx:
            self.upload(onnx_bytes(GFPGAN))
        self.assertEqual(ctx.exception.status, 409)

    def test_one_upload_at_a_time(self):
        store._upload_lock.acquire()
        try:
            with self.assertRaisesRegex(store.ModelError, "another upload"):
                self.upload(onnx_bytes(GFPGAN))
        finally:
            store._upload_lock.release()


class _FakeServer(BaseHTTPRequestHandler):
    hits = []
    status = 200
    body = {"object": "list", "data": [{"id": "qwen3-vl-2b-int4"}, {"id": "other"}]}

    def do_GET(self):
        type(self).hits.append((self.path, self.headers.get("Authorization")))
        if self.path.startswith("/redirect"):
            self.send_response(302)
            self.send_header("Location", "/v1/models")
            self.end_headers()
            return
        raw = json.dumps(self.body).encode()
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


class TestServers(unittest.TestCase):
    def setUp(self):
        _FakeServer.hits = []
        _FakeServer.status = 200
        store._server_cache.clear()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeServer)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.now = 1000.0

    def clock(self):
        return self.now

    def values(self, **extra):
        return {"DIYKEY_VLM_URL": self.base + "/v3/chat/completions",
                "DIYKEY_VLM_API_KEY": "sk-test", **extra}

    def test_lists_models_and_caches_them(self):
        out = store.servers(self.values(), clock=self.clock)
        self.assertEqual(out["vlm"], {"url": self.base + "/v3/models",
                                      "models": ["qwen3-vl-2b-int4", "other"], "error": ""})
        self.assertEqual(out["stt"]["error"], "DIYKEY_STT_URL is not set")
        self.assertEqual(_FakeServer.hits, [("/v3/models", "Bearer sk-test")])
        self.now += 29
        store.servers(self.values(), clock=self.clock)
        self.assertEqual(len(_FakeServer.hits), 1)
        self.now += 2
        store.servers(self.values(), clock=self.clock)
        self.assertEqual(len(_FakeServer.hits), 2)
        store.servers(self.values(DIYKEY_VLM_API_KEY="sk-other"), clock=self.clock)
        self.assertEqual(len(_FakeServer.hits), 3)

    def test_errors_are_cached_too(self):
        _FakeServer.status = 500
        out = store.servers(self.values(), clock=self.clock)
        self.assertEqual(out["vlm"]["error"], "HTTP 500")
        store.servers(self.values(), clock=self.clock)
        self.assertEqual(len(_FakeServer.hits), 1)

    def test_unreachable_server(self):
        self.server.shutdown()
        self.server.server_close()
        out = store.servers(self.values(), clock=self.clock)
        self.assertEqual(out["vlm"]["models"], [])
        self.assertTrue(out["vlm"]["error"])

    def test_redirect_is_not_followed(self):
        out = store.servers({"DIYKEY_STT_URL": self.base + "/redirect/v1/audio",
                                  "DIYKEY_STT_API_KEY": "sk-x"}, clock=self.clock)
        self.assertEqual(out["stt"]["error"], "HTTP 302")
        self.assertEqual(len(_FakeServer.hits), 1)

    def test_server_models_are_items(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(store, "BUILTIN_DIR", os.path.join(d, "none")), \
                mock.patch.object(store, "LPR_CACHE", os.path.join(d, "none")), \
                mock.patch.object(store, "EXTRA_DIRS", ()):
            env_file = os.path.join(d, "diykey.env")
            with open(env_file, "w") as f:
                f.write(f"DIYKEY_VLM=openai\nDIYKEY_VLM_URL={self.base}/v3/chat/completions\n"
                        "DIYKEY_VLM_MODEL=qwen3-vl-2b-int4\n")
            out = store.listing(d, env_file, {})
        served = {i["name"]: i for i in out["items"] if i["location"] == "server"}
        self.assertEqual(sorted(served), ["other", "qwen3-vl-2b-int4"])
        qwen = served["qwen3-vl-2b-int4"]
        self.assertEqual(qwen["used_by"], ["vlm"])
        self.assertTrue(qwen["recommended"])
        self.assertFalse(qwen["deletable"])
        self.assertIn("Remove it on the server", qwen["why_not"])
        self.assertEqual(served["other"]["used_by"], [])


@unittest.skipUnless(HAS_ORT, "onnxruntime is not installed")
class TestRoutes(LibCase):
    def setUp(self):
        super().setUp()
        self.environ = {"DIYKEY_ENV_FILE": self.env_file, "DIYKEY_MODEL_LIBRARY": self.root}
        os.makedirs(self.root)
        handler = webui.make_handler(self.state, "diy-key-1", "dev-1", {"fw_version": "2.2.6"},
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

    def call(self, path, data=None, headers=None, method=None):
        req = request.Request(self.base + path, data=data, method=method,
                              headers=headers or {})
        try:
            with request.urlopen(req, timeout=30) as r:
                return r.status, json.load(r)
        except request.HTTPError as e:
            return e.code, json.load(e)

    def auth(self, **extra):
        return {"X-CSRF-Token": self.csrf, "X-UI-Token": "ui-secret", **extra}

    def test_upload_list_delete(self):
        big = zip_bytes([("gfpgan/gfpgan_1.3.onnx", onnx_bytes(GFPGAN)),
                         ("gfpgan/GFPGAN-LICENSE", os.urandom(200 << 10))])
        self.assertGreater(len(big), responses.MAX_BODY)
        status, out = self.call("/api/models/upload?kind=gfpgan&name=gfpgan.zip", big,
                                self.auth(**{"Content-Type": "application/octet-stream"}))
        self.assertEqual(status, 200, out)
        self.assertTrue(out["ok"])
        status, listing = self.call("/api/models")
        self.assertEqual(status, 200)
        self.assertIn(out["id"], [i["id"] for i in listing["items"]])
        status, deleted = self.call("/api/models/delete", json.dumps({"id": out["id"]}).encode(),
                                    self.auth(**{"Content-Type": "application/json"}))
        self.assertEqual(status, 200, deleted)
        self.assertGreater(deleted["freed_bytes"], 200 << 10)
        events = activity.find(self.state, kinds=["importModel", "deleteModel"])
        self.assertEqual([e["kind"] for e in events], ["deleteModel", "importModel"])
        self.assertTrue(all(e["cap"] == "model" for e in events))
        self.assertIn(out["id"], events[0]["detail"])

    def test_writes_need_both_tokens(self):
        data = onnx_bytes(GFPGAN)
        status, out = self.call("/api/models/upload?kind=gfpgan", data,
                                {"X-UI-Token": "ui-secret"})
        self.assertEqual(status, 403)
        status, out = self.call("/api/models/upload?kind=gfpgan", data,
                                {"X-CSRF-Token": self.csrf})
        self.assertEqual(status, 401)
        status, out = self.call("/api/models/delete", b'{"id": "x"}',
                                {"X-CSRF-Token": self.csrf})
        self.assertEqual(status, 401)
        self.assertFalse(os.path.isdir(self.root) and os.listdir(self.root))

    def test_refusals_are_json(self):
        status, out = self.call("/api/models/upload?kind=gfpgan&name=x.onnx",
                                onnx_bytes(([("input", [1, 3, 64, 64])],
                                            [("output", [1, 3, 64, 64])])), self.auth())
        self.assertEqual(status, 422)
        self.assertFalse(out["ok"])
        self.assertIn("Not a GFPGAN model", out["error"])
        status, out = self.call("/api/models/delete", b'{"id": "nope"}', self.auth())
        self.assertEqual((status, out["ok"]), (404, False))
        status, out = self.call("/api/models/nothing")
        self.assertEqual(status, 404)

    def test_servers_route(self):
        status, out = self.call("/api/models/servers")
        self.assertEqual(status, 200)
        self.assertEqual(sorted(out), ["stt", "vlm"])

    def test_status_carries_the_library(self):
        with mock.patch.object(system_stats, "collect_instant_metrics", return_value={}):
            status = status_api.build_status(self.state, "diy-key-1", "dev-1",
                                        {"fw_version": "2.2.6"}, environ=self.environ,
                                        platform="linux")
        self.assertEqual(status["models"]["library"]["path"], self.root)
        self.assertIn("items", status["models"])


if __name__ == "__main__":
    unittest.main()
