# SPDX-License-Identifier: AGPL-3.0-or-later
"""model_kinds: each kind's check against tiny generated models, never real weights."""
import importlib.util
import json
import os
import tempfile
import unittest


from diykey.core import env_schema
from diykey.library import model_kinds
from diykey.tests import tiny_onnx
from diykey.tests.tiny_onnx import INT64, UINT8

HAS_ORT = importlib.util.find_spec("onnxruntime") is not None
HAS_TOKENIZERS = importlib.util.find_spec("tokenizers") is not None
COCO_NAMES = repr({i: ("person" if i == 0 else f"class{i}") for i in range(80)})
YUNET_OUTS = [(n, [1, 400, 1]) for n in model_kinds.YUNET_OUTPUTS]


def write_tokenizer(path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1, "parcel": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(path)


def write_text_model(folder, out_shape, inputs=("input_ids", "attention_mask")):
    os.makedirs(folder, exist_ok=True)
    write_tokenizer(os.path.join(folder, "tokenizer.json"))
    tiny_onnx.write(os.path.join(folder, "model.onnx"),
                    [(name, ["N", "T"], INT64) for name in inputs],
                    [("out", out_shape)])
    return folder


def ir_xml(inp_name, inp_dims, out_dims, const_end=16):
    def dims(ds):
        return "".join(f"<dim>{d}</dim>" for d in ds)
    return f"""<?xml version="1.0"?>
<net name="tiny" version="11"><layers>
<layer id="0" name="{inp_name}" type="Parameter" version="opset1">
<data shape="?" element_type="f32"/><output><port id="0" names="{inp_name}">{dims(inp_dims)}
</port></output></layer>
<layer id="1" name="w" type="Const" version="opset1"><data element_type="f16" shape="8"
 offset="0" size="{const_end}"/></layer>
<layer id="2" name="embeds/sink_port_0" type="Result" version="opset1" output_names="embeds">
<input><port id="0">{dims(out_dims)}</port></input></layer>
</layers><edges/></net>
"""


def write_clip(folder, dim=768, text_out=768, bin_size=16):
    os.makedirs(folder, exist_ok=True)
    for tower, inp, inp_dims in (("image", "pixel_values", [-1, 3, 224, 224]),
                                 ("text", "input_ids", [-1, 77])):
        out = 768 if tower == "image" else text_out
        with open(os.path.join(folder, f"clip-{tower}.xml"), "w") as f:
            f.write(ir_xml(inp, inp_dims, [-1, out]))
        with open(os.path.join(folder, f"clip-{tower}.bin"), "wb") as f:
            f.write(b"\0" * bin_size)
    with open(os.path.join(folder, "vocab.txt.gz"), "wb") as f:
        f.write(b"x")
    manifest = {
        "embedding": {"dim": dim},
        "image": {"xml": "clip-image.xml", "input": "pixel_values", "output": "embeds",
                  "size": 224, **model_kinds.CLIP_IMAGE_STEPS},
        "text": {"xml": "clip-text.xml", "input": "input_ids", "output": "embeds",
                 "context_length": 77, "vocab": "vocab.txt.gz", "clean": "lower"},
    }
    with open(os.path.join(folder, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    return folder


def write_safetensors(path):
    header = json.dumps({"__metadata__": {}}).encode()
    with open(path, "wb") as f:
        f.write(len(header).to_bytes(8, "little") + header)


def write_hf(folder, model_type):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "config.json"), "w") as f:
        json.dump({"model_type": model_type}, f)
    write_safetensors(os.path.join(folder, "model.safetensors"))
    with open(os.path.join(folder, "tokenizer_config.json"), "w") as f:
        f.write("{}")
    return folder


class TestKinds(unittest.TestCase):
    def test_thirteen_kinds_and_their_settings(self):
        self.assertEqual(len(model_kinds.KINDS), 13)
        for kind, spec in model_kinds.KINDS.items():
            self.assertIn(kind, model_kinds.CHECKS)
            for key in spec["settings"]:
                self.assertIn(key, env_schema.SETTINGS, key)
                self.assertEqual(model_kinds.kind_for_setting(key), kind)
        self.assertEqual(model_kinds.kind_for_setting("DIYKEY_RAM_MODEL"), "coco-detector")
        self.assertEqual(model_kinds.kind_for_setting("DIYKEY_FACE_MODELS"), "face-pair")
        self.assertIsNone(model_kinds.kind_for_setting("DIYKEY_FACE_MIN_PX"))

    def test_clip_steps_match_the_loader(self):
        try:
            from diykey.ai import clip_embed
        except ImportError as e:
            self.skipTest(f"clip_embed not importable: {e}")
        self.assertEqual(model_kinds.CLIP_IMAGE_STEPS, clip_embed.OV_IMAGE_STEPS)
        self.assertEqual(model_kinds.CLIP_DIM, clip_embed.DIM)

    def test_face_names_match_the_loader(self):
        self.assertEqual((model_kinds.YUNET_FILE, model_kinds.SFACE_FILE), env_schema.FACE_FILES)

    def test_unknown_kind_and_missing_path(self):
        with self.assertRaisesRegex(model_kinds.CheckError, "unknown model kind"):
            model_kinds.check("nope", "/")
        with self.assertRaisesRegex(model_kinds.CheckError, "not found"):
            model_kinds.check("gfpgan", "/nonexistent/x.onnx")

    def test_guess(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(model_kinds.guess(os.path.join(d, "yolov9-t-320.onnx")),
                             "coco-detector")
            self.assertEqual(model_kinds.guess(os.path.join(d, "ram_tags.csv")), "ram-tags")
            self.assertIsNone(model_kinds.guess(os.path.join(d, model_kinds.YUNET_FILE)))
            for name in (model_kinds.YUNET_FILE, model_kinds.SFACE_FILE):
                open(os.path.join(d, name), "w").close()
            self.assertEqual(model_kinds.guess(d), "face-pair")
            clip = write_clip(os.path.join(d, "clip"))
            self.assertEqual(model_kinds.guess(clip), "clip")


@unittest.skipUnless(HAS_ORT, "onnxruntime is not installed")
class TestChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name

    def path(self, *parts):
        return os.path.join(self.d, *parts)

    def onnx(self, name, inputs, outputs, metadata=None):
        os.makedirs(os.path.dirname(self.path(name)), exist_ok=True)
        return tiny_onnx.write(self.path(name), inputs, outputs, metadata)

    def bad(self, kind, path, pattern):
        with self.assertRaisesRegex(model_kinds.CheckError, pattern):
            model_kinds.check(kind, path)

    def test_coco_detector(self):
        good = self.onnx("good.onnx", [("images", [1, 3, 320, 320])],
                         [("output0", [1, 84, 2100])], {"names": COCO_NAMES})
        out = model_kinds.check("coco-detector", good)
        self.assertEqual(out["inputs"][0]["shape"], [1, 3, 320, 320])
        self.assertEqual(out["outputs"][0]["shape"], [1, 84, 2100])
        self.assertEqual(out["summary"], "images [1, 3, 320, 320] → output0 [1, 84, 2100]")
        wrong = self.onnx("wrong.onnx", [("images", [1, 3, 320, 320])],
                          [("output0", [1, 6300, 85])], {"names": COCO_NAMES})
        with self.assertRaises(model_kinds.CheckError) as ctx:
            model_kinds.check("coco-detector", wrong)
        self.assertEqual(str(ctx.exception), "Not a COCO detector: output shape "
                                             "[1, 6300, 85] expected [1, 84, N]")
        nameless = self.onnx("nameless.onnx", [("images", [1, 3, 320, 320])],
                             [("output0", [1, 84, 2100])])
        self.bad("coco-detector", nameless, "no class names")
        dynamic = self.onnx("dyn.onnx", [("images", [1, 3, "h", "w"])],
                            [("output0", [1, 84, 2100])], {"names": COCO_NAMES})
        self.bad("coco-detector", dynamic, "fixed square size")

    def test_not_onnx(self):
        junk = self.path("junk.onnx")
        with open(junk, "wb") as f:
            f.write(b"not a model at all")
        self.bad("gfpgan", junk, "not an ONNX model onnxruntime can open")

    def test_ram_plus(self):
        model = self.onnx("rp/ram_plus.onnx", [("image", [1, 3, 384, 384])],
                          [("probs", [1, 3])])
        self.bad("ram-plus", model, "ram_plus_tags.txt")
        with open(self.path("rp", "ram_plus_tags.txt"), "w") as f:
            f.write("person\ncar\ndog\n")
        with open(self.path("rp", "ram_plus_thresholds.txt"), "w") as f:
            f.write("0.5\n0.6\n")
        self.bad("ram-plus", model, "3 tags but 2 thresholds")
        with open(self.path("rp", "ram_plus_thresholds.txt"), "w") as f:
            f.write("0.5\n0.6\n0.7\n")
        self.assertEqual(model_kinds.check("ram-plus", model)["outputs"][0]["shape"], [1, 3])
        with open(self.path("rp", "ram_plus_tags.txt"), "w") as f:
            f.write("person\ncar\ndog\ncat\n")
        with open(self.path("rp", "ram_plus_thresholds.txt"), "w") as f:
            f.write("0.5\n0.6\n0.7\n0.8\n")
        self.bad("ram-plus", model, r"output shape \[1, 3\] expected \[N, 4\]")

    def test_ram_tags(self):
        good = self.path("ram_tags.csv")
        with open(good, "w") as f:
            f.write("1\tperson\ttrue\n2\tcar\tfalse\n")
        self.assertEqual(model_kinds.check("ram-tags", good)["rows"], 2)
        bad = self.path("other.csv")
        with open(bad, "w") as f:
            f.write("id,name\n1,person\n")
        self.bad("ram-tags", bad, "Not a Protect tag list")

    def test_clip(self):
        good = write_clip(self.path("clip"))
        out = model_kinds.check("clip", good)
        self.assertEqual([i["shape"] for i in out["inputs"]], [[None, 3, 224, 224], [None, 77]])
        self.assertEqual([o["shape"] for o in out["outputs"]], [[None, 768], [None, 768]])
        self.bad("clip", write_clip(self.path("small"), dim=512), "512-d embeddings")
        self.bad("clip", write_clip(self.path("textdim"), text_out=512),
                 r"text output shape \[N, 512\] expected \[N, 768\]")
        self.bad("clip", write_clip(self.path("short"), bin_size=4), "shorter than")
        self.bad("clip", self.onnx("x.onnx", [("a", [1])], [("b", [1])]), "expected a folder")
        hostile = write_clip(self.path("hostile"))
        with open(os.path.join(hostile, "clip-image.xml"), "w") as f:
            f.write('<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><net/>')
        self.bad("clip", hostile, "not an OpenVINO IR file")

    def test_reid(self):
        good = self.onnx("osnet.onnx", [("images", ["batch", 3, 256, 128])],
                         [("reid", ["batch", 512])])
        self.assertEqual(model_kinds.check("reid", good)["outputs"][0]["shape"], [1, 512])
        wide = self.onnx("wide.onnx", [("images", [1, 3, 256, 128])], [("reid", [1, 2048])])
        self.bad("reid", wide, "2048-d vectors")
        square = self.onnx("square.onnx", [("images", [1, 3, 224, 224])], [("reid", [1, 512])])
        self.bad("reid", square, r"expected \[N, 3, 256, 128\]")
        pth = self.path("osnet.pth")
        open(pth, "wb").close()
        self.bad("reid", pth, "needs torch")

    def test_face_pair(self):
        folder = self.path("face")
        self.onnx(f"face/{model_kinds.YUNET_FILE}", [("input", [1, 3, 640, 640])], YUNET_OUTS)
        self.bad("face-pair", folder, "face_recognition_sface_2021dec.onnx")
        self.onnx(f"face/{model_kinds.SFACE_FILE}", [("data", [1, 3, 112, 112])],
                  [("fc1", [1, 128])])
        out = model_kinds.check("face-pair", folder)
        self.assertEqual(out["inputs"][0]["name"], "detector:input")
        self.assertEqual(out["inputs"][1]["name"], "embedder:data")
        self.onnx(f"face/{model_kinds.SFACE_FILE}", [("data", [1, 3, 112, 112])],
                  [("fc1", [1, 512])])
        self.bad("face-pair", folder, r"embedder output shape \[1, 512\] expected \[1, 128\]")
        self.onnx(f"face/{model_kinds.YUNET_FILE}", [("input", [1, 3, 640, 640])],
                  YUNET_OUTS[:-1])
        self.bad("face-pair", folder, "kps_32")

    def test_gfpgan(self):
        good = self.onnx("g.onnx", [("input", [1, 3, 512, 512])],
                         [("output", [1, 3, 512, 512])])
        model_kinds.check("gfpgan", good)
        small = self.onnx("s.onnx", [("input", [1, 3, 256, 256])],
                          [("output", [1, 3, 256, 256])])
        self.bad("gfpgan", small, r"input shape \[1, 3, 256, 256\] expected \[1, 3, 512, 512\]")

    def test_owlv2(self):
        meta = {"diykey": json.dumps({
            "prompts": [{"text": "a package", "role": "package"},
                        {"text": "a doormat", "role": "other"}],
            "size": 960, "mean": [0.5] * 3, "std": [0.5] * 3})}
        good = self.onnx("owl.onnx", [("pixel_values", [1, 3, 960, 960])],
                         [("logits", [1, 3600, 2]), ("boxes", [1, 3600, 4])], meta)
        self.assertEqual(len(model_kinds.check("owlv2", good)["outputs"]), 2)
        prompts = self.onnx("p.onnx", [("pixel_values", [1, 3, 960, 960])],
                            [("logits", [1, 3600, 6]), ("boxes", [1, 3600, 4])], meta)
        self.bad("owlv2", prompts, r"logits output shape \[1, 3600, 6\] expected \[1, N, 2\]")
        bare = self.onnx("b.onnx", [("pixel_values", [1, 3, 960, 960])],
                         [("logits", [1, 3600, 2]), ("boxes", [1, 3600, 4])])
        self.bad("owlv2", bare, "'diykey' metadata")
        renamed = self.onnx("r.onnx", [("images", [1, 3, 960, 960])],
                            [("logits", [1, 3600, 2]), ("boxes", [1, 3600, 4])], meta)
        self.bad("owlv2", renamed, "pixel_values")

    @unittest.skipUnless(HAS_TOKENIZERS, "tokenizers is not installed")
    def test_e5_and_reranker(self):
        e5 = write_text_model(self.path("e5"), ["N", "T", 384])
        self.assertEqual(model_kinds.check("e5", e5)["outputs"][0]["shape"][-1], 384)
        pooled = write_text_model(self.path("pooled"), ["N", 384])
        model_kinds.check("e5", pooled)
        wide = write_text_model(self.path("wide"), ["N", "T", 768])
        self.bad("e5", wide, r"expected \[N, T, 384\]")
        self.bad("reranker", e5, r"expected \[N, 1\]")
        rerank = write_text_model(self.path("rr"), ["N", 1],
                                  inputs=("input_ids", "attention_mask", "token_type_ids"))
        model_kinds.check("reranker", rerank)
        odd = write_text_model(self.path("odd"), ["N", 1], inputs=("input_ids", "pixel"))
        self.bad("reranker", odd, "text_onnx feeds only")
        os.remove(os.path.join(rerank, "tokenizer.json"))
        self.bad("reranker", rerank, "no tokenizer.json")
        broken = write_text_model(self.path("broken"), ["N", 1])
        with open(os.path.join(broken, "tokenizer.json"), "w") as f:
            f.write("{}")
        self.bad("reranker", broken, "tokenizer.json doesn't load")
        nested = self.path("nested")
        os.makedirs(os.path.join(nested, "onnx"))
        write_tokenizer(os.path.join(nested, "tokenizer.json"))
        tiny_onnx.write(os.path.join(nested, "onnx", "model.onnx"),
                        [("input_ids", ["N", "T"], INT64)], [("out", ["N", "T", 384])])
        model_kinds.check("e5", nested)

    def test_lpr_ocr(self):
        folder = self.path("ocr")
        self.onnx("ocr/plate.onnx", [("input", ["N", 64, 128, 3], UINT8)],
                  [("plate", ["N", 10, 37]), ("region", ["N", 66])])
        self.bad("lpr-ocr", folder, "one .onnx and one \\*config.yaml, found 1 and 0")
        with open(os.path.join(folder, "plate_config.yaml"), "w") as f:
            f.write("# comment\nmax_plate_slots: 10\nalphabet: '0123456789ABCDEFGHIJKLMNOPQRS"
                    "TUVWXYZ_'\npad_char: '_'\nimg_height: 64\nimg_width: 128\n"
                    "image_color_mode: rgb\n")
        out = model_kinds.check("lpr-ocr", folder)
        self.assertEqual(out["inputs"][0]["type"], "tensor(uint8)")
        model_kinds.check("lpr-ocr", os.path.join(folder, "plate.onnx"))
        self.onnx("ocr/plate.onnx", [("input", ["N", 64, 128, 1], UINT8)],
                  [("plate", ["N", 10, 37])])
        self.bad("lpr-ocr", folder, r"input shape \[N, 64, 128, 1\] expected \[N, 64, 128, 3\]")

    def test_vlm_and_stt(self):
        vlm = write_hf(self.path("qwen"), "qwen3_vl")
        self.assertEqual(model_kinds.check("vlm", vlm)["model_type"], "qwen3_vl")
        self.bad("stt", vlm, "model_type 'qwen3_vl'")
        model_kinds.check("stt", write_hf(self.path("whisper"), "whisper"))
        os.remove(os.path.join(vlm, "model.safetensors"))
        self.bad("vlm", vlm, "no weights")
        with open(os.path.join(vlm, "model.safetensors"), "wb") as f:
            f.write(b"\xff" * 64)
        self.bad("vlm", vlm, "not a safetensors file")

    def test_entry_for(self):
        folder = self.path("up")
        os.makedirs(folder)
        self.assertEqual(model_kinds.entry_for("e5", folder), folder)
        with self.assertRaisesRegex(model_kinds.CheckError, "found 0"):
            model_kinds.entry_for("reid", folder)
        for name in ("ram_plus.onnx", "other.onnx"):
            open(os.path.join(folder, name), "w").close()
        self.assertEqual(model_kinds.entry_for("ram-plus", folder),
                         os.path.join(folder, "ram_plus.onnx"))
        with self.assertRaisesRegex(model_kinds.CheckError, "found 2"):
            model_kinds.entry_for("gfpgan", folder)

    def test_check_isolated_runs_in_a_child(self):
        good = self.onnx("g.onnx", [("input", [1, 3, 512, 512])],
                         [("output", [1, 3, 512, 512])])
        out = model_kinds.check_isolated("gfpgan", good, timeout=120)
        self.assertEqual(out["outputs"][0]["shape"], [1, 3, 512, 512])
        with self.assertRaisesRegex(model_kinds.CheckError, "Not a COCO detector"):
            model_kinds.check_isolated("coco-detector", good, timeout=120)


if __name__ == "__main__":
    unittest.main()
