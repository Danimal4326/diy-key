# SPDX-License-Identifier: AGPL-3.0-or-later
"""The model kinds the key loads, which settings take each, and a check that a file is one.

The web console's model drop-downs list one kind each, and an upload is refused unless check()
finds what the loader in diykey/ai/ expects: the input and output ranks and the
dimensions its preprocessing and decoding depend on, plus the files a folder must hold. ONNX
is opened with onnxruntime on the CPU (a session, never a run); OpenVINO IR, tokenizers and
configs are read as files. Nothing needs torch or a GPU.

check_isolated() runs the same check in a child process (`python model_kinds.py KIND PATH`), so
a large or hostile model costs the web UI neither memory nor a crash.
"""
import glob
import json
import os
import re
import subprocess
import sys

YUNET_FILE = "face_detection_yunet_2023mar.onnx"
SFACE_FILE = "face_recognition_sface_2021dec.onnx"
# clip_embed.OV_IMAGE_STEPS: what its prepare_image implements (a test keeps them equal).
CLIP_IMAGE_STEPS = {"resize": "shortest", "interpolation": "bicubic", "crop": "center",
                    "mode": "RGB"}
CLIP_DIM = 768
E5_DIM = 384
# Protect's reidEmbedding column; reid_model zero-pads shorter vectors to it.
REID_MAX_DIM = 1024
TEXT_INPUTS = ("input_ids", "attention_mask", "token_type_ids")
YUNET_OUTPUTS = tuple(f"{k}_{s}" for k in ("cls", "obj", "bbox", "kps") for s in (8, 16, 32))
_SMALL_FILE = 64 << 20


class CheckError(ValueError):
    """The file is not a model of the kind asked for; str() is the reason to show."""


def _kind(label, settings, entry, recommended, expects, uploads, match):
    return {"label": label, "settings": list(settings), "entry": entry,
            "recommended": recommended, "expects": expects, "uploads": uploads,
            "match": match}


# entry: what the setting points at. "file" (one file), "folder", or "name" (a name the
# loader or a server resolves; a library copy is a folder). uploads: what the upload takes.
# match: lower-case text in the file or model name of the recommended model.
KINDS = {
    "coco-detector": _kind(
        "COCO detector", ["DIYKEY_RAM_MODEL"], "file", "yolov9-s-320.onnx",
        "input [1, 3, S, S] → output [1, 84, N], 80 class names in the metadata", ".onnx",
        "yolov9-s-320"),
    "ram-plus": _kind(
        "RAM++", ["DIYKEY_RAM_PLUS_MODEL"], "file", "ram_plus.onnx (RAM++ Swin-L)",
        "input [1, 3, 384, 384] → [1, T]; ram_plus_tags.txt and ram_plus_thresholds.txt beside "
        "it, T lines each", ".zip of ram_plus.onnx with its two text files", "ram_plus"),
    "ram-tags": _kind(
        "Protect tag list", ["DIYKEY_RAM_TAGS"], "file", "ram_tags.csv from your own console",
        "tab-separated rows: tag id, name, true/false", ".csv", "ram_tags"),
    "clip": _kind(
        "CLIP", ["DIYKEY_CLIP_MODEL"], "folder", "CLIP ViT-L/14 (OpenAI), OpenVINO IR",
        "image [N, 3, 224, 224] → [N, 768]; text [N, 77] → [N, 768]; manifest.json",
        ".zip of the export_clip.py folder", "clip"),
    "reid": _kind(
        "Person re-ID", ["DIYKEY_REID_MODEL"], "file", "osnet_ain_x1_0_msmt17.onnx",
        "input [N, 3, 256, 128] → [N, D], D at most 1024", ".onnx", "osnet_ain_x1_0"),
    "face-pair": _kind(
        "Face pair", ["DIYKEY_FACE_MODELS"], "folder", "YuNet 2023mar + SFace 2021dec",
        f"{YUNET_FILE} (input [1, 3, H, W], 12 outputs) and {SFACE_FILE} "
        "([1, 3, 112, 112] → [1, 128])", ".zip of the two files", "yunet"),
    "gfpgan": _kind(
        "GFPGAN", ["DIYKEY_FACE_ENHANCE_MODEL"], "file", "gfpgan_1.3.onnx (GFPGAN v1.3)",
        "input [1, 3, 512, 512] → output [1, 3, 512, 512]", ".onnx", "gfpgan_1.3"),
    "owlv2": _kind(
        "OWLv2", ["DIYKEY_PACKAGE_MODEL"], "file", "owlv2-package.onnx (OWLv2 B/16)",
        "pixel_values [1, 3, S, S] → logits [1, Q, P], boxes [1, Q, 4]; prompts in the "
        "metadata", ".onnx", "owlv2"),
    "e5": _kind(
        "e5 text embedder", ["DIYKEY_E5_MODEL"], "folder", "multilingual-e5-small",
        "input_ids [N, T] → [N, T, 384] or [N, 384]; tokenizer.json", ".zip of the folder",
        "multilingual-e5-small"),
    "reranker": _kind(
        "Reranker", ["DIYKEY_RERANK_MODEL"], "folder", "ms-marco-MiniLM-L6-v2",
        "query and passage ids [N, T] → one logit [N, 1]; tokenizer.json",
        ".zip of the folder", "ms-marco-minilm-l6-v2"),
    "lpr-ocr": _kind(
        "LPR OCR", ["DIYKEY_LPR_OCR_MODEL"], "name", "cct-s-v2-global-model",
        "plate crop [N, H, W, C] → [N, slots, alphabet]; one *config.yaml",
        ".zip of the .onnx and its config.yaml", "cct-s-v2-global-model"),
    "vlm": _kind(
        "VLM", ["DIYKEY_VLM_MODEL"], "name", "qwen3-vl-2b-int4 (Qwen3-VL-2B, int4)",
        "chat model folder: config.json, weights, tokenizer", ".zip of the model folder",
        "qwen3-vl-2b"),
    "stt": _kind(
        "Speech to text", ["DIYKEY_STT_MODEL"], "name", "whisper-large-v3-turbo",
        "Whisper model folder: config.json, weights, tokenizer", ".zip of the model folder",
        "whisper-large-v3-turbo"),
}
SETTING_KINDS = {key: kind for kind, spec in KINDS.items() for key in spec["settings"]}


def kind_for_setting(key):
    """The model kind a setting takes, or None for a setting that takes no model file."""
    return SETTING_KINDS.get(key)


def shape_text(shape):
    return "[" + ", ".join("N" if d is None else str(d) for d in shape) + "]"


def _dim(d):
    """onnxruntime's dim: an int, a symbol name, or None. Symbols and unknowns become None."""
    return d if isinstance(d, int) and d >= 0 else None


def _fits(actual, expected):
    """A fixed dim must equal the expected one; a dynamic dim fits anything."""
    if len(actual) != len(expected):
        return False
    return all(e is None or a is None or a == e for a, e in zip(actual, expected))


def _need(what, label, actual, expected):
    if not _fits(actual, expected):
        raise CheckError(f"Not {label}: {what} shape {shape_text(actual)} expected "
                         f"{shape_text(expected)}")


class _Onnx:
    def __init__(self, path):
        try:
            import onnxruntime as ort
        except ImportError:
            raise CheckError("onnxruntime is not installed, so ONNX models can't be checked")
        if not os.path.isfile(path):
            raise CheckError(f"not a file: {os.path.basename(path)}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        try:
            session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        except Exception as e:  # noqa: BLE001 - any load failure is the user's file
            reason = str(e).strip().splitlines()[0][:200] if str(e).strip() else type(e).__name__
            raise CheckError(f"{os.path.basename(path)} is not an ONNX model onnxruntime "
                             f"can open: {reason}")
        self.inputs = [{"name": i.name, "shape": [_dim(d) for d in i.shape], "type": i.type}
                       for i in session.get_inputs()]
        self.outputs = [{"name": o.name, "shape": [_dim(d) for d in o.shape], "type": o.type}
                        for o in session.get_outputs()]
        self.metadata = dict(session.get_modelmeta().custom_metadata_map)

    def checked(self, prefix=""):
        def rows(items):
            return [{**i, "name": prefix + i["name"]} for i in items]
        return {"inputs": rows(self.inputs), "outputs": rows(self.outputs)}


def _summary(checked):
    ins = ", ".join(f"{i['name']} {shape_text(i['shape'])}" for i in checked["inputs"])
    outs = ", ".join(f"{o['name']} {shape_text(o['shape'])}" for o in checked["outputs"])
    return f"{ins} → {outs}" if ins or outs else ""


def _first(onnx, label):
    if not onnx.inputs or not onnx.outputs:
        raise CheckError(f"Not {label}: the model has no inputs or no outputs")
    return onnx.inputs[0]["shape"], onnx.outputs[0]["shape"]


def _read_lines(path, limit=_SMALL_FILE):
    if os.path.getsize(path) > limit:
        raise CheckError(f"{os.path.basename(path)} is larger than a text file of its kind")
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read().splitlines()


def _require_file(path, label, what):
    if not os.path.isfile(path):
        raise CheckError(f"Not {label}: {what} is missing")
    return path


# ---- one check per kind: (path) -> {"inputs", "outputs", ...} or CheckError ----

def _check_coco(path):
    label = "a COCO detector"
    onnx = _Onnx(path)
    inp, out = _first(onnx, label)
    _need("input", label, inp, [None, 3, None, None])
    # ram_tagger reads the letterbox size from the input, so it must be fixed and square.
    if inp[2] is None or inp[2] != inp[3]:
        raise CheckError(f"Not {label}: input shape {shape_text(inp)} needs a fixed square "
                         "size, e.g. [1, 3, 320, 320]")
    _need("output", label, out, [1, 84, None])
    names = onnx.metadata.get("names")
    if not names:
        raise CheckError(f"Not {label}: no class names in the model's metadata ('names'); "
                         "export it with tools/model_export/export_yolov9.py")
    import ast
    try:
        parsed = ast.literal_eval(names)
    except (ValueError, SyntaxError):
        raise CheckError(f"Not {label}: the metadata's class names don't parse")
    if not isinstance(parsed, dict) or len(parsed) != 80 or parsed.get(0) != "person":
        raise CheckError(f"Not {label}: expected the 80 COCO class names starting with "
                         "person in the metadata")
    return onnx.checked()


def _check_ram_plus(path):
    label = "a RAM++ model"
    folder = os.path.dirname(path)
    tags = _read_lines(_require_file(os.path.join(folder, "ram_plus_tags.txt"), label,
                                     "ram_plus_tags.txt beside the model"))
    thresholds = _read_lines(_require_file(os.path.join(folder, "ram_plus_thresholds.txt"),
                                           label, "ram_plus_thresholds.txt beside the model"))
    values = " ".join(thresholds).split()
    try:
        [float(v) for v in values]
    except ValueError:
        raise CheckError(f"Not {label}: ram_plus_thresholds.txt holds a line that is not a "
                         "number")
    if len(values) != len(tags):
        raise CheckError(f"Not {label}: {len(tags)} tags but {len(values)} thresholds")
    onnx = _Onnx(path)
    inp, out = _first(onnx, label)
    _need("input", label, inp, [None, 3, 384, 384])
    _need("output", label, out, [None, len(tags)])
    return onnx.checked()


def _check_ram_tags(path):
    label = "a Protect tag list"
    if not os.path.isfile(path):
        raise CheckError(f"Not {label}: not a file")
    rows = 0
    for line in _read_lines(path):
        parts = line.split("\t")
        if len(parts) >= 3 and parts[2].strip().lower() in ("true", "false"):
            rows += 1
    if not rows:
        raise CheckError(f"Not {label}: no tab-separated row with a tag id, a name and "
                         "true/false (Protect's app/fixtures/ram_tags.csv)")
    return {"inputs": [], "outputs": [], "rows": rows}


def _ir_ports(xml_path):
    """{"inputs": [...], "outputs": [...], "bin_needed": bytes} from an OpenVINO IR .xml,
    read as XML; the weights are never loaded."""
    import xml.etree.ElementTree as ET
    with open(xml_path, "rb") as f:
        head = f.read(4096)
    # Entity declarations can expand without bound; an IR file never has one.
    if b"<!DOCTYPE" in head or b"<!ENTITY" in head:
        raise CheckError(f"{os.path.basename(xml_path)} is not an OpenVINO IR file")
    inputs, outputs, needed = [], [], 0
    try:
        for _, el in ET.iterparse(xml_path, events=("end",)):
            if el.tag != "layer":
                continue
            kind = el.get("type")
            data = el.find("data")
            if kind == "Parameter":
                port = el.find("output/port")
                dims = [int(d.text) for d in port.iter("dim")] if port is not None else []
                inputs.append({"name": el.get("name"), "shape": [d if d >= 0 else None
                                                                  for d in dims],
                               "type": data.get("element_type") if data is not None else ""})
            elif kind == "Result":
                port = el.find("input/port")
                dims = [int(d.text) for d in port.iter("dim")] if port is not None else []
                name = el.get("output_names") or (el.get("name") or "").split("/")[0]
                outputs.append({"name": name, "shape": [d if d >= 0 else None for d in dims],
                                "type": ""})
            elif kind == "Const" and data is not None and data.get("offset") is not None:
                needed = max(needed, int(data.get("offset")) + int(data.get("size") or 0))
            el.clear()
    except (ET.ParseError, ValueError, TypeError) as e:
        raise CheckError(f"{os.path.basename(xml_path)} is not an OpenVINO IR file: {e}")
    return {"inputs": inputs, "outputs": outputs, "bin_needed": needed}


def _check_clip(path):
    label = "a CLIP OpenVINO export"
    if not os.path.isdir(path):
        raise CheckError(f"Not {label}: expected a folder (export_clip.py's output)")
    manifest = os.path.join(path, "manifest.json")
    _require_file(manifest, label, "manifest.json")
    try:
        with open(manifest, encoding="utf-8") as f:
            m = json.load(f)
        image, text = m["image"], m["text"]
        dim = int(m["embedding"]["dim"])
    except (OSError, ValueError, KeyError, TypeError):
        raise CheckError(f"Not {label}: manifest.json lacks image, text or embedding")
    steps = {k: image.get(k) for k in CLIP_IMAGE_STEPS}
    if dim != CLIP_DIM:
        raise CheckError(f"Not {label}: {dim}-d embeddings, Protect stores {CLIP_DIM}-d "
                         "(ViT-L/14)")
    if steps != CLIP_IMAGE_STEPS or text.get("clean") != "lower":
        raise CheckError(f"Not {label}: preprocessing {steps}, text clean "
                         f"{text.get('clean')!r} differ from what clip_embed implements")
    checked = {"inputs": [], "outputs": []}
    try:
        size, context = int(image["size"]), int(text["context_length"])
    except (KeyError, TypeError, ValueError):
        raise CheckError(f"Not {label}: manifest.json lacks the image size or text length")
    for tower, want_in in (("image", [None, 3, size, size]), ("text", [None, context])):
        spec = m[tower]
        names = [spec.get("xml"), spec.get("input"), spec.get("output")]
        if not all(isinstance(n, str) and n for n in names) or \
                os.path.basename(names[0]) != names[0]:
            raise CheckError(f"Not {label}: manifest.json's {tower} entry is incomplete")
        xml = _require_file(os.path.join(path, names[0]), label, names[0])
        weights = _require_file(xml[:-4] + ".bin", label, os.path.basename(xml)[:-4] + ".bin")
        ports = _ir_ports(xml)
        if os.path.getsize(weights) < ports["bin_needed"]:
            raise CheckError(f"Not {label}: {os.path.basename(weights)} is shorter than "
                             "its .xml needs (an incomplete copy?)")
        inp = next((p for p in ports["inputs"] if p["name"] == names[1]), None)
        out = next((p for p in ports["outputs"] if p["name"] == names[2]), None)
        if inp is None or out is None:
            raise CheckError(f"Not {label}: {names[0]} has no input {names[1]!r} or no "
                             f"output {names[2]!r}")
        _need(f"{tower} input", label, inp["shape"], want_in)
        _need(f"{tower} output", label, out["shape"], [None, CLIP_DIM])
        checked["inputs"].append({**inp, "name": f"{tower}:{inp['name']}"})
        checked["outputs"].append({**out, "name": f"{tower}:{out['name']}"})
    vocab = text.get("vocab")
    if not isinstance(vocab, str) or os.path.basename(vocab) != vocab:
        raise CheckError(f"Not {label}: manifest.json names no tokenizer vocabulary")
    _require_file(os.path.join(path, vocab), label, vocab)
    return checked


def _check_reid(path):
    label = "a person re-ID model"
    if path.lower().endswith((".pth", ".pt")):
        raise CheckError("A .pth checkpoint needs torch to check; upload the ONNX export "
                         "(tools/model_export/export_osnet.py) instead")
    onnx = _Onnx(path)
    inp, out = _first(onnx, label)
    _need("input", label, inp, [None, 3, 256, 128])
    _need("output", label, out, [None, None])
    if out[1] is not None and out[1] > REID_MAX_DIM:
        raise CheckError(f"Not {label}: {out[1]}-d vectors, Protect stores at most "
                         f"{REID_MAX_DIM}")
    return onnx.checked()


def _check_face_pair(path):
    label = "a face model pair"
    if not os.path.isdir(path):
        raise CheckError(f"Not {label}: expected a folder with {YUNET_FILE} and {SFACE_FILE}")
    for name in (YUNET_FILE, SFACE_FILE):
        _require_file(os.path.join(path, name), label,
                      f"{name} (face_recog loads these two names)")
    yunet = _Onnx(os.path.join(path, YUNET_FILE))
    inp, _ = _first(yunet, "a YuNet face detector")
    _need("detector input", "a YuNet face detector", inp, [1, 3, None, None])
    missing = [n for n in YUNET_OUTPUTS if n not in {o["name"] for o in yunet.outputs}]
    if missing:
        raise CheckError(f"Not a YuNet face detector: outputs {', '.join(missing)} are missing")
    sface = _Onnx(os.path.join(path, SFACE_FILE))
    inp, out = _first(sface, "an SFace face embedder")
    _need("embedder input", "an SFace face embedder", inp, [1, 3, 112, 112])
    _need("embedder output", "an SFace face embedder", out, [1, 128])
    det, emb = yunet.checked("detector:"), sface.checked("embedder:")
    return {"inputs": det["inputs"] + emb["inputs"], "outputs": det["outputs"] + emb["outputs"]}


def _check_gfpgan(path):
    label = "a GFPGAN model"
    onnx = _Onnx(path)
    inp, out = _first(onnx, label)
    _need("input", label, inp, [1, 3, 512, 512])
    _need("output", label, out, [1, 3, 512, 512])
    return onnx.checked()


def _check_owlv2(path):
    label = "an OWLv2 package model"
    onnx = _Onnx(path)
    if [i["name"] for i in onnx.inputs] != ["pixel_values"]:
        raise CheckError(f"Not {label}: inputs {[i['name'] for i in onnx.inputs]} expected "
                         "['pixel_values']")
    inp = onnx.inputs[0]["shape"]
    _need("input", label, inp, [1, 3, None, None])
    try:
        info = json.loads(onnx.metadata.get("diykey") or "")
        roles = [p["role"] for p in info["prompts"]]
        size = int(info["size"])
        if len(info["mean"]) != 3 or len(info["std"]) != 3:
            raise ValueError
    except (ValueError, KeyError, TypeError):
        raise CheckError(f"Not {label}: no prompts, size, mean and std in its 'diykey' "
                         "metadata; export it with tools/model_export/export_owlv2.py")
    if "package" not in roles:
        raise CheckError(f"Not {label}: none of its prompts has the package role")
    _need("input", label, inp, [1, 3, size, size])
    if len(onnx.outputs) < 2:
        raise CheckError(f"Not {label}: expected two outputs, logits and boxes")
    _need("logits output", label, onnx.outputs[0]["shape"], [1, None, len(roles)])
    _need("boxes output", label, onnx.outputs[1]["shape"], [1, None, 4])
    return onnx.checked()


def text_model_files(path):
    """(model.onnx, tokenizer.json) as text_onnx.find_files finds them."""
    if not os.path.isdir(path):
        raise CheckError("expected a folder with one .onnx and tokenizer.json")
    onnx = sorted(glob.glob(os.path.join(glob.escape(path), "*.onnx"))) or \
        sorted(glob.glob(os.path.join(glob.escape(path), "onnx", "*.onnx")))
    tok = os.path.join(path, "tokenizer.json")
    if len(onnx) != 1 or not os.path.isfile(tok):
        raise CheckError(f"needs one .onnx (at the top or under onnx/) and tokenizer.json; "
                         f"found {len(onnx)} .onnx and "
                         f"{'a' if os.path.isfile(tok) else 'no'} tokenizer.json")
    return onnx[0], tok


def _check_tokenizer(tok, label):
    if os.path.getsize(tok) > 256 << 20:
        raise CheckError(f"Not {label}: tokenizer.json is too large")
    try:
        from tokenizers import Tokenizer
    except ImportError:
        try:
            with open(tok, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            raise CheckError(f"Not {label}: tokenizer.json is not JSON")
        if not isinstance(data, dict) or "model" not in data:
            raise CheckError(f"Not {label}: tokenizer.json has no model section")
        return
    try:
        Tokenizer.from_file(tok).encode("query: a parcel at the door")
    except Exception as e:  # noqa: BLE001 - any failure means the loader would fail too
        raise CheckError(f"Not {label}: tokenizer.json doesn't load ({str(e)[:120]})")


def _text_model(path, label):
    try:
        model, tok = text_model_files(path)
    except CheckError as e:
        raise CheckError(f"Not {label}: {e}")
    _check_tokenizer(tok, label)
    onnx = _Onnx(model)
    names = [i["name"] for i in onnx.inputs]
    extra = [n for n in names if n not in TEXT_INPUTS]
    if "input_ids" not in names or extra:
        raise CheckError(f"Not {label}: inputs {names}; text_onnx feeds only "
                         f"{', '.join(TEXT_INPUTS)}")
    for i in onnx.inputs:
        _need(f"{i['name']} input", label, i["shape"], [None, None])
    if not onnx.outputs:
        raise CheckError(f"Not {label}: the model has no outputs")
    return onnx


def _check_e5(path):
    label = "an e5 text embedder"
    onnx = _text_model(path, label)
    out = onnx.outputs[0]["shape"]
    if not (_fits(out, [None, None, E5_DIM]) or _fits(out, [None, E5_DIM])):
        raise CheckError(f"Not {label}: output shape {shape_text(out)} expected "
                         f"[N, T, {E5_DIM}] or [N, {E5_DIM}] (Protect stores {E5_DIM}-d)")
    return onnx.checked()


def _check_reranker(path):
    label = "a reranker"
    onnx = _text_model(path, label)
    out = onnx.outputs[0]["shape"]
    if not (_fits(out, [None, 1]) or _fits(out, [None])):
        raise CheckError(f"Not {label}: output shape {shape_text(out)} expected [N, 1], "
                         "one logit per (query, passage)")
    return onnx.checked()


_YAML_LINE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.*?)\s*$")


def _plate_config(path):
    """The scalar keys of a fast-plate-ocr *config.yaml, without a YAML library."""
    values = {}
    for line in _read_lines(path, 1 << 20):
        match = _YAML_LINE.match(line)
        if not match:
            continue
        value = match.group(2)
        if value[:1] in ("'", '"') and value[-1:] == value[:1] and len(value) >= 2:
            value = value[1:-1]
        elif "#" in value:
            value = value.split("#", 1)[0].strip()
        values[match.group(1)] = value
    return values


def lpr_files(path):
    """(onnx, config.yaml) the way lpr.ocr_model_kwargs finds them."""
    folder = path if os.path.isdir(path) else os.path.dirname(path) or "."
    if os.path.isdir(path):
        onnx = sorted(os.path.join(folder, f) for f in os.listdir(folder)
                      if f.lower().endswith(".onnx"))
    elif path.lower().endswith(".onnx"):
        onnx = [path]
    else:
        raise CheckError("Not an LPR OCR model: expected a folder or an .onnx file")
    yaml = sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith("config.yaml"))
    if len(onnx) != 1 or len(yaml) != 1:
        raise CheckError(f"Not an LPR OCR model: needs one .onnx and one *config.yaml, found "
                         f"{len(onnx)} and {len(yaml)}")
    return onnx[0], yaml[0]


def _check_lpr_ocr(path):
    label = "an LPR OCR model"
    model, yaml = lpr_files(path)
    cfg = _plate_config(yaml)
    try:
        slots, height, width = (int(cfg["max_plate_slots"]), int(cfg["img_height"]),
                                int(cfg["img_width"]))
        alphabet = cfg["alphabet"]
    except (KeyError, ValueError):
        raise CheckError(f"Not {label}: {os.path.basename(yaml)} lacks max_plate_slots, "
                         "alphabet, img_height or img_width")
    if cfg.get("pad_char") and cfg["pad_char"] not in alphabet:
        raise CheckError(f"Not {label}: the pad character is not in the alphabet")
    channels = 1 if cfg.get("image_color_mode", "grayscale") == "grayscale" else 3
    onnx = _Onnx(model)
    inp, out = _first(onnx, label)
    _need("input", label, inp, [None, height, width, channels])
    _need("output", label, out, [None, slots, len(alphabet)])
    return onnx.checked()


def _safetensors_ok(path):
    """A safetensors file starts with a little-endian header length and a JSON header."""
    try:
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 2 <= n <= 100 << 20:
                return False
            header = json.loads(f.read(n))
    except (OSError, ValueError):
        return False
    return isinstance(header, dict)


def _hf_folder(path, label, want=None):
    """A Hugging Face style model folder: config.json, weights and a tokenizer."""
    if not os.path.isdir(path):
        raise CheckError(f"Not {label}: expected a model folder")
    config = _require_file(os.path.join(path, "config.json"), label, "config.json")
    try:
        with open(config, encoding="utf-8") as f:
            cfg = json.load(f)
        if not isinstance(cfg, dict):
            raise ValueError
    except (OSError, ValueError):
        raise CheckError(f"Not {label}: config.json is not a JSON object")
    model_type = str(cfg.get("model_type") or "")
    arch = " ".join(str(a) for a in cfg.get("architectures") or [])
    if want and want not in model_type.lower() and want not in arch.lower():
        raise CheckError(f"Not {label}: config.json says model_type {model_type!r}")
    files = os.listdir(path)
    safetensors = [f for f in files if f.endswith(".safetensors")]
    ov = [f for f in files if f.startswith("openvino_") and f.endswith(".xml")]
    if not safetensors and not ov:
        raise CheckError(f"Not {label}: no weights (*.safetensors or openvino_*.xml)")
    bad = [f for f in safetensors if not _safetensors_ok(os.path.join(path, f))]
    if bad:
        raise CheckError(f"Not {label}: {bad[0]} is not a safetensors file")
    for xml in ov:
        if not os.path.isfile(os.path.join(path, xml[:-4] + ".bin")):
            raise CheckError(f"Not {label}: {xml[:-4]}.bin is missing")
    index = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(index):
        try:
            with open(index, encoding="utf-8") as f:
                shards = set(json.load(f)["weight_map"].values())
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            raise CheckError(f"Not {label}: model.safetensors.index.json doesn't parse")
        missing = sorted(s for s in shards if s not in safetensors)
        if missing:
            raise CheckError(f"Not {label}: weight shard {missing[0]} is missing")
    tokenizers = [f for f in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model",
                              "vocab.json") if f in files]
    if not tokenizers:
        raise CheckError(f"Not {label}: no tokenizer (tokenizer.json or "
                         "tokenizer_config.json)")
    return {"inputs": [], "outputs": [], "model_type": model_type,
            "weights": sorted(safetensors or ov)}


def _check_vlm(path):
    return _hf_folder(path, "a VLM folder")


def _check_stt(path):
    return _hf_folder(path, "a Whisper model folder", want="whisper")


CHECKS = {
    "coco-detector": _check_coco, "ram-plus": _check_ram_plus, "ram-tags": _check_ram_tags,
    "clip": _check_clip, "reid": _check_reid, "face-pair": _check_face_pair,
    "gfpgan": _check_gfpgan, "owlv2": _check_owlv2, "e5": _check_e5,
    "reranker": _check_reranker, "lpr-ocr": _check_lpr_ocr, "vlm": _check_vlm,
    "stt": _check_stt,
}


def check(kind, path):
    """{"inputs": [...], "outputs": [...], "summary": str, ...} when `path` is a model of
    `kind` as its loader expects it; CheckError with the reason otherwise."""
    fn = CHECKS.get(kind)
    if fn is None:
        raise CheckError(f"unknown model kind {kind!r}")
    if not os.path.exists(path):
        raise CheckError(f"not found: {os.path.basename(path)}")
    result = fn(path)
    result["summary"] = _summary(result)
    return result


def entry_for(kind, folder):
    """What the kind's setting points at inside an unpacked upload `folder`: the folder itself
    for folder kinds, else its one model file. CheckError when that is ambiguous."""
    spec = KINDS.get(kind)
    if spec is None:
        raise CheckError(f"unknown model kind {kind!r}")
    if spec["entry"] in ("folder", "name"):
        return folder
    suffix = ".csv" if kind == "ram-tags" else ".onnx"
    found = sorted(f for f in os.listdir(folder) if f.lower().endswith(suffix))
    if kind == "ram-plus" and "ram_plus.onnx" in found:
        found = ["ram_plus.onnx"]
    if len(found) != 1:
        raise CheckError(f"A {spec['label']} upload needs one {suffix} file; found "
                         f"{len(found)}")
    return os.path.join(folder, found[0])


_NAME_HINTS = (
    ("ram_plus", "ram-plus"), ("ram-plus", "ram-plus"), ("yolo", "coco-detector"),
    ("osnet", "reid"), ("reid", "reid"), ("gfpgan", "gfpgan"), ("owl", "owlv2"),
    ("rerank", "reranker"), ("marco", "reranker"), ("cross-encoder", "reranker"),
    ("e5", "e5"), ("whisper", "stt"),
)


def guess(path):
    """A likely kind for a file or folder from its names alone (cheap: no model is opened), or
    None. Listings use it for models that have no model.json."""
    name = os.path.basename(path.rstrip("/")).lower()
    if os.path.isdir(path):
        try:
            files = set(os.listdir(path))
        except OSError:
            return None
        if YUNET_FILE in files and SFACE_FILE in files:
            return "face-pair"
        if "manifest.json" in files and any(f.endswith("-image.xml") for f in files):
            return "clip"
        if "tokenizer.json" in files and (any(f.endswith(".onnx") for f in files)
                                          or "onnx" in files):
            for hint, kind in _NAME_HINTS:
                if hint in name and kind in ("e5", "reranker"):
                    return kind
            return None
        if any(f.lower().endswith("config.yaml") for f in files) and \
                any(f.lower().endswith(".onnx") for f in files):
            return "lpr-ocr"
        if "config.json" in files:
            return "stt" if "whisper" in name else "vlm"
        return None
    if name.endswith(".csv"):
        return "ram-tags"
    if name.endswith(".onnx"):
        if name in (YUNET_FILE, SFACE_FILE):
            return None
        for hint, kind in _NAME_HINTS:
            if hint in name and KINDS[kind]["entry"] == "file":
                return kind
    return None


def check_isolated(kind, path, timeout=600):
    """check() in a child process at low priority; CheckError on a failure, a crash or a
    timeout."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("DIYKEY_")}
    env.update(OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    try:
        proc = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), kind, path],
                              capture_output=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        raise CheckError(f"the check took longer than {timeout} s")
    lines = proc.stdout.decode("utf-8", "replace").strip().splitlines()
    try:
        result = json.loads(lines[-1])
    except (IndexError, ValueError):
        raise CheckError(f"the check stopped without an answer (exit {proc.returncode}); "
                         "the file may be damaged")
    if not result.get("ok"):
        raise CheckError(result.get("error") or "the check failed")
    return result["checked"]


def main(argv):
    if len(argv) != 2:
        print(json.dumps({"ok": False, "error": "usage: model_kinds.py KIND PATH"}))
        return 2
    try:
        os.nice(10)
    except OSError:
        pass
    try:
        print(json.dumps({"ok": True, "checked": check(argv[0], argv[1])}))
    except CheckError as e:
        print(json.dumps({"ok": False, "error": str(e)}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
