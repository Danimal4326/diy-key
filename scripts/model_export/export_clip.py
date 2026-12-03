# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build CLIP ViT-L/14 (OpenAI weights) as OpenVINO IR, so diy-key can make Find Anything's
768-d image and text embeddings without torch at runtime.

The model is open_clip's ViT-L-14-quickgelu with the OpenAI weights (MIT), the one
clip_embed.py loads with torch: open_clip_torch is pinned in requirements-clip.txt, and the
weights to a revision of the Hugging Face repository open_clip's "openai" tag downloads from,
with their sha256. Each tower is exported to ONNX (opset 17, dynamic batch) and converted to
OpenVINO IR with fp16 weights, which OpenVINO's CPU plugin runs in f32.

Nothing is written to <out-dir> unless the IR, run on the CPU through OpenVINO, matches open_clip
in torch fp32 on fixed crops of rknn_convert/bus.jpg and fixed queries: cosine >= MIN_COS for
every embedding, and the same best query for each crop and the same best crop for each query.
Inputs come from open_clip's own preprocess and tokenizer.

  python export_clip.py <work-dir> <out-dir>

Writes clip-vit-l-14-image.{xml,bin} (~610 MB), clip-vit-l-14-text.{xml,bin} (~250 MB),
open_clip's BPE vocabulary bpe_simple_vocab_16e6.txt.gz and manifest.json (preprocessing,
tokenizer, input/output names, sha256 of each file); keep them in one folder. Beside them go the
MIT notices: CLIP-LICENSE, OpenAI's (the weights and the vocabulary; github.com/openai/CLIP at
d05afc4), and OPEN_CLIP-LICENSE, copied from the installed open_clip_torch. Needs the packages
in requirements-clip.txt beside this script (see README.md), a 1.7 GB download and about 6 GB
of RAM.
"""
import argparse
import importlib.metadata
import json
import os
import shutil
import sys

import numpy as np
import torch
from PIL import Image

from _common import fetch, sha256

os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")  # convert_model reports usage otherwise
import open_clip  # noqa: E402
import openvino as ov  # noqa: E402

NAME = "ViT-L-14-quickgelu"
HF_REPO = "timm/vit_large_patch14_clip_224.openai"
HF_REV = "18d0535469bb561bf468d76c1d73aa35156c922b"
WEIGHTS = f"https://huggingface.co/{HF_REPO}/resolve/{HF_REV}/open_clip_model.safetensors"
WEIGHTS_SHA256 = "9ce2e8a8ebfff3793d7d375ad6d3c35cb9aebf3de7ace0fc7308accab7cd207e"
DIM = 768
MIN_COS = 0.9999
BUS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                   "rknn_convert", "bus.jpg")
# (x1, y1, x2, y2) in bus.jpg, which is letterboxed: the photo spans x 80..560.
CROPS = {
    "bus": (85, 135, 560, 430),
    "man in cream coat": (110, 235, 225, 535),
    "man in black coat": (210, 240, 285, 510),
    "person at right edge": (475, 280, 560, 520),
    "person at left edge": (80, 330, 125, 520),
    "whole photo": (80, 0, 560, 640),
}
# Every first and second choice (either direction) is >= 0.016 apart in torch, ~200x the IR's
# error: a near tie would make the top-1 check fail on rounding alone.
QUERIES = [
    "a photo of a bus", "a street scene", "a man in a cream fleece coat",
    "a man in a long black coat", "a man wearing sunglasses", "a person in a patterned jacket",
    "a photo of a truck", "a photo of a bicycle", "a photo of a cat", "a photo of night",
]
OPENAI_LICENSE = """MIT License

Copyright (c) 2021 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

"""
TOWERS = {"image": ("pixel_values", [-1, 3, 224, 224], "float32"),
          "text": ("input_ids", [-1, 77], "int64")}


class Tower(torch.nn.Module):
    """One of CLIP's encoders; the whole model is a submodule so tracing sees its weights."""

    def __init__(self, model, kind):
        super().__init__()
        self.model = model
        self.kind = kind

    def forward(self, x):
        return getattr(self.model, f"encode_{self.kind}")(x)


def unit(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def check(model, stage, images, tokens):
    """True if the IR in stage matches torch on images/tokens; prints what it found."""
    with torch.no_grad():
        want = {"image": model.encode_image(images).numpy(),
                "text": model.encode_text(tokens).numpy()}
    feed = {"image": images.numpy(), "text": tokens.numpy()}
    core = ov.Core()
    have = {}
    for kind in TOWERS:
        # f32 explicitly: on CPUs with AMX the plugin would otherwise run bf16.
        cm = core.compile_model(os.path.join(stage, f"clip-vit-l-14-{kind}.xml"), "CPU",
                                {"INFERENCE_PRECISION_HINT": "f32"})
        have[kind] = cm(feed[kind])[0]

    ok = True
    for kind in TOWERS:
        cos = (unit(have[kind]) * unit(want[kind])).sum(1)
        print(f"{kind}: {len(cos)} embeddings of {have[kind].shape[1]}, cosine against torch "
              f"min {cos.min():.7f} (1 - cos up to {1 - cos.min():.1e})")
        ok = ok and have[kind].shape[1] == DIM and bool(cos.min() >= MIN_COS)

    names = list(CROPS)
    ref = unit(want["text"]) @ unit(want["image"]).T
    got = unit(have["text"]) @ unit(have["image"]).T
    for axis, rows, cols, label in ((1, QUERIES, names, "query -> crop"),
                                    (0, names, QUERIES, "crop -> query")):
        best_ref, best_got = ref.argmax(axis), got.argmax(axis)
        same = int((best_ref == best_got).sum())
        top2 = np.sort(ref, axis=axis)
        gap = float((top2.take(-1, axis) - top2.take(-2, axis)).min())
        print(f"{label}: top-1 unchanged for {same}/{len(rows)} "
              f"(closest first/second in torch: {gap:.4f} cosine apart)")
        for i, row in enumerate(rows):
            if best_ref[i] != best_got[i]:
                print(f"  {row!r}: torch {cols[best_ref[i]]!r}, IR {cols[best_got[i]]!r}")
        ok = ok and same == len(rows)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("work_dir", help="for the weights (reused on a rerun) and the export")
    ap.add_argument("out_dir")
    args = ap.parse_args()

    licence = [f for f in importlib.metadata.distribution("open_clip_torch").files or ()
               if f.name == "LICENSE"]
    if len(licence) != 1:
        sys.exit(f"open_clip_torch's LICENSE not found in its metadata ({licence})")

    os.makedirs(args.work_dir, exist_ok=True)
    weights = fetch(WEIGHTS, os.path.join(args.work_dir, "open_clip_model.safetensors"),
                    WEIGHTS_SHA256)
    tag = open_clip.get_pretrained_cfg(NAME, "openai")
    if tag.get("hf_hub", "").rstrip("/") != HF_REPO:
        sys.exit(f"open_clip's {NAME}/openai weights are {tag.get('hf_hub')}, pinned {HF_REPO}")
    model, _, preprocess = open_clip.create_model_and_transforms(NAME, pretrained=weights)
    model.eval()
    tokenizer = open_clip.get_tokenizer(NAME)
    norm = preprocess.transforms[-1]
    acts = {type(t.resblocks[0].mlp.gelu).__name__
            for t in (model.visual.transformer, model.transformer)}
    if acts != {"QuickGELU"}:
        sys.exit(f"{NAME} uses {acts}, not QuickGELU; the OpenAI weights need QuickGELU")
    if (tuple(norm.mean), tuple(norm.std)) != (tuple(tag["mean"]), tuple(tag["std"])):
        sys.exit(f"preprocess normalises with {norm.mean}/{norm.std}, OpenAI uses "
                 f"{tag['mean']}/{tag['std']}")
    if not isinstance(tokenizer, open_clip.tokenizer.SimpleTokenizer):
        sys.exit(f"{NAME} tokenizer is {type(tokenizer).__name__}, not SimpleTokenizer")

    stage = os.path.join(args.work_dir, "clip_out")
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    photo = Image.open(BUS).convert("RGB")
    images = torch.stack([preprocess(photo.crop(box)) for box in CROPS.values()])
    tokens = tokenizer(QUERIES)
    for kind, example in (("image", images[:1]), ("text", tokens[:1])):
        inp = TOWERS[kind][0]
        onnx_path = os.path.join(stage, f"clip-vit-l-14-{kind}.onnx")
        torch.onnx.export(Tower(model, kind).eval(), (example,), onnx_path, input_names=[inp],
                          output_names=["embeds"],
                          dynamic_axes={inp: {0: "batch"}, "embeds": {0: "batch"}},
                          opset_version=17, do_constant_folding=True, dynamo=False)
        ov.save_model(ov.convert_model(onnx_path),
                      os.path.join(stage, f"clip-vit-l-14-{kind}.xml"), compress_to_fp16=True)
        os.remove(onnx_path)
    vocab = os.path.basename(open_clip.tokenizer.default_bpe())
    shutil.copyfile(open_clip.tokenizer.default_bpe(), os.path.join(stage, vocab))

    if not check(model, stage, images, tokens):
        sys.exit("export does not match open_clip in torch; nothing written")

    files = sorted(os.listdir(stage))
    manifest = {
        "model": NAME,
        "pretrained": {"tag": "openai", "url": WEIGHTS, "sha256": WEIGHTS_SHA256},
        "versions": {p: importlib.metadata.version(p)
                     for p in ("torch", "open_clip_torch", "onnx", "openvino")},
        "embedding": {"dim": DIM, "normalized": False},
        "weights": "f16",
        "checked_precision": "f32",
        "image": {"xml": "clip-vit-l-14-image.xml", "input": TOWERS["image"][0],
                  "shape": TOWERS["image"][1], "dtype": TOWERS["image"][2], "output": "embeds",
                  "size": model.visual.image_size[0], "resize": tag["resize_mode"],
                  "interpolation": tag["interpolation"], "crop": "center", "mode": "RGB",
                  "scale": 1 / 255, "mean": list(tag["mean"]), "std": list(tag["std"])},
        "text": {"xml": "clip-vit-l-14-text.xml", "input": TOWERS["text"][0],
                 "shape": TOWERS["text"][1], "dtype": TOWERS["text"][2], "output": "embeds",
                 "context_length": tokenizer.context_length, "vocab": vocab,
                 "clean": tokenizer.clean_fn.__name__.removeprefix("_clean_"),
                 "sot": tokenizer.sot_token_id, "eot": tokenizer.eot_token_id},
        "files": {f: {"bytes": os.path.getsize(os.path.join(stage, f)),
                      "sha256": sha256(os.path.join(stage, f))} for f in files},
    }
    with open(os.path.join(stage, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")

    with open(os.path.join(stage, "CLIP-LICENSE"), "w", encoding="utf-8", newline="") as f:
        f.write(OPENAI_LICENSE)
    shutil.copyfile(licence[0].locate(), os.path.join(stage, "OPEN_CLIP-LICENSE"))

    os.makedirs(args.out_dir, exist_ok=True)
    for name in (*files, "manifest.json", "CLIP-LICENSE", "OPEN_CLIP-LICENSE"):
        shutil.move(os.path.join(stage, name), os.path.join(args.out_dir, name))
    print(f"wrote {', '.join(files)}, manifest.json, CLIP-LICENSE and OPEN_CLIP-LICENSE to "
          f"{args.out_dir}")


if __name__ == "__main__":
    main()
