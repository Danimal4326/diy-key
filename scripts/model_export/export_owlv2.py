# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build owlv2-package.onnx, the parcel detector diy-key loads from DIYKEY_PACKAGE_MODEL
(diykey/stage3_wss/package_detect.py).

OWLv2 B/16 (google/owlv2-base-patch16-ensemble, Apache-2.0) is an open-vocabulary detector: a
CLIP-style text tower turns each prompt into a query vector, and the image tower scores every
one of its 3600 boxes against those vectors. diy-key always asks the same few questions, so the
text tower runs here, once, and its query vectors are stored in the graph as constants. The
exported model is the image tower plus OWLv2's class and box heads (transformers 4.36.2
Owlv2ForObjectDetection.image_embedder, class_predictor and box_predictor), about 60% of the
weights, so a frame never pays for the prompts.

Contract (what package_detect.py feeds it): input pixel_values [1, 3, 960, 960] float32, the
frame padded at the bottom/right to a square with grey 0.5, resized to 960 and normalised with
CLIP's mean/std. Outputs logits [1, 3600, Q] (before the sigmoid, one column per prompt) and
boxes [1, 3600, 4] (cx, cy, w, h on 0..1 of the padded square). The prompts, their roles
("package" or "other", a look-alike a package box must beat) and the preprocessing are in the
model's metadata (key "diykey") and in owlv2-package.json beside it.

Nothing is written to <out-dir> unless onnxruntime on the CPU matches OWLv2 in torch fp32
(the full Owlv2ForObjectDetection forward with the same prompts, text tower included) on
rknn_convert/bus.jpg and two seeded random images, preprocessed by transformers'
Owlv2Processor: largest logit difference at most MAX_LOGIT_DIFF, largest box difference at most
MAX_BOX_DIFF, and the same best box for every prompt.

  python export_owlv2.py <work-dir> <out-dir>

Writes owlv2-package.onnx (~0.4 GB), owlv2-package.json (source, versions, prompts,
preprocessing, sha256) and OWLV2-LICENSE (the Apache License 2.0 the weights are published
under). Needs the packages in requirements.txt beside this script (see README.md), a 0.6 GB
download, about 4 GB of RAM and a minute of CPU; run it from a checkout.
"""
import argparse
import importlib.metadata
import json
import os
import shutil
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image

from _common import fetch, sha256, strip_stack_traces

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
BUS = os.path.join(ROOT, "rknn_convert", "bus.jpg")
REPO = "google/owlv2-base-patch16-ensemble"
REV = "cfd3195ba4ea9592eec887ded089f4c08eff231d"
FILES = {
    "config.json": "ba9df8c25a4b8461887dd0a93d9252c9cd84697fe8d49a9d8794ce409af9acb2",
    "preprocessor_config.json": "cf3e396635b797ee1a464e1b2836e98748f8edac19e89aaa2c93b55ac15b0064",
    "tokenizer_config.json": "b55cda6198e152ded427c8a9b3faf1cccf27a7fa080697a62f6ff143f511f44f",
    "special_tokens_map.json": "d6e2b9cf664efbad2d22998b8d3da986abcbeed3e0825ad33605c9401f9cf73e",
    "added_tokens.json": "e5dc0da35d20111e8ff3fdfc03682beca23d5f94ed74331bce81786b2636a24f",
    "vocab.json": "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
    "merges.txt": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    "model.safetensors": "e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7",
}
APACHE = "https://www.apache.org/licenses/LICENSE-2.0.txt"
APACHE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
NAME = "owlv2-package"
OPSET = 17
SIZE = 960
MEAN = [0.48145466, 0.4578275, 0.40821073]
STD = [0.26862954, 0.26130258, 0.27577711]
# What package_detect.py asks. An "other" prompt is a look-alike: a box that scores higher on
# one of them than on every package prompt is not a package (doormats, bins, planters).
PROMPTS = [
    ("a package", "package"), ("a parcel", "package"), ("a cardboard box", "package"),
    ("a doormat", "other"), ("a trash bin", "other"), ("a flower pot", "other"),
]
MAX_LOGIT_DIFF = 5e-3
MAX_BOX_DIFF = 5e-4
THREADS = min(8, os.cpu_count() or 1)  # torch and onnxruntime otherwise take every core
LICENSE_HEAD = f"""OWLv2 B/16 ensemble weights (Hugging Face {REPO} at {REV}),
by Google, from google-research/scenic (OWL-ViT v2). Licensed under the Apache License,
Version 2.0, reproduced below. owlv2-package.onnx is those weights converted to ONNX by
diy-key's scripts/model_export/export_owlv2.py: the image tower and its class and box heads,
with the text embeddings of a few fixed prompts stored as constants.

"""


class PackageOwl(torch.nn.Module):
    """OWLv2's image tower and heads, with the prompts' query vectors fixed."""

    def __init__(self, det, queries):
        super().__init__()
        self.det = det
        self.register_buffer("queries", queries[None])  # [1, Q, 512]

    def forward(self, pixel_values):
        feature_map, _ = self.det.image_embedder(pixel_values)
        b, h, w, d = feature_map.shape
        feats = torch.reshape(feature_map, (b, h * w, d))
        logits, _ = self.det.class_predictor(feats, self.queries, None)
        boxes = self.det.box_predictor(feats, feature_map)
        return logits, boxes


def images():
    out = {"bus.jpg": Image.open(BUS).convert("RGB")}
    rng = np.random.default_rng(0)
    for h, w in ((480, 640), (720, 1280)):
        out[f"random {w}x{h}"] = Image.fromarray(rng.integers(0, 256, (h, w, 3), np.uint8))
    return out


def check(det, processor, onnx_path):
    """True if onnxruntime on onnx_path matches the full OWLv2 forward in torch."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = THREADS
    sess = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
    ins, outs = sess.get_inputs(), sess.get_outputs()
    print("inputs", [(i.name, i.shape) for i in ins], "outputs", [(o.name, o.shape) for o in outs])
    ok = ([i.name for i in ins] == ["pixel_values"] and ins[0].shape == [1, 3, SIZE, SIZE]
          and [o.name for o in outs] == ["logits", "boxes"])
    texts = [[p for p, _ in PROMPTS]]
    for name, img in images().items():
        inputs = processor(text=texts, images=img, return_tensors="pt")
        with torch.no_grad():
            want = det(**inputs)
        want_logits = want.logits.numpy()
        want_boxes = want.pred_boxes.numpy()
        logits, boxes = sess.run(None, {"pixel_values": inputs["pixel_values"].numpy()})
        dl = float(np.abs(logits - want_logits).max())
        db = float(np.abs(boxes - want_boxes).max())
        same = bool((logits[0].argmax(0) == want_logits[0].argmax(0)).all())
        best = 1 / (1 + np.exp(-want_logits[0].max(0)))
        print(f"{name}: logits max diff {dl:.2e}, boxes max diff {db:.2e}, best box per prompt "
              f"{'same' if same else 'DIFFERENT'}; best score per prompt (torch) "
              + ", ".join(f"{p} {s:.3f}" for (p, _), s in zip(PROMPTS, best)))
        ok = ok and dl <= MAX_LOGIT_DIFF and db <= MAX_BOX_DIFF and same
    return ok


def main():
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("work_dir", help="for the downloaded weights (reused on a rerun) and the export")
    ap.add_argument("out_dir")
    args = ap.parse_args()

    torch.set_num_threads(THREADS)
    src = os.path.join(args.work_dir, f"owlv2-{REV[:8]}")
    os.makedirs(src, exist_ok=True)
    for name, digest in FILES.items():
        fetch(f"https://huggingface.co/{REPO}/resolve/{REV}/{name}", os.path.join(src, name),
              digest)
    licence = fetch(APACHE, os.path.join(args.work_dir, "LICENSE-2.0.txt"), APACHE_SHA256)

    det = Owlv2ForObjectDetection.from_pretrained(src).eval()
    processor = Owlv2Processor.from_pretrained(src)
    tok = processor.tokenizer([p for p, _ in PROMPTS], padding="max_length", return_tensors="pt")
    with torch.no_grad():
        queries = det.owlv2.get_text_features(input_ids=tok["input_ids"],
                                              attention_mask=tok["attention_mask"])
    model = PackageOwl(det, queries).eval()

    stage = os.path.join(args.work_dir, "owlv2_out")
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    onnx_path = os.path.join(stage, f"{NAME}.onnx")
    dummy = torch.zeros(1, 3, SIZE, SIZE)
    torch.onnx.export(model, (dummy,), onnx_path, input_names=["pixel_values"],
                      output_names=["logits", "boxes"], opset_version=OPSET, dynamo=False,
                      do_constant_folding=True)
    strip_stack_traces(onnx_path)
    meta = {"prompts": [{"text": p, "role": r} for p, r in PROMPTS], "size": SIZE,
            "pad": 0.5, "mean": MEAN, "std": STD, "boxes": "cx, cy, w, h on 0..1 of the padded "
            "square", "source": f"{REPO}@{REV}"}
    m = onnx.load(onnx_path)
    del m.metadata_props[:]
    m.metadata_props.add(key="diykey", value=json.dumps(meta))
    onnx.save(m, onnx_path)
    onnx.checker.check_model(onnx_path, full_check=True)

    if not check(det, processor, onnx_path):
        sys.exit("export does not match OWLv2 in torch; nothing written")

    manifest = {
        "model": "OWLv2 B/16 ensemble: image tower, class and box heads, fixed prompts",
        "weights": {"repo": REPO, "revision": REV, "sha256": FILES["model.safetensors"],
                    "licence": "Apache-2.0"},
        "versions": {p: importlib.metadata.version(p)
                     for p in ("torch", "transformers", "onnx", "onnxruntime")},
        "opset": OPSET,
        "input": {"name": "pixel_values", "shape": [1, 3, SIZE, SIZE], "dtype": "float32",
                  "mode": "RGB", "prep": "pad bottom/right to a square with 0.5, resize, "
                  "normalise", "mean": MEAN, "std": STD},
        "outputs": {"logits": [1, (SIZE // 16) ** 2, len(PROMPTS)],
                    "boxes": [1, (SIZE // 16) ** 2, 4]},
        "prompts": meta["prompts"],
        "checked": {"runtime": "onnxruntime CPU", "max_logit_diff": MAX_LOGIT_DIFF,
                    "max_box_diff": MAX_BOX_DIFF},
        "files": {f"{NAME}.onnx": {"bytes": os.path.getsize(onnx_path),
                                   "sha256": sha256(onnx_path)}},
    }
    with open(os.path.join(stage, f"{NAME}.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")
    with open(licence, encoding="utf-8") as f:
        apache = f.read()
    with open(os.path.join(stage, "OWLV2-LICENSE"), "w", encoding="utf-8", newline="") as f:
        f.write(LICENSE_HEAD + apache)

    os.makedirs(args.out_dir, exist_ok=True)
    for name in (f"{NAME}.onnx", f"{NAME}.json", "OWLV2-LICENSE"):
        shutil.move(os.path.join(stage, name), os.path.join(args.out_dir, name))
    print(f"wrote {NAME}.onnx ({os.path.getsize(os.path.join(args.out_dir, NAME + '.onnx')) // 2**20}"
          f" MB), {NAME}.json and OWLV2-LICENSE to {args.out_dir}")


if __name__ == "__main__":
    main()
