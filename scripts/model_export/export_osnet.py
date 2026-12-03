# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build osnet_ain_x1_0_msmt17.onnx, the person re-ID model diy-key loads from DIYKEY_REID_MODEL,
so re-ID runs on onnxruntime (or OpenVINO) without torch.

The network is OSNet-AIN x1.0 as diykey/stage3_wss/reid_model.py builds it (_build(), a
re-implementation of torchreid's, MIT), with the MSMT17 weights from Hugging Face
kaiyangzhou/osnet (MIT), pinned to a revision and their sha256 and loaded the way
reid_model._load does. torch's dynamo exporter writes it at opset 20: input images
[N, 3, 256, 128] (RGB, ImageNet mean/std, N dynamic), output reid [N, 512], the raw vector
diy-key sends (not unit length). The stack traces torch.onnx records in the file (the builder's
absolute paths) are removed, so the file is the same wherever it is built.

Nothing is written to <out-dir> unless onnxruntime on the CPU matches torch fp32 on three people
cropped from rknn_convert/bus.jpg and five seeded random crops, preprocessed like
reid_model.embed_raw, run one at a time and as one batch of 8:
  - cosine >= MIN_COS and L2 difference <= MAX_L2 for every crop;
  - the three bus people (three different people) keep the order of their pairwise
    similarities, so the least similar pair stays the least similar.

  python export_osnet.py <work-dir> <out-dir>

Writes osnet_ain_x1_0_msmt17.onnx (~9.5 MB), osnet_ain_x1_0_msmt17.json (source, versions,
preprocessing, input/output, sha256) and OSNET-LICENSE, the MIT notice of torchreid
(github.com/KaiyangZhou/deep-person-reid at f8cd150), whose author published the weights.
Needs the packages in requirements.txt beside this script (see README.md) and a 17 MB
download; run it from a checkout.
"""
import argparse
import importlib.metadata
import itertools
import json
import os
import shutil
import sys

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

from _common import fetch, sha256, strip_stack_traces

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "diykey", "stage3_wss"))
import reid_model  # noqa: E402

HF_REV = "a5c5cc037c24235cda3b21085b93ad77c9616224"
CKPT_NAME = ("osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_"
             "flip_jitter.pth")
CKPT = f"https://huggingface.co/kaiyangzhou/osnet/resolve/{HF_REV}/{CKPT_NAME}"
CKPT_SHA256 = "8a07e8da38946f7cee37f4561617bf8b6d2fe8f3a4027852893ea092e46d919f"
NAME = "osnet_ain_x1_0_msmt17"
OPSET = 20
DIM = 512
MIN_COS = 0.99999
MAX_L2 = 0.01
BUS = os.path.join(ROOT, "rknn_convert", "bus.jpg")
# (x1, y1, x2, y2) in bus.jpg: diy-key's COCO detector's person boxes.
PEOPLE = {
    "man in cream coat": (108, 234, 222, 537),
    "man in black coat": (211, 239, 285, 509),
    "person at right edge": (476, 233, 560, 517),
}
RANDOM_SIZES = [(300, 120), (180, 64), (400, 200), (256, 128), (90, 40)]
OSNET_LICENSE = """MIT License

Copyright (c) 2018 Kaiyang Zhou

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
THREADS = min(8, os.cpu_count() or 1)  # torch and onnxruntime otherwise take every core


def load_model(path):
    """reid_model._load's steps, on the CPU."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v
             for k, v in ckpt.get("state_dict", ckpt).items()
             if not k.removeprefix("module.").startswith("classifier")}
    model = reid_model._build()
    model.load_state_dict(state, strict=True)
    return model.eval()


def prep(img_bgr):
    """reid_model.embed_raw's preprocessing, as a [1, 3, 256, 128] float32 batch."""
    rgb = cv2.cvtColor(cv2.resize(img_bgr, reid_model._SIZE, interpolation=cv2.INTER_LINEAR),
                       cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0 - reid_model._MEAN) / reid_model._STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def crops():
    photo = cv2.imread(BUS)
    if photo is None:
        sys.exit(f"cannot read {BUS}")
    out = {name: photo[y0:y1, x0:x1] for name, (x0, y0, x1, y1) in PEOPLE.items()}
    rng = np.random.default_rng(0)
    for h, w in RANDOM_SIZES:
        out[f"random {h}x{w}"] = rng.integers(0, 256, (h, w, 3), np.uint8)
    return out


def unit(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def pair_order(v):
    """The bus people's pairs, most similar first."""
    n = unit(v[:len(PEOPLE)])
    pairs = list(itertools.combinations(range(len(PEOPLE)), 2))
    return sorted(pairs, key=lambda p: -float(n[p[0]] @ n[p[1]])), n


def check(model, onnx_path, names, x):
    """True if onnxruntime on onnx_path matches torch on x; prints what it found."""
    with torch.no_grad():
        want = np.concatenate([model(torch.from_numpy(x[i:i + 1])).numpy()
                               for i in range(len(x))])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = THREADS
    sess = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
    inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
    print(f"input {inp.name} {inp.shape}, output {out.name} {out.shape}")
    ok = (inp.name == "images" and out.name == "reid" and isinstance(inp.shape[0], str)
          and inp.shape[1:] == [3, reid_model._SIZE[1], reid_model._SIZE[0]]
          and out.shape[1:] == [DIM])
    runs = {"batch 1": np.concatenate([sess.run(None, {"images": x[i:i + 1]})[0]
                                       for i in range(len(x))]),
            f"batch {len(x)}": sess.run(None, {"images": x})[0]}
    for label, have in runs.items():
        if have.shape != want.shape:
            print(f"{label}: output {have.shape}, torch {want.shape}")
            ok = False
            continue
        cos = (unit(have) * unit(want)).sum(1)
        l2 = np.linalg.norm(have - want, axis=1)
        worst = int(cos.argmin())
        print(f"{label}: cosine against torch min {cos.min():.8f} ({names[worst]}), "
              f"L2 difference max {l2.max():.2e}, norms {np.linalg.norm(have, axis=1).min():.1f}"
              f"-{np.linalg.norm(have, axis=1).max():.1f}")
        ok = ok and bool(cos.min() >= MIN_COS) and bool(l2.max() <= MAX_L2)
        order_ref, n_ref = pair_order(want)
        order, _ = pair_order(have)
        sims = [float(n_ref[i] @ n_ref[j]) for i, j in order_ref]
        print(f"{label}: bus people's pairs by similarity "
              f"{'unchanged' if order == order_ref else 'CHANGED'} (torch: "
              + ", ".join(f"{names[i]} / {names[j]} {s:.3f}" for (i, j), s in zip(order_ref, sims))
              + ")")
        ok = ok and order == order_ref
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("work_dir", help="for the checkpoint (reused on a rerun) and the export")
    ap.add_argument("out_dir")
    args = ap.parse_args()

    torch.set_num_threads(THREADS)
    os.makedirs(args.work_dir, exist_ok=True)
    ckpt = fetch(CKPT, os.path.join(args.work_dir, CKPT_NAME), CKPT_SHA256)
    model = load_model(ckpt)

    images = crops()
    names = list(images)
    x = np.concatenate([prep(img) for img in images.values()])

    stage = os.path.join(args.work_dir, "osnet_out")
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    onnx_path = os.path.join(stage, f"{NAME}.onnx")
    batch = torch.export.Dim("batch", min=1, max=64)
    torch.onnx.export(model, (torch.from_numpy(x[:2]),), onnx_path, input_names=["images"],
                      output_names=["reid"], dynamic_shapes={"x": {0: batch}},
                      opset_version=OPSET, dynamo=True, external_data=False)
    strip_stack_traces(onnx_path)
    onnx.checker.check_model(onnx_path, full_check=True)
    opsets = {o.domain or "ai.onnx": o.version for o in onnx.load(onnx_path).opset_import}
    print(f"opsets {opsets}")
    if opsets.get("ai.onnx") != OPSET:
        sys.exit(f"exported opset {opsets}, wanted {OPSET}; nothing written")

    if not check(model, onnx_path, names, x):
        sys.exit("export does not match OSNet in torch; nothing written")

    manifest = {
        "model": "OSNet-AIN x1.0 (torchreid), MSMT17 weights",
        "architecture": "diykey/stage3_wss/reid_model.py _build()",
        "weights": {"url": CKPT, "sha256": CKPT_SHA256, "bytes": os.path.getsize(ckpt),
                    "licence": "MIT"},
        "versions": {p: importlib.metadata.version(p)
                     for p in ("torch", "onnx", "onnxscript", "onnxruntime")},
        "opset": OPSET,
        "input": {"name": "images", "shape": ["batch", 3, reid_model._SIZE[1],
                                              reid_model._SIZE[0]],
                  "dtype": "float32", "mode": "RGB", "resize": "bilinear, no crop",
                  "scale": 1 / 255, "mean": reid_model._MEAN.tolist(),
                  "std": reid_model._STD.tolist()},
        "output": {"name": "reid", "shape": ["batch", DIM], "dtype": "float32",
                   "normalized": False},
        "checked": {"runtime": "onnxruntime CPU", "min_cos": MIN_COS, "max_l2": MAX_L2},
        "files": {f"{NAME}.onnx": {"bytes": os.path.getsize(onnx_path),
                                   "sha256": sha256(onnx_path)}},
    }
    with open(os.path.join(stage, f"{NAME}.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")

    with open(os.path.join(stage, "OSNET-LICENSE"), "w", encoding="utf-8", newline="") as f:
        f.write(OSNET_LICENSE)

    os.makedirs(args.out_dir, exist_ok=True)
    for name in (f"{NAME}.onnx", f"{NAME}.json", "OSNET-LICENSE"):
        shutil.move(os.path.join(stage, name), os.path.join(args.out_dir, name))
    print(f"wrote {NAME}.onnx, {NAME}.json and OSNET-LICENSE to {args.out_dir}")


if __name__ == "__main__":
    main()
