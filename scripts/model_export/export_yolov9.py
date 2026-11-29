# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build yolov9-s-320.onnx, the COCO detector diy-key loads from DIYKEY_RAM_MODEL (RAM tags,
Second Stage Verification, retroactive processing).

YOLOv9 (WongKinYiu/yolov9, GPL-3.0) publishes PyTorch weights only. This is Frigate's
documented export (docs.frigate.video, object detectors, YOLOv9): the repository's own
export.py at 320 px with a simplified ONNX graph, with the commit and the weights pinned. Before
the file is written to <out-dir> it is checked against what ram_tagger.RamTagger reads: one
square input, output [1, 84, N] (box centre/size, then 80 COCO class scores), the 80 class
names in the ONNX metadata (without them every label is a number and no tag matches
Protect's), and the horses found in yolov9's own data/images/horses.jpg with RamTagger's
letterbox. Two builds and the copy run live with diy-key since 2026-11-28 are byte-identical.

  python export_yolov9.py <work-dir> <out-dir> [--img-size 320]

Needs git and the packages in requirements.txt beside this script (see README.md).
"""
import argparse
import ast
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import onnxruntime as ort

from _common import checkout, fetch

REPO = "https://github.com/WongKinYiu/yolov9.git"
REF = "5b1ea9a8b3f0ffe4fe0e203ec6232d788bb3fcff"
WEIGHTS = "https://github.com/WongKinYiu/yolov9/releases/download/v0.1/yolov9-s-converted.pt"
WEIGHTS_SHA256 = "09bf9ca4adef37944f4406455b5b81b451c1e67307916e4702da68cda4d3e46d"
HORSE = 17  # COCO class index

# torch >= 2.6 loads checkpoints with weights_only=True, which refuses this one (it pickles the
# model classes): load it the old way, as Frigate's recipe does.
LOAD_OLD = "ckpt = torch.load(attempt_download(w), map_location='cpu')"
LOAD_NEW = "ckpt = torch.load(attempt_download(w), map_location='cpu', weights_only=False)"


def check(model_path, image_path):
    """True if model_path is a detector RamTagger can use; prints what it found."""
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
    size = int(inp.shape[2])
    names = ast.literal_eval(sess.get_modelmeta().custom_metadata_map.get("names", "{}"))
    print(f"input {inp.shape}, output {out.shape}, {len(names)} class names")
    ok = (len(inp.shape) == 4 and inp.shape[2] == inp.shape[3]
          and out.shape[:2] == [1, 84] and len(names) == 80
          and names.get(0) == "person" and names.get(HORSE) == "horse")

    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = round(h * scale), round(w * scale)
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
    x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255
    scores = sess.run(None, {inp.name: x})[0][0].T[:, 4:]
    best = float(scores[:, HORSE].max())
    print(f"best horse score on {os.path.basename(image_path)}: {best:.2f}")
    return ok and best >= 0.5 and int(scores.max(0).argmax()) == HORSE


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("work_dir", help="for the yolov9 checkout and weights (reused on a rerun)")
    ap.add_argument("out_dir")
    ap.add_argument("--img-size", type=int, default=320)
    args = ap.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    src = checkout(REPO, REF, os.path.join(args.work_dir, "yolov9"))
    fetch(WEIGHTS, os.path.join(src, "yolov9-s.pt"), WEIGHTS_SHA256)

    exp = os.path.join(src, "models", "experimental.py")
    text = open(exp, encoding="utf-8").read()
    if LOAD_NEW not in text:
        if LOAD_OLD not in text:
            sys.exit(f"{exp}: checkpoint loading line not found")
        with open(exp, "w", encoding="utf-8") as f:
            f.write(text.replace(LOAD_OLD, LOAD_NEW))

    # export.py pip-installs whatever it finds missing unless told not to: fail instead, so
    # only the pinned requirements.txt is ever used. It asks for opset 12; current torch
    # exports opset 18 and logs a RuntimeError ("No Adapter ...") when it cannot convert down,
    # then keeps opset 18, which onnxruntime runs (the check below).
    subprocess.run([sys.executable, "export.py", "--weights", "yolov9-s.pt",
                    "--imgsz", str(args.img_size), "--simplify", "--include", "onnx"],
                   cwd=src, check=True, env={**os.environ, "YOLOv5_AUTOINSTALL": "false"})
    built = os.path.join(src, "yolov9-s.onnx")
    if not check(built, os.path.join(src, "data", "images", "horses.jpg")):
        sys.exit("not a usable COCO detector for diy-key; nothing written")
    dest = os.path.join(args.out_dir, f"yolov9-s-{args.img_size}.onnx")
    shutil.move(built, dest)
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
