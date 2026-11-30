# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build gfpgan_1.4.onnx, the face restorer diy-key loads from DIYKEY_FACE_ENHANCE_MODEL
(Protect's Faces-page Enhance, ucp4 enhanceImage; diykey/stage3_wss/face_enhance.py).

GFPGAN (TencentARC/GFPGAN, Apache-2.0) publishes PyTorch weights only; the ONNX copies passed
around come without a recipe. v1.4 is the "clean" architecture (GFPGANv1Clean: a StyleGAN2
decoder without NVIDIA's compiled CUDA ops), built with the arguments GFPGANer uses for
arch='clean' (gfpgan/utils.py). Only the two clean arch files are imported from the checkout at
tag v1.3.8. basicsr, which they import from, is replaced by the two names they use: a registry
decorator, and a weight initialiser whose values the strict checkpoint load overwrites.

GFPGANer draws fresh StyleGAN2 noise for every face. The export uses the per-layer noise stored
in the checkpoint instead (randomize_noise=False), so a face always gives the same result.
Contract (what face_enhance.py feeds it): input 1x3x512x512 float32 RGB in [-1, 1], output the
same shape and range.

torch.onnx records each node's Python stack trace in the file, with the absolute paths of the
work folder and site-packages and this script's line numbers. They are removed, so the file does
not carry the builder's paths and its sha256 does not depend on where it was built.

Nothing is written to <out-dir> unless:
  - onnxruntime on the CPU matches torch on GFPGAN's own aligned demo faces
    (inputs/cropped_faces): largest difference at most MAX_DIFF and PSNR of the 8-bit images
    at least MIN_PSNR (at most 6.7e-6 and at least 93 dB on 2026-11-30);
  - every weight demodulation in the graph still adds StyleGAN2's eps (1e-8), and the graph
    has no random op.
Two runs on 2026-11-30, with work folders at different paths, gave byte-identical files.

  python export_gfpgan.py <work-dir> <out-dir>

Writes gfpgan_1.4.onnx (~342 MB) and GFPGAN-LICENSE. Needs git and the packages in
requirements.txt beside this script (see README.md).
"""
import argparse
import glob
import importlib.util
import math
import os
import shutil
import sys
import types

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import numpy_helper

from _common import checkout, fetch

REPO = "https://github.com/TencentARC/GFPGAN.git"
REF = "2eac2033893ca7f427f4035d80fe95b92649ac56"  # tag v1.3.8
WEIGHTS = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"
WEIGHTS_SHA256 = "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad"
SIZE = 512
MAX_DIFF = 1e-4  # largest |onnx - torch| on the [-1, 1] output
MIN_PSNR = 80.0  # dB, after face_enhance's rounding to 8 bits


def _stub_basicsr():
    reg = types.SimpleNamespace(register=lambda *a, **k: (lambda obj: obj))
    mods = {"basicsr": None, "basicsr.utils": None, "basicsr.archs": None,
            "basicsr.utils.registry": {"ARCH_REGISTRY": reg},
            "basicsr.archs.arch_util": {"default_init_weights": lambda *a, **k: None}}
    for name, attrs in mods.items():
        m = types.ModuleType(name)
        for k, v in (attrs or {}).items():
            setattr(m, k, v)
        sys.modules[name] = m


def _load_archs(src):
    """The two clean arch modules, without gfpgan/__init__.py (which imports basicsr)."""
    _stub_basicsr()
    pkg = types.ModuleType("gfpgan_archs")
    pkg.__path__ = [os.path.join(src, "gfpgan", "archs")]
    sys.modules["gfpgan_archs"] = pkg
    for name in ("stylegan2_clean_arch", "gfpganv1_clean_arch"):
        spec = importlib.util.spec_from_file_location(
            f"gfpgan_archs.{name}", os.path.join(src, "gfpgan", "archs", f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return (sys.modules["gfpgan_archs.gfpganv1_clean_arch"],
            sys.modules["gfpgan_archs.stylegan2_clean_arch"])


class Restorer(torch.nn.Module):
    """GFPGANv1Clean with one input, one output and the checkpoint's noise."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x, return_rgb=False, randomize_noise=False)[0]


def build_torch(src, weights):
    """The torch model and the eps of each of its weight demodulations."""
    gfpgan, stylegan2 = _load_archs(src)
    net = gfpgan.GFPGANv1Clean(out_size=SIZE, num_style_feat=512, channel_multiplier=2,
                               decoder_load_path=None, fix_decoder=False, num_mlp=8,
                               input_is_latent=True, different_w=True, narrow=1, sft_half=True)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(state["params_ema" if "params_ema" in state else "params"], strict=True)
    eps = [m.eps for m in net.modules()
           if isinstance(m, stylegan2.ModulatedConv2d) and m.demodulate]
    return Restorer(net).eval(), eps


def face_tensor(path):
    img = cv2.resize(cv2.imread(path), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def to_8bit(out):
    return ((np.clip(out, -1.0, 1.0) + 1.0) * 127.5).round()


def matches_torch(model_path, model, faces):
    """True if onnxruntime's output on each face is within MAX_DIFF and MIN_PSNR of torch's."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = torch.get_num_threads()  # onnxruntime ignores OMP_NUM_THREADS
    sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
    print(f"input {inp.name} {inp.shape}, output {out.name} {out.shape}")
    ok = inp.shape == [1, 3, SIZE, SIZE] and out.shape == [1, 3, SIZE, SIZE]
    for path in faces:
        x = face_tensor(path)
        with torch.no_grad():
            ref = model(torch.from_numpy(x)).numpy()
        got = sess.run(None, {inp.name: x})[0]
        diff = float(np.abs(got - ref).max())
        mse = float(((to_8bit(got) - to_8bit(ref)) ** 2).mean())
        psnr = math.inf if mse == 0 else 10 * math.log10(255 ** 2 / mse)
        print(f"{os.path.basename(path)}: max |onnx - torch| {diff:.2e}, PSNR {psnr:.1f} dB")
        ok = ok and bool(np.isfinite(got).all()) and diff <= MAX_DIFF and psnr >= MIN_PSNR
    return ok and bool(faces)


def strip_stack_traces(model_path):
    m = onnx.load(model_path)
    for n in m.graph.node:
        keep = [p for p in n.metadata_props if p.key != "pkg.torch.onnx.stack_trace"]
        del n.metadata_props[:]
        n.metadata_props.extend(keep)
    onnx.save(m, model_path)


def _constants(graph):
    consts = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    for n in graph.node:
        if n.op_type == "Constant" and n.attribute and n.attribute[0].name == "value":
            consts[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
    return consts


def keeps_demod_eps(model_path, eps):
    """True if the graph has one ReduceSum per weight demodulation, each followed by an Add of
    that demodulation's eps, and no random op."""
    g = onnx.load(model_path).graph
    consts = _constants(g)
    sums = {n.output[0] for n in g.node if n.op_type == "ReduceSum"}
    added = []
    for n in g.node:
        if n.op_type == "Add" and len(sums.intersection(n.input)) == 1:
            other = [consts.get(i) for i in n.input if i not in sums]
            if len(other) == 1 and other[0] is not None and other[0].size == 1:
                added.append(other[0].item())
    kept = sorted(np.float32(a) for a in added) == sorted(np.float32(e) for e in eps)
    random = sorted({n.op_type for n in g.node if n.op_type.startswith("Random")})
    print(f"{len(eps)} weight demodulations, {len(sums)} ReduceSum, {len(added)} followed by "
          f"an Add of {sorted(set(added)) or 'nothing'}; random ops: {', '.join(random) or 'none'}")
    return len(sums) == len(eps) and kept and not random


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("work_dir", help="for the GFPGAN checkout and weights (reused on a rerun)")
    ap.add_argument("out_dir")
    args = ap.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)
    src = checkout(REPO, REF, os.path.join(args.work_dir, "GFPGAN"))
    weights = fetch(WEIGHTS, os.path.join(args.work_dir, "GFPGANv1.4.pth"), WEIGHTS_SHA256)

    torch.manual_seed(0)
    model, eps = build_torch(src, weights)
    built = os.path.join(args.work_dir, "gfpgan_1.4.onnx")
    # optimize=False: onnxscript's optimiser drops the demodulation eps, and OpenVINO's GPU
    # plugin then returns NaN for the whole image (keeps_demod_eps refuses that graph).
    torch.onnx.export(model, (torch.zeros(1, 3, SIZE, SIZE),), built, input_names=["input"],
                      output_names=["output"], opset_version=18, dynamo=True,
                      external_data=False, optimize=False)
    strip_stack_traces(built)
    faces = sorted(glob.glob(os.path.join(src, "inputs", "cropped_faces", "*.png")))
    if not matches_torch(built, model, faces) or not keeps_demod_eps(built, eps):
        os.remove(built)
        sys.exit("export does not match the original model; nothing written")

    os.makedirs(args.out_dir, exist_ok=True)
    dest = os.path.join(args.out_dir, "gfpgan_1.4.onnx")
    shutil.move(built, dest)
    shutil.copyfile(os.path.join(src, "LICENSE"), os.path.join(args.out_dir, "GFPGAN-LICENSE"))
    print(f"wrote {dest} ({os.path.getsize(dest) // 2**20} MB) and GFPGAN-LICENSE")


if __name__ == "__main__":
    main()
