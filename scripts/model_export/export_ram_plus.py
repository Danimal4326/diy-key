# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build ram_plus.onnx and its tag list and thresholds, the RAM++ model diy-key loads from
DIYKEY_RAM_PLUS_MODEL (diykey/stage3_wss/ram_tagger.py, RamPlus).

RAM++ (Recognize Anything Plus, xinyu1205/recognize-anything, Apache-2.0) is published as a
PyTorch checkpoint only, and its generate_tag mixes the network with Python-side
post-processing. RamPlus wants just the network: image [1, 3, 384, 384] (RGB,
ImageNet-normalised) -> sigmoid probabilities [1, 4585], one per line of ram_plus_tags.txt,
which it compares with ram_plus_thresholds.txt itself. Probs below is generate_tag up to that
sigmoid, for batch 1. The code is pinned to 7cb804a and the checkpoint to a Hugging Face
revision and its sha256.

Nothing is written to <out-dir> unless the export matches the original:
  - ONNX against torch on a random input: largest difference under MAX_DIFF
    (1.67e-6 on 2026-11-28);
  - the tags from ONNX + thresholds against the upstream inference_ram on each demo image of
    the checkout: identical sets. The same check on a real camera frame (2026-11-28) gave the
    same 21 tags.
The output is byte-identical to the copy run live with diy-key since 2026-11-28.

  python export_ram_plus.py <work-dir> <out-dir>

Writes ram_plus.onnx (~1.85 GB), ram_plus_tags.txt and ram_plus_thresholds.txt; keep them in one
folder. Needs git, the packages in requirements.txt beside this script (see README.md), about
3 GB of downloads and several GB of RAM.
"""
import argparse
import glob
import os
import shutil
import sys

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image

from _common import checkout, fetch

REPO = "https://github.com/xinyu1205/recognize-anything.git"
REF = "7cb804a8609e9f4b1a50b7f31436d2df40bb9481"
HF_REV = "84d4aee3a0265c4e0df1f714f0572011d1bf2ec3"
CKPT = ("https://huggingface.co/xinyu1205/recognize-anything-plus-model/resolve/"
        f"{HF_REV}/ram_plus_swin_large_14m.pth")
CKPT_SHA256 = "497c178836ba66698ca226c7895317e6e800034be986452dbd2593298d50e87d"
SIZE = 384
MAX_DIFF = 1e-4


class Probs(torch.nn.Module):
    """RAM_plus.generate_tag up to the sigmoid, batch 1, without its Python loops."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, image):
        m = self.m
        image_embeds = m.image_proj(m.visual_encoder(image))
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long)
        cls = image_embeds[:, 0, :]
        cls = cls / cls.norm(dim=-1, keepdim=True)
        des = int(m.label_embed.shape[0] / m.num_class)
        logits_per_image = (m.reweight_scale.exp() * cls @ m.label_embed.t()).view(1, -1, des)
        w = F.softmax(logits_per_image, dim=2)                          # [1, C, des]
        label_embed = m.label_embed.view(m.num_class, des, -1)          # [C, des, 512]
        reweight = torch.einsum("bcd,cde->bce", w, label_embed)         # [1, C, 512]
        label = F.relu(m.wordvec_proj(reweight))
        tagging = m.tagging_head(encoder_embeds=label, encoder_hidden_states=image_embeds,
                                 encoder_attention_mask=image_atts, return_dict=False,
                                 mode="tagging")
        return torch.sigmoid(m.fc(tagging[0]).squeeze(-1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("work_dir", help="for the recognize-anything checkout and the checkpoint "
                                     "(reused on a rerun)")
    ap.add_argument("out_dir")
    args = ap.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)
    src = checkout(REPO, REF, os.path.join(args.work_dir, "recognize-anything"))
    ckpt = fetch(CKPT, os.path.join(args.work_dir, "ram_plus_swin_large_14m.pth"), CKPT_SHA256)
    sys.path.insert(0, src)
    from ram import get_transform, inference_ram
    from ram.models import ram_plus

    stage = os.path.join(args.work_dir, "ram_plus_out")
    os.makedirs(stage, exist_ok=True)
    data = os.path.join(src, "ram", "data")
    files = {"ram_plus_tags.txt": os.path.join(data, "ram_tag_list.txt"),
             "ram_plus_thresholds.txt": os.path.join(data, "ram_tag_list_threshold.txt")}
    for name, path in files.items():
        shutil.copyfile(path, os.path.join(stage, name))
    onnx_path = os.path.join(stage, "ram_plus.onnx")

    model = ram_plus(pretrained=ckpt, image_size=SIZE, vit="swin_l").eval()
    wrap = Probs(model).eval()
    x = torch.randn(1, 3, SIZE, SIZE)
    with torch.no_grad():
        ref = wrap(x).numpy()
    torch.onnx.export(wrap, x, onnx_path, input_names=["image"], output_names=["probs"],
                      opset_version=17, do_constant_folding=True, dynamo=False)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    got = sess.run(None, {"image": x.numpy()})[0]
    diff = float(np.abs(got - ref).max())
    print(f"shape {got.shape}, largest difference against torch {diff:.2e}")
    ok = diff < MAX_DIFF

    names = open(files["ram_plus_tags.txt"], encoding="utf-8").read().splitlines()
    thr = np.array([float(v) for v in
                    open(files["ram_plus_thresholds.txt"], encoding="utf-8").read().split()])
    if not (len(names) == len(thr) == got.shape[1]):
        print(f"{len(names)} tags, {len(thr)} thresholds, {got.shape[1]} outputs")
        ok = False
    tf = get_transform(image_size=SIZE)
    demos = sorted(glob.glob(os.path.join(src, "images", "demo", "*.jpg")))
    if not demos:
        print("no demo images found")
        ok = False
    for path in demos:
        img = tf(Image.open(path).convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            want = {t.strip() for t in inference_ram(img, model)[0].split("|") if t.strip()}
        probs = sess.run(None, {"image": img.numpy()})[0][0]
        have = {names[i] for i in np.where(probs > thr)[0]}
        same = want == have
        ok = ok and same
        print(f"{os.path.basename(path)}: {len(want)} tags, "
              f"{'identical' if same else 'DIFFERENT: ' + str(sorted(want ^ have))}")
    if not ok:
        sys.exit("export does not match the original model; nothing written")

    os.makedirs(args.out_dir, exist_ok=True)
    for name in ("ram_plus.onnx", *files):
        shutil.move(os.path.join(stage, name), os.path.join(args.out_dir, name))
    print(f"wrote ram_plus.onnx ({os.path.getsize(os.path.join(args.out_dir, 'ram_plus.onnx')) // 2**20} MB), "
          f"ram_plus_tags.txt and ram_plus_thresholds.txt to {args.out_dir}")


if __name__ == "__main__":
    main()
