<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Model export

None of the models below is published in the form diy-key loads, and model files are never
committed here. These scripts build them from the original projects' published code and
weights: each one pins the source (a git commit, a package version, or this repository's own
code), downloads the weights and checks their sha256, exports, and checks the result before
writing anything. Use the output on Linux, macOS or the Orange Pi.

| Script | Output | Setting | Licence |
|---|---|---|---|
| `export_yolov9.py` | `yolov9-s-320.onnx` (~28 MB): COCO detector for RAM tags, Second Stage Verification, retroactive processing | `DIYKEY_RAM_MODEL` | GPL-3.0 (WongKinYiu/yolov9) |
| `export_ram_plus.py` | `ram_plus.onnx` (~1.85 GB) + `ram_plus_tags.txt` + `ram_plus_thresholds.txt`: optional RAM++ tags (clothing, gender, vehicle body...) | `DIYKEY_RAM_PLUS_MODEL` | Apache-2.0 (xinyu1205/recognize-anything) |
| `export_clip.py` | `clip-vit-l-14-{image,text}.{xml,bin}` (OpenVINO IR, ~860 MB) + `bpe_simple_vocab_16e6.txt.gz` + `manifest.json` + `CLIP-LICENSE` + `OPEN_CLIP-LICENSE`: CLIP ViT-L/14 for Find Anything without torch | `DIYKEY_CLIP_MODEL` | MIT (mlfoundations/open_clip, OpenAI CLIP weights) |
| `export_osnet.py` | `osnet_ain_x1_0_msmt17.onnx` (~9.5 MB) + `osnet_ain_x1_0_msmt17.json` + `OSNET-LICENSE`: person re-ID (OSNet-AIN x1.0, MSMT17) without torch | `DIYKEY_REID_MODEL` | MIT (KaiyangZhou/deep-person-reid architecture, kaiyangzhou/osnet weights) |
| `export_gfpgan.py` | `gfpgan_1.3.onnx` (~342 MB) + `GFPGAN-LICENSE`: GFPGAN v1.3 face restoration for the Faces page's Enhance | `DIYKEY_FACE_ENHANCE_MODEL` | Apache-2.0 with third-party notices (TencentARC/GFPGAN) |
| `export_face.py` | `face_detection_yunet_2023mar.onnx`, `face_recognition_sface_2021dec.onnx` and `RetinaFace_mobile320.onnx` (~40 MB): the face pair, plus the Rockchip RetinaFace source for the NPU | `DIYKEY_FACE_MODELS` | MIT / Apache-2.0 (OpenCV Zoo; Rockchip rknn_model_zoo) |
| `export_owlv2.py` | `owlv2-package.onnx` (~343 MB) + `owlv2-package.json` + `OWLV2-LICENSE`: OWLv2 B/16 with fixed prompts, for package detection | `DIYKEY_PACKAGE_MODEL` | Apache-2.0 (google/owlv2-base-patch16-ensemble) |

## Setup

A separate venv from diy-key's (most of these pull in torch; `export_face.py` only downloads),
with Python 3.11 and git. The pins are tested on 3.11 only (on macOS, `brew install python@3.11`
next to diy-key's 3.14):

```bash
python3.11 -m venv ~/model-export-venv
. ~/model-export-venv/bin/activate
# Linux: the CPU build of torch first, or pip fetches the much larger CUDA build
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
pip install -r tools/model_export/requirements.txt
```

`export_clip.py` needs a venv of its own: open_clip needs timm 1.x, RAM++ needs timm 0.4.12.

```bash
python3.11 -m venv ~/clip-export-venv
. ~/clip-export-venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
pip install -r tools/model_export/requirements-clip.txt
```

## Run

```bash
python tools/model_export/export_yolov9.py ~/model-export-work ~/models
python tools/model_export/export_ram_plus.py ~/model-export-work ~/models/ram_plus
python tools/model_export/export_clip.py ~/model-export-work ~/models/clip   # its own venv
python tools/model_export/export_osnet.py ~/model-export-work ~/models
python tools/model_export/export_gfpgan.py ~/model-export-work ~/models/gfpgan
python tools/model_export/export_face.py ~/model-export-work ~/models/face
python tools/model_export/export_owlv2.py ~/model-export-work ~/models/package
```

The first argument is a work folder for the checkouts and weights (about 8 GB with RAM++, CLIP,
GFPGAN and OWLv2). A rerun reuses them; delete the folder when you are done. The second is where the
model files go.

## RKNN for the Rockchip NPU

The converter can also produce an int8 `.rknn` of the COCO detector or the RetinaFace face detector. Toolkit2 2.3.2 requires
torch 2.2 or older, while the exporters pin torch 2.15, so use a second venv. The arm64 wheel
runs on the board:

```bash
python3.11 -m venv ~/rknn-convert-venv
. ~/rknn-convert-venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.0
pip install -r tools/model_export/requirements-rknn.txt
```

Then run the converter with the target and that Python:

```bash
python tools/model_export/run_job.py --rknn-target rk3588 \
    --rknn-python ~/rknn-convert-venv/bin/python \
    --jobs /var/lib/diy-key/<instance>/convert-jobs \
    --library /var/lib/diy-key/<instance>/models
```

`DIYKEY_RKNN_TARGET` and `DIYKEY_RKNN_PYTHON` set the same two values.

The download and export steps are unchanged. After a detector export the job cuts the graph
before its last `Concat` (boxes and class scores need separate int8 scales), calibrates on 20
pinned COCO images, and adds `<model>.rknn`, `<model>.rknn.json` and `<model>.rknn.check.npz`
to the model folder. The last holds one image and the ONNX model's detections in it; the key
refuses an RKNN model that does not reproduce them. That check catches a broken model, not a
slightly weaker one. A face export runs the model zoo's RetinaFace recipe and adds
`RetinaFace_mobile320.rknn`; the key's NPU path loads it beside SFace. Other exporters are left
alone.

Measured on an RK3588 against the ONNX model on the 20 images: YOLOv9-s 320 found 139 of 156
detections and 10 others, at 22 ms an image instead of 286 ms on the CPU. A YOLOv8n 640 of your
own does better with `--algorithm normal` (188 of 209, 37 ms instead of 332 ms):

```bash
~/rknn-convert-venv/bin/python tools/model_export/rknn_convert.py <model-folder> \
    coco-detector rk3588 --algorithm normal
```

**YOLOv9-s** is Frigate's documented recipe: yolov9's own `export.py` at 320 px with a
simplified ONNX graph. `--img-size 640` gives the 640 px model. Its log shows a `RuntimeError`
("No Adapter ... for Shape"): torch could not convert the model down to the opset 12 that
`export.py` asks for and kept opset 18, which is fine. The output is checked against
what diy-key reads: input `[1, 3, 320, 320]`, output `[1, 84, 2100]`, the 80 COCO names in the
model's metadata, and the horses found in yolov9's sample image.

**RAM++** exports the network up to its sigmoid and copies the tag list and per-tag thresholds
beside it; keep the three files in one folder and point `DIYKEY_RAM_PLUS_MODEL` at
`ram_plus.onnx`. Nothing is written unless the ONNX model matches the original: largest
difference on a random input under 1e-4, and the same tags as upstream `inference_ram` on each
of the repository's demo images. Expect several GB of RAM and a few minutes of CPU.

**CLIP** is open_clip's `ViT-L-14-quickgelu` with the OpenAI weights, the model `clip_embed.py`
runs with torch. Each tower is exported to ONNX and converted to OpenVINO IR with fp16 weights
(608 MB image, 247 MB text), which OpenVINO's CPU plugin runs in f32. Both towers take a dynamic
batch and return the 768-d embedding before normalisation. `manifest.json` lists what a runtime
needs without open_clip: the preprocessing (224 px, bicubic resize of the short side, centre crop,
mean/std), the tokenizer settings (BPE vocabulary beside it, context 77, start/end tokens), the
input and output names, and the sha256 of each file. Nothing is written unless the IR, run on the
CPU through OpenVINO, matches open_clip in torch fp32 on six crops of `bus.jpg` and
ten fixed queries: cosine at least 0.9999 for every embedding, and the same best query for each
crop and best crop for each query. The script reads `bus.jpg` next to it,
so run it from a checkout. Its log shows a legacy-exporter `DeprecationWarning` and an
`aten::index` warning about negative indices; the index there is the end-of-text position, never
negative. Expect about 6 GB of RAM and a minute of CPU. Keep `CLIP-LICENSE` (OpenAI's MIT
notice, for the weights and the vocabulary) and `OPEN_CLIP-LICENSE` (open_clip's, copied from the
installed package) with the model.

**OSNet** is the person re-ID network as diy-key's own `diykey/ai/reid_model.py` builds
it (`_build()`), with the MSMT17 weights from Hugging Face `kaiyangzhou/osnet` at a pinned
revision, loaded the way `reid_model` loads them; run it from a checkout. torch's dynamo exporter
writes opset 20 (it needs `onnxscript`, already in the requirements): input `images [N, 3, 256,
128]` (RGB, ×1/255, ImageNet mean/std, any batch), output `reid [N, 512]`, the raw vector diy-key
sends, not unit length. The Python stack traces torch records in the file (local paths) are
removed, as for GFPGAN. `osnet_ain_x1_0_msmt17.json` beside it records the weights (URL,
sha256), the package versions, the preprocessing, the input and output, and the model's sha256.
Nothing is written unless onnxruntime on the CPU matches torch fp32 on three people cropped from
`bus.jpg` and five seeded random crops, one at a time and as a batch of 8: cosine at
least 0.99999 and L2 difference at most 0.01 for every crop, and the three people's pairwise
similarities in the same order. It uses at most 8 threads and takes a few seconds. Keep
`OSNET-LICENSE` (torchreid's MIT notice; its author published the weights) with the model.

**GFPGAN v1.3** is the "clean" architecture (no compiled CUDA ops) from the repository at tag
v1.3.8 with the `GFPGANv1.3.pth` release weights, exported to one ONNX file (opset 18):
input and output `[1, 3, 512, 512]`, RGB in [-1, 1]. Upstream draws new StyleGAN2 noise for
every face; the export uses the noise stored in the checkpoint, so a face always gives the same
result. Nothing is written unless onnxruntime matches torch on GFPGAN's four aligned demo faces
(largest difference at most 1e-4, PSNR of the 8-bit images at least 80 dB) and the graph still
adds the 1e-8 in each of StyleGAN2's 15 weight demodulations: onnxscript's graph optimiser drops
it, and OpenVINO's GPU plugin then returns NaN for the whole image. The Python stack traces
torch records in the file (local paths) are removed, so the output is the same wherever it is
built. Expect about 3 GB of RAM and under a minute of CPU, plus a 349 MB download.

diy-key runs it with onnxruntime on demand, once per face the Faces page's Enhance asks for, and
on the CPU outside macOS (under a second per face). Set `DIYKEY_FACE_ENHANCE=1` (advertises the feature) and
`DIYKEY_FACE_ENHANCE_MODEL` to the `.onnx` file; with Docker, put both files in the folder
mounted at `/models`. Keep `GFPGAN-LICENSE` with the model: `gfpgan_1.3.onnx` is GFPGAN's
weights converted to ONNX, with the checkpoint's noise fixed.

GFPGAN's code is Apache-2.0, but its weights were trained on
[FFHQ](https://github.com/NVlabs/ffhq-dataset), which NVIDIA licenses under CC BY-NC-SA 4.0
(non-commercial use only). Whether that licence carries over to the weights is unsettled. Using
the export is the builder's choice and meant for non-commercial use; the Docker image builds it
in only when asked (`DIYKEY_WITH_FACE_ENHANCE=1`), and an image built with it should not be
published.

**OWLv2** is Google's open-vocabulary detector (`google/owlv2-base-patch16-ensemble` on Hugging
Face, at a pinned revision, every file checked against its sha256), loaded with transformers.
diy-key always asks it the same questions ("a package", "a parcel", "a cardboard box", and the
look-alikes "a doormat", "a trash bin", "a flower pot"), so the script runs the text tower once
and stores those prompts' vectors in the graph: the file holds only the image tower and the box
and class heads, and a frame never pays for the prompts. Input `pixel_values [1, 3, 960, 960]`
(the frame padded to a square with grey 0.5 at the bottom/right, resized, CLIP mean/std); outputs
`logits [1, 3600, 6]` and `boxes [1, 3600, 4]` (cx, cy, w, h of the padded square). The prompts,
their roles and the preprocessing are in the model's metadata and in `owlv2-package.json`.
Nothing is written unless onnxruntime matches the full OWLv2 forward in torch (text tower
included) on `bus.jpg` and two random images: logits within 5e-3, boxes within
5e-4, and the same best box for every prompt. Its log shows a legacy-exporter
`DeprecationWarning` and `TracerWarning`s about shapes turned into constants; the input size is
fixed, so they are expected. Expect about 4 GB of RAM and half a minute of CPU, plus a 0.6 GB
download. To ask other questions, edit `PROMPTS` and export again. Keep `OWLV2-LICENSE` (the
Apache License 2.0 the weights are published under, with a note on where they come from) with
the model.

## Requirements

Python 3.11 on x86-64 Linux, with the CPU build of torch. Each script gives the same file every
time, wherever it is built, so its output can be checked against another build's sha256. Not
tried on macOS yet.
