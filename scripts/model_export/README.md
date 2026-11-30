<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Model export

None of the models below is published as the ONNX file diy-key loads, and model files are never
committed here. These scripts build them from the original projects' published code and
weights: each one pins the source (a git commit, or this repository's own code), downloads the
weights and checks their sha256, exports, and checks the result before writing anything. Use the output on Linux,
macOS or the Orange Pi.

| Script | Output | Setting | Licence |
|---|---|---|---|
| `export_yolov9.py` | `yolov9-s-320.onnx` (~28 MB): COCO detector for RAM tags, Second Stage Verification, retroactive processing | `DIYKEY_RAM_MODEL` | GPL-3.0 (WongKinYiu/yolov9) |
| `export_ram_plus.py` | `ram_plus.onnx` (~1.85 GB) + `ram_plus_tags.txt` + `ram_plus_thresholds.txt`: optional RAM++ tags (clothing, gender, vehicle body...) | `DIYKEY_RAM_PLUS_MODEL` | Apache-2.0 (xinyu1205/recognize-anything) |
| `export_osnet.py` | `osnet_ain_x1_0_msmt17.onnx` (~9.5 MB) + `osnet_ain_x1_0_msmt17.json`: person re-ID (OSNet-AIN x1.0, MSMT17) without torch | `DIYKEY_REID_MODEL` | MIT (KaiyangZhou/deep-person-reid architecture, kaiyangzhou/osnet weights) |

## Setup

A separate venv from diy-key's (these pull in torch), with Python 3.11 and git. The pins are
tested on 3.11 only (on macOS, `brew install python@3.11` next to diy-key's 3.14):

```bash
python3.11 -m venv ~/model-export-venv
. ~/model-export-venv/bin/activate
# Linux: the CPU build of torch first, or pip fetches the much larger CUDA build
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
pip install -r scripts/model_export/requirements.txt
```

## Run

```bash
python scripts/model_export/export_yolov9.py ~/model-export-work ~/models
python scripts/model_export/export_ram_plus.py ~/model-export-work ~/models/ram_plus
python scripts/model_export/export_osnet.py ~/model-export-work ~/models
```

The first argument is a work folder for the checkouts and weights (about 3 GB with RAM++). A
rerun reuses them; delete the folder when you are done. The second is where the model files go.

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

**OSNet** is the person re-ID network as diy-key's own `diykey/stage3_wss/reid_model.py` builds
it (`_build()`), with the MSMT17 weights from Hugging Face `kaiyangzhou/osnet` at a pinned
revision, loaded the way `reid_model` loads them; run it from a checkout. torch's dynamo exporter
writes opset 20 (it needs `onnxscript`, already in the requirements): input `images [N, 3, 256,
128]` (RGB, ×1/255, ImageNet mean/std, any batch), output `reid [N, 512]`, the raw vector diy-key
sends, not unit length. `osnet_ain_x1_0_msmt17.json` beside it records the weights (URL,
sha256), the package versions, the preprocessing, the input and output, and the model's sha256.
Nothing is written unless onnxruntime on the CPU matches torch fp32 on three people cropped from
`rknn_convert/bus.jpg` and five seeded random crops, one at a time and as a batch of 8: cosine at
least 0.99999 and L2 difference at most 0.01 for every crop, and the three people's pairwise
similarities in the same order. It uses at most 8 threads and takes a few seconds.

## Tested

Python 3.11, x86-64 Linux, CPU torch: the YOLOv9 and RAM++ outputs are byte-identical across
runs and to the copies run live with diy-key; the OSNet output is byte-identical across runs.
Not tested on macOS yet.
