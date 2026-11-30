<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Model export

None of the models below is published as an ONNX file with a known recipe, and model files
are never committed here. These scripts build them from the original projects' published code and
weights: each one checks out the source at a pinned commit, downloads the weights and checks
their sha256, exports, and checks the result before writing anything. Use the output on Linux,
macOS or the Orange Pi.

| Script | Output | Setting | Licence |
|---|---|---|---|
| `export_yolov9.py` | `yolov9-s-320.onnx` (~28 MB): COCO detector for RAM tags, Second Stage Verification, retroactive processing | `DIYKEY_RAM_MODEL` | GPL-3.0 (WongKinYiu/yolov9) |
| `export_ram_plus.py` | `ram_plus.onnx` (~1.85 GB) + `ram_plus_tags.txt` + `ram_plus_thresholds.txt`: optional RAM++ tags (clothing, gender, vehicle body...) | `DIYKEY_RAM_PLUS_MODEL` | Apache-2.0 (xinyu1205/recognize-anything) |
| `export_gfpgan.py` | `gfpgan_1.4.onnx` (~342 MB) + `GFPGAN-LICENSE`: GFPGAN v1.4 face restoration for the Faces page's Enhance | `DIYKEY_FACE_ENHANCE_MODEL` | Apache-2.0 with third-party notices (TencentARC/GFPGAN) |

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
python scripts/model_export/export_gfpgan.py ~/model-export-work ~/models/gfpgan
```

The first argument is a work folder for the checkouts and weights (about 3.5 GB with RAM++ and
GFPGAN). A rerun reuses them; delete the folder when you are done. The second is where the
model files go.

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

**GFPGAN v1.4** is the "clean" architecture (no compiled CUDA ops) from the repository at tag
v1.3.8 with the `GFPGANv1.4.pth` release weights, exported to one ONNX file (opset 18):
input and output `[1, 3, 512, 512]`, RGB in [-1, 1]. Upstream draws new StyleGAN2 noise for
every face; the export uses the noise stored in the checkpoint, so a face always gives the same
result. Nothing is written unless onnxruntime matches torch on GFPGAN's four aligned demo faces
(largest difference at most 1e-4, PSNR of the 8-bit images at least 80 dB) and the graph still
adds the 1e-8 in each of StyleGAN2's 15 weight demodulations: onnxscript's graph optimiser drops
it, and OpenVINO's GPU plugin then returns NaN for the whole image. The Python stack traces
torch records in the file (local paths) are removed, so the output is the same wherever it is
built. Expect about 3 GB of RAM and under a minute of CPU, plus a 349 MB download.

diy-key runs it with onnxruntime on demand, once per face the Faces page's Enhance asks for, and
on the CPU outside macOS (about 0.4 s per face with 8 threads on a Core Ultra 9 285K). Set `DIYKEY_FACE_ENHANCE=1` (advertises the feature) and
`DIYKEY_FACE_ENHANCE_MODEL` to the `.onnx` file; with Docker, put both files in the folder
mounted at `/models`. Keep `GFPGAN-LICENSE` with the model: `gfpgan_1.4.onnx` is GFPGAN's
weights converted to ONNX, with the checkpoint's noise fixed.

## Tested

Python 3.11, x86-64 Linux, CPU torch: the YOLOv9 and RAM++ outputs are byte-identical across
runs and to the copies run live with diy-key; the GFPGAN output is byte-identical across runs.
Not tested on macOS yet.
