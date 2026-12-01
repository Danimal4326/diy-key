<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Models

Every model diy-key runs is chosen by a setting. The Docker image builds or downloads the
recommended one and sets that setting for you. On a manual install (Linux, macOS), run the
script or download listed below and point the setting at the result. A model in the wrong
format is refused at load time, with a warning in the log, and that feature stays off.

| Feature | Setting | Recommended | Docker | Manual install |
|---|---|---|---|---|
| Tags, verification, retroactive processing | `DIYKEY_RAM_MODEL` | YOLOv9-s 320, ONNX | built in | `scripts/model_export/export_yolov9.py` |
| Extra tags (optional) | `DIYKEY_RAM_PLUS_MODEL` | RAM++ swin-L, ONNX | `DIYKEY_WITH_RAM_PLUS=1` | `scripts/model_export/export_ram_plus.py` |
| Find Anything | `DIYKEY_CLIP_MODEL` | CLIP ViT-L/14 (OpenAI weights), OpenVINO IR | built in | `scripts/model_export/export_clip.py` |
| Person re-ID, tap-to-find | `DIYKEY_REID_MODEL` | OSNet-AIN x1.0 MSMT17, ONNX | built in | `scripts/model_export/export_osnet.py` |
| Face recognition | `DIYKEY_FACE_MODELS` (folder) | YuNet 2023mar + SFace 2021dec | built in | the two `.onnx` files from opencv_zoo (URLs and sha256 in `docker/Dockerfile`) |
| Faces-page Enhance (optional) | `DIYKEY_FACE_ENHANCE_MODEL` | GFPGAN v1.4, ONNX | `DIYKEY_WITH_FACE_ENHANCE=1` | `scripts/model_export/export_gfpgan.py` |
| Package detection (optional, per camera) | `DIYKEY_PACKAGE_MODEL` | OWLv2 B/16 with fixed prompts, ONNX | `DIYKEY_WITH_PACKAGE=1` | `scripts/model_export/export_owlv2.py` |
| Licence plates: reading | `DIYKEY_LPR_OCR_MODEL` | `cct-s-v2-global-model` | built in (build arg `LPR_OCR_MODEL`) | a model name (downloaded on first use), or a local model, see below |
| Licence plates: finding | `DIYKEY_LPR_DETECTOR_MODEL` | `yolo-v9-t-384-license-plate-end2end` | built in (build arg `LPR_DETECTOR_MODEL`) | a model name (downloaded on first use) |
| AI Summary | `DIYKEY_VLM`, `DIYKEY_VLM_URL`, `DIYKEY_VLM_MODEL` | Qwen3-VL-2B int4 on OpenVINO Model Server | `compose.vlm.yaml` + `docker/fetch-vlm.sh` | any OpenAI-compatible server, or `mlx` on macOS |

Each model's device setting (`DIYKEY_ACCEL`, `DIYKEY_OPENVINO_DEVICE`, `DIYKEY_CLIP_DEVICE`,
`DIYKEY_REID_DEVICE`, `DIYKEY_FACE_ENHANCE_PROVIDER`, `DIYKEY_PACKAGE_DEVICE`) is described in
[docker.md](docker.md#models-in-the-image) and the settings tables of [linux.md](linux.md) and
[macos.md](macos.md).

Some choices are fixed by Protect, not by diy-key: Find Anything stores 768-d CLIP vectors, so
it needs a ViT-L/14 CLIP, and re-ID vectors are 512-d (OSNet).

## Licence plates

Plates go through fast-alpr: a plate detector, then an OCR model that reads the text.

`DIYKEY_LPR_OCR_MODEL` takes one of:
- **a fast-plate-ocr model name**, for example `cct-s-v2-global-model` (recommended),
  `cct-xs-v2-global-model` (faster, less accurate) or
  `european-plates-mobile-vit-v2-model`. A name is downloaded on first use; the Docker image
  downloads it while building;
- **a local model**: a folder holding one `.onnx` and its `*config.yaml`, or the path of the
  `.onnx` with the `.yaml` beside it. Nothing is downloaded.

`DIYKEY_LPR_DETECTOR_MODEL` takes a detector name, for example
`yolo-v9-t-384-license-plate-end2end` (recommended) or `yolo-v9-s-608-license-plate-end2end`
(larger and slower).

**Docker:** to build in different names, pass them as build args, e.g.
`docker compose build --build-arg LPR_OCR_MODEL=cct-xs-v2-global-model`. To use a local OCR
model, put it in the folder mounted at `/models` and set
`DIYKEY_LPR_OCR_MODEL=/models/<folder>` in `diykey.env`.
