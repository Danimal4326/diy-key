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
| Faces-page Enhance (optional) | `DIYKEY_FACE_ENHANCE_MODEL` | GFPGAN v1.3, ONNX | `DIYKEY_WITH_FACE_ENHANCE=1` | `scripts/model_export/export_gfpgan.py` |
| Package detection (optional, per camera) | `DIYKEY_PACKAGE_MODEL` | OWLv2 B/16 with fixed prompts, ONNX | `DIYKEY_WITH_PACKAGE=1` | `scripts/model_export/export_owlv2.py` |
| Licence plates: reading | `DIYKEY_LPR_OCR_MODEL` | `cct-s-v2-global-model` | built in (build arg `LPR_OCR_MODEL`) | a model name (downloaded on first use), or a local model, see below |
| Licence plates: finding | `DIYKEY_LPR_DETECTOR_MODEL` | `yolo-v9-t-384-license-plate-end2end` | built in (build arg `LPR_DETECTOR_MODEL`) | a model name (downloaded on first use) |
| AI Summary | `DIYKEY_VLM`, `DIYKEY_VLM_URL`, `DIYKEY_VLM_MODEL` | Qwen3-VL-2B int4 on OpenVINO Model Server | `compose.vlm.yaml` + `docker/fetch-vlm.sh` | any OpenAI-compatible server, or `mlx` on macOS |
| Deep Analysis search: text vectors | `DIYKEY_E5_MODEL` (folder) | multilingual-e5-small, ONNX (MIT) | `compose.session-search.yaml` + `docker/fetch-session-search.sh` | `docker/fetch-session-search.sh multilingual-e5-small <folder>` |
| Deep Analysis search: reranking | `DIYKEY_RERANK_MODEL` (folder) | ms-marco-MiniLM-L6-v2, ONNX (Apache-2.0) | `compose.session-search.yaml` + `docker/fetch-session-search.sh` | `docker/fetch-session-search.sh ms-marco-MiniLM-L6-v2 <folder>` |

Each model's device setting (`DIYKEY_ACCEL`, `DIYKEY_OPENVINO_DEVICE`, `DIYKEY_CLIP_DEVICE`,
`DIYKEY_REID_DEVICE`, `DIYKEY_FACE_ENHANCE_PROVIDER`, `DIYKEY_PACKAGE_DEVICE`, `DIYKEY_E5_DEVICE`,
`DIYKEY_RERANK_DEVICE`) is described in
[docker.md](docker.md#models-in-the-image) and the settings tables of [linux.md](linux.md) and
[macos.md](macos.md).

Some choices are fixed by Protect, not by diy-key: Find Anything stores 768-d CLIP vectors, so
it needs a ViT-L/14 CLIP; re-ID vectors are 512-d (OSNet); Deep Analysis search asks for
multilingual-e5-small by name and stores its 384-d vectors.

## Licence plates

Plates go through fast-alpr: a plate detector, then an OCR model that reads the text.

`DIYKEY_LPR_OCR_MODEL` takes one of:
- **a fast-plate-ocr model name**, for example `cct-s-v2-global-model` (recommended),
  `cct-xs-v2-global-model` (faster, less accurate) or
  `european-plates-mobile-vit-v2-model`. A name is downloaded on first use; the Docker image
  downloads it while building and checks it against `diykey/lpr-models.sha256`;
- **a local model**: a folder holding one `.onnx` and its `*config.yaml`, or the path of the
  `.onnx` with the `.yaml` beside it. Nothing is downloaded.

`DIYKEY_LPR_DETECTOR_MODEL` takes a detector name, for example
`yolo-v9-t-384-license-plate-end2end` (recommended) or `yolo-v9-s-608-license-plate-end2end`
(larger and slower).

**Docker:** to build in different names, pass them as build args, e.g.
`docker compose build --build-arg LPR_OCR_MODEL=cct-xs-v2-global-model`. To use a local OCR
model, put it in the folder mounted at `/models` and set
`DIYKEY_LPR_OCR_MODEL=/models/<folder>` in `diykey.env`.

## Deep Analysis search

Deep Analysis search needs both models and a PostgreSQL with search extensions; how to set it
all up in Docker is in [docker.md](docker.md#deep-analysis-search). Each model is a folder with
one `.onnx` (at the top or under `onnx/`) and the publisher's `tokenizer.json`, which is what
`docker/fetch-session-search.sh` downloads (pinned revision, sha256-checked). Both run on
onnxruntime on the CPU, which needs no setup; `DIYKEY_E5_DEVICE` / `DIYKEY_RERANK_DEVICE` set to
`CPU-OV` or `GPU` run them on OpenVINO instead.

- `DIYKEY_E5_MODEL` turns on e5 vectors for searches and for every deep-mode description.
  `DIYKEY_DESC_EMBED=0` keeps them off the descriptions.
- `DIYKEY_RERANK_MODEL` turns on the reranker that Protect's `rerank()` calls on
  `127.0.0.1:8123`. Several instances on one host share that port: the first one to start serves
  them all.

**Another reranker.** Any cross-encoder that gives one logit per (query, description) pair works.
Protect shows a score of -1.05 as 50 % and drops results under the search's confidence floor,
so each model's logits are mapped onto that scale. `DIYKEY_RERANK_MIDPOINT` is the model's logit
for a borderline match. `DIYKEY_RERANK_TEMPERATURE` is how many of the model's logits change the
odds e-fold. ms-marco-MiniLM-L6-v2 has defaults built in (-5.0 and 1.3). For another model,
score a few descriptions you know match a search and a few you know don't: put the midpoint
between them, and pick a temperature that puts the clear matches above 80 %. Protect gives the
reranker 5 s per search, so a large model on the CPU may run out of time.
