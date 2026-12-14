<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Models

Every model diy-key runs is chosen by a setting. The Docker image builds or downloads the
recommended one and sets that setting for you. On a manual install (Linux, macOS), run the
script or download listed below and point the setting at the result. A model in the wrong
format is refused at load time, with a warning in the log, and that feature stays off.

| Feature | Setting | Recommended | Docker | Manual install |
|---|---|---|---|---|
| Tags, verification, retroactive processing | `DIYKEY_RAM_MODEL` | YOLOv9-s 320, ONNX | built in | `tools/model_export/export_yolov9.py` |
| Extra tags (optional) | `DIYKEY_RAM_PLUS_MODEL` | RAM++ swin-L, ONNX | `DIYKEY_WITH_RAM_PLUS=1` | `tools/model_export/export_ram_plus.py` |
| Find Anything | `DIYKEY_CLIP_MODEL` | CLIP ViT-L/14 (OpenAI weights), OpenVINO IR | built in | `tools/model_export/export_clip.py` |
| Person re-ID, tap-to-find | `DIYKEY_REID_MODEL` | OSNet-AIN x1.0 MSMT17, ONNX | built in | `tools/model_export/export_osnet.py` |
| Face recognition | `DIYKEY_FACE_MODELS` (folder) | YuNet 2023mar + SFace 2021dec | built in | `tools/model_export/export_face.py` (also fetches the RetinaFace ONNX for the Rockchip NPU) |
| Faces-page Enhance (optional) | `DIYKEY_FACE_ENHANCE_MODEL` | GFPGAN v1.3, ONNX | `DIYKEY_WITH_FACE_ENHANCE=1` | `tools/model_export/export_gfpgan.py` |
| Package detection (optional, per camera) | `DIYKEY_PACKAGE_MODEL` | OWLv2 B/16 with fixed prompts, ONNX | `DIYKEY_WITH_PACKAGE=1` | `tools/model_export/export_owlv2.py` |
| Licence plates: reading | `DIYKEY_LPR_OCR_MODEL` | `cct-s-v2-global-model` | built in (build arg `LPR_OCR_MODEL`) | a model name (downloaded on first use), or a local model, see below |
| Licence plates: finding | `DIYKEY_LPR_DETECTOR_MODEL` | `yolo-v9-t-384-license-plate-end2end` | built in (build arg `LPR_DETECTOR_MODEL`) | a model name (downloaded on first use) |
| AI Summary | `DIYKEY_VLM`, `DIYKEY_VLM_URL`, `DIYKEY_VLM_MODEL` | Qwen3-VL-2B int4 on OpenVINO Model Server | `compose.vlm.yaml` + `tools/fetch/fetch-vlm.sh` | any OpenAI-compatible server, or `mlx` on macOS |
| Deep Analysis search: text vectors | `DIYKEY_E5_MODEL` (folder) | multilingual-e5-small, ONNX (MIT) | `compose.session-search.yaml` + `tools/fetch/fetch-session-search.sh` | `tools/fetch/fetch-session-search.sh multilingual-e5-small <folder>` |
| Deep Analysis search: reranking | `DIYKEY_RERANK_MODEL` (folder) | ms-marco-MiniLM-L6-v2, ONNX (Apache-2.0) | `compose.session-search.yaml` + `tools/fetch/fetch-session-search.sh` | `tools/fetch/fetch-session-search.sh ms-marco-MiniLM-L6-v2 <folder>` |

Each model's device setting (`DIYKEY_ACCEL`, `DIYKEY_OPENVINO_DEVICE`, `DIYKEY_CLIP_DEVICE`,
`DIYKEY_REID_DEVICE`, `DIYKEY_FACE_ENHANCE_PROVIDER`, `DIYKEY_PACKAGE_DEVICE`, `DIYKEY_E5_DEVICE`,
`DIYKEY_RERANK_DEVICE`) is described in [settings.md](settings.md), and for Docker in
[docker.md](../how-to/docker.md#models-in-the-image).

The NPU choice is Intel OpenVINO for the model features (object tags, re-ID, package
detection, CLIP and the text models). Faces also has a Rockchip NPU path: put
`RetinaFace_mobile320.rknn` in the face model folder and set `DIYKEY_FACE_DEVICE=npu`.
RetinaFace then detects on the RK3588 NPU while SFace keeps producing the 128-d embedding
Protect's face library uses. The v1 w600k 512-d embedder is not used because Protect's
library is SFace space. Without `rknnlite` or the RKNN model, the NPU choice stays disabled
with that reason.

The object-tag detector can also run on an RK3588: set `DIYKEY_RAM_DEVICE=rknn`, and the key
loads the `.rknn` file beside `DIYKEY_RAM_MODEL`, with its `.rknn.json` and `.rknn.check.npz`.
At load it runs the reference image in the `.npz`; a model that misses what the ONNX model
found there is refused, and the detector stays on the CPU. Person re-ID has no Rockchip path:

### Shared detector for diy-port

The key runs with `DIYKEY_MODELD_MODE=auto` by default: it checks for an existing HTTP or Unix
daemon before loading its own. `local` starts one here, `remote` uses `DIYKEY_MODELD_URL` and
`DIYKEY_MODELD_TOKEN`, and `off` disables sharing. On bare metal, `run_all.py` sets
`DIYKEY_MODELD_SOCKET=/run/diy-modeld.sock` for `auto` and `local`. In diy-port, the `shared`
backend discovers a local daemon; `remote` uses `AIPORT_MODELD_URL` and
`AIPORT_MODELD_TOKEN` only.

For separate containers, mount the same directory that holds the socket; the default `/run` is
per container.

In Docker, the same image runs `python -m diykey.ai.modeld_http` as the `inference` service.
Clients use `DIYKEY_MODELD_URL` (key) or `AIPORT_MODELD_URL` (port) instead of a socket. The key
compose sets `http://inference:8090` by default; the port host stack uses
`http://127.0.0.1:8090`, and the bridge/macOS stacks use `host.docker.internal:8090`. Set
`DIYKEY_MODELD_TOKEN`/`AIPORT_MODELD_TOKEN` when the endpoint requires a token (the standalone
service also accepts `DIY_INFERENCE_TOKEN_FILE`). A standalone `diy-inference` service on the
same host adds `diy-inference:8090`; its `docs/reference/install-contract.md` covers the shared
deployment when that repository is published.
OSNet did not convert to a usable model with Toolkit2 2.3.2.

The GPU choice is Intel-only; a Mali or other non-Intel render node is reported as a
graphics device but not as an OpenVINO GPU.

If a saved GPU/NPU choice is unavailable on the current host, the console shows CPU and the
model loaders fall back to it. Choose CPU and apply to clear the stale saved value; the face
path does the same when `rknnlite` or the RKNN model is missing.

Some choices are fixed by Protect, not by diy-key: Find Anything stores 768-d CLIP vectors, so
it needs a ViT-L/14 CLIP; re-ID vectors are 512-d (OSNet); Deep Analysis search asks for
multilingual-e5-small by name and stores its 384-d vectors.

## Converting from the console

The web console's model library can run the exporters above for you: **Import or convert…**,
**Convert**, pick the exporter, **Start conversion**. YOLOv9 (GPL-3.0) and GFPGAN (third-party
notices, non-commercial weights) ask you to tick their licence note first. The job card shows
the step (download, verify, export, rknn when enabled, check, install), the last log lines, and
Cancel. The result goes into the model library as a folder with a `model.json` (kind, files,
sha256, source `convert:<exporter>`, licence, pinned source), and the feature's model drop-down
lists it.

Most exporters need torch, which the key's runtime does not need for inference, so the key runs
them in a separate converter process; `export_face.py` only downloads the pinned OpenCV Zoo and
Rockchip files. In Docker that process is a child of the inference
container; a checkout runs it from the export venv. It takes one job at a time, runs the
exporter under `nice -n 15` with at most 8 threads, and downloads only the pinned sources,
each checked against its sha256. It needs internet access while it downloads.

| Exporter | Output | Download | Memory |
|---|---|---|---|
| `export_osnet.py` | 9.5 MB | 17 MB | - |
| `export_yolov9.py` | 28 MB | weights and a git checkout | - |
| `export_gfpgan.py` | 342 MB | 349 MB | about 3 GB |
| `export_face.py` | 40 MB | 40 MB | - |
| `export_owlv2.py` | 343 MB | 0.6 GB | about 4 GB |
| `export_clip.py` | 860 MB | 1.7 GB | about 6 GB |
| `export_ram_plus.py` | 1.85 GB | about 3 GB | several GB |

**Docker.** The inference container runs the converter as a child. It has no LAN address,
none of the key's state and no Docker socket, and shares the jobs volume (`/convert-jobs`,
host volume `diy-key_convert-jobs`) and the model library (`DIYKEY_MODEL_LIBRARY_DIR`, default
`deploy/docker/models-lib`, mounted at `/models-lib`). From `deploy/docker/`:

```bash
docker compose -f compose.all.yaml up -d
docker compose logs -f inference
```

Stopping the inference container during a job marks the job failed; Retry runs it again.
Conversion needs the inference container on the same host: a remote daemon does not share the
key's jobs volume, and the key-only stack has no converter.

For RKNN conversion, keep `DIYKEY_WITH_RKNN=1` (the default) and set
`DIYKEY_RKNN_TARGET=rk3588` in `.env`. Toolkit2 2.3.2 has an arm64 wheel, so the converter
can run on the board. After exporting a COCO detector the job also builds an int8
`.rknn`, calibrated on 20 COCO images it downloads from Rockchip's model zoo. After a face
export it builds `RetinaFace_mobile320.rknn` with the model zoo's RetinaFace recipe. If that
step fails, the job says so in its log and installs the ONNX model alone.

**macOS and Linux.** Run the converter from a checkout, in the export venv from
[tools/model_export/README.md](../../tools/model_export/README.md#setup), with the console's
jobs folder (`<state-dir>/convert-jobs`, or `DIYKEY_CONVERT_JOBS`) and model library
(`<state-dir>/models`, or `DIYKEY_MODEL_LIBRARY`). The waiting job's card shows the command with
this instance's paths. On macOS:

```bash
~/model-export-venv/bin/python tools/model_export/run_job.py \
    --jobs ~/.diy-key/<instance>/state/convert-jobs --library ~/.diy-key/<instance>/state/models \
    --clip-python ~/clip-export-venv/bin/python
```

On Linux the instance folder belongs to root, so run it with `sudo`:

```bash
sudo ~/model-export-venv/bin/python tools/model_export/run_job.py \
    --jobs /var/lib/diy-key/<instance>/convert-jobs --library /var/lib/diy-key/<instance>/models \
    --clip-python ~/clip-export-venv/bin/python
```

`--clip-python` is only needed for CLIP, which exports from its own venv. Ctrl-C stops it. The
downloads stay in `<jobs>/.work/` after a failed job, so a retry does not fetch them again; a
job that succeeds or is cancelled removes them.

A checkout can start and stop the converter with the key. Set `DIYKEY_CONVERT_PYTHON` to the
converter venv's Python and add `DIYKEY_RKNN_TARGET=rk3588` plus
`DIYKEY_RKNN_PYTHON` for the second venv when converting for Rockchip; `run_all.py` starts
`tools/model_export/run_job.py` as a supervised child. Install the RKNN packages in that second
venv with:

```bash
python3.11 -m venv ~/rknn-convert-venv
. ~/rknn-convert-venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.0
pip install -r tools/model_export/requirements-rknn.txt
```

Toolkit2 needs torch 2.2 or older, while the exporters pin 2.15, so the venvs stay separate.
Without `DIYKEY_CONVERT_PYTHON`, start the converter manually as above. LPR still uses
fast-alpr's CPU providers; its plate detector and OCR models are not part of the automatic RKNN
step yet.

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
all up in Docker is in [docker.md](../how-to/docker.md#deep-analysis-search). Each model is a folder with
one `.onnx` (at the top or under `onnx/`) and the publisher's `tokenizer.json`, which is what
`tools/fetch/fetch-session-search.sh` downloads (pinned revision, sha256-checked). Both run on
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
