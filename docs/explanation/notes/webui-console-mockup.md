<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Web console mockup assessment

Superseded: the console described here is implemented; see [`webui.md`](../../how-to/webui.md). This
page records the original assessment and the per-feature mapping.

This is a historical design note. It names paths from before 2.0 (`diykey/stage3_wss/`,
`stage5_faceid/`, `stage7_webui/`, `scripts/`, `docker/`); the current layout is in
[spec.md](../../reference/spec.md).

Source: <https://claude.ai/artifact/NrzpJJAX9pCz2eGzmQfVRR#activity>, read 2026-12-05. It is a
single-file prototype with example data. Its module table and compose file names match this
repo's Docker deployment, not the Orange Pi/systemd install.

## Verdict

The mockup does not propose new AI features. All 12 modules and all 14 settings already exist
in `diykey/stage3_wss/` as `DIYKEY_*` switches, model paths or build arguments. What is missing
is the console and the control plane behind it: writing settings, restarting or rebuilding,
supervising services, uploading and converting models, and exposing all of it safely on the LAN.

The one caveat is hardware. The mockup is designed around an x86-64 Docker host with an Intel
iGPU and NPU. Its own RK3588 preset says "The RKNN NPU isn't supported yet", "The Mali GPU isn't
used" and the models are "kept as ONNX for ONNX Runtime on the CPU". That matches the Orange Pi
today: RAM tags, CLIP, re-ID, E5, the reranker, STT and the VLM run on the CPU; only
`stage5_faceid/` uses `rknnlite` (`docs/how-to/linux.md:187`).

## What the mockup contains

- **Activity**: connection and firmware state, four counters (events tagged, descriptions,
  verifications, searches), a live task feed with per-task timing and tags, queue depth and
  workers, last/avg time per stage, host resources and search database budget.
- **Services**: four processes (key core, PostgreSQL with pgvector, summary model server, speech
  server), each with Now, Start at boot, device, memory, uptime, Restart, Stop and Logs.
- **Modules**: 12 feature cards, 11 with their own switch, Second Stage Verification following
  Object tags. Each card shows the model and device, dependencies, memory, what Protect sees, and
  its settings.
- **Models**: hardware presets (Intel, NVIDIA, Apple, RK3588), a model and device choice per
  feature, an upload and convert flow, and OpenAI-compatible/OpenAI/Anthropic endpoints with a
  test button and API keys.

The data model has 12 modules, 11 model-backed features (SSV shares Object tags), 4 services and
14 settings plus two camera lists. The footer says settings marked "new" do not exist in diy-key
yet. In this build no setting carries that marker; the only `.nw` element is the footer itself, and
the `F()` helper never sets `nw` (artifact frame source, extracted to a scratch file outside the
repo). The mapping below therefore comes from the repository, not from the mockup's badges.

## Module switches and settings

Every switch maps to an existing setting. "Restart" means the process reads it at start; the
`DIYKEY_WITH_*` build arguments also need a rebuild (`docs/how-to/docker.md:205`).

| Mockup module | Existing switch or model setting | Code | Status |
|---|---|---|---|
| Object tags | `DIYKEY_RAM_MODEL`, `DIYKEY_RAM_PLUS_MODEL` | `ram_tagger.py` | implemented |
| Find Anything | `DIYKEY_CLIP`, `DIYKEY_CLIP_MODEL`, `DIYKEY_CLIP_DEVICE` | `clip_embed.py` | implemented, CPU by default |
| Person re-ID | `DIYKEY_REID_MODEL`, `DIYKEY_REID_DEVICE` | `reid_model.py` | implemented; native 512-d, padded to 1024 for thumbnail vectors |
| Second Stage Verification | follows `DIYKEY_RAM_MODEL`; `DIYKEY_VERIFY_OVERRIDE`, `DIYKEY_PERSON_REID` | `second_verifier.py` | implemented, no own switch |
| Faces | `DIYKEY_FACE`, `DIYKEY_FACE_MODELS`, `DIYKEY_FACE_MAX_ALIGN_RMS` | `face_recog.py`, `stage5_faceid/` | implemented |
| Face Enhance | `DIYKEY_FACE_ENHANCE`, `DIYKEY_FACE_ENHANCE_MODEL`, `DIYKEY_FACE_ENHANCE_SCALE` | `face_enhance.py` | implemented, build-time optional |
| Licence plates | `DIYKEY_LPR`, `DIYKEY_LPR_DETECTOR_MODEL`, `DIYKEY_LPR_OCR_MIN` | `lpr.py` | implemented |
| Package detection | `DIYKEY_PACKAGE_MODEL`, `DIYKEY_PACKAGE_CAMERAS` | `package_detect.py` | implemented, build-time optional |
| Session search | `DIYKEY_E5_MODEL`, `DIYKEY_E5_DEVICE` | `e5_embed.py` | implemented, local folder only |
| Reranker | `DIYKEY_RERANK_MODEL`, `DIYKEY_RERANK_DEVICE` | `rerank_server.py` | implemented |
| AI Summary & describe | `DIYKEY_VLM`, `DIYKEY_VLM_URL`, `DIYKEY_DEEP_MODE`, `DIYKEY_DESCRIBE_ATTRS`, `DIYKEY_VLM_ATTR_TIMEOUT`, `DIYKEY_DESCRIBE_DEADLINE_S`, `DIYKEY_VLM_VEHICLE_DETAIL` | `vlm_describe.py` | implemented; MLX, transformers, OpenAI-compatible; no Anthropic |
| Speech to text | `DIYKEY_STT`, `DIYKEY_STT_URL`, `DIYKEY_STT_MODEL`, `DIYKEY_STT_LANGUAGE`, `DIYKEY_STT_CAMERAS` | `speech_to_text.py` | implemented; OpenAI-compatible server only |
| Key settings | `DIYKEY_IDLE_UNLOAD_MIN`, `DIYKEY_TASK_WORKERS` | `idle_unload.py`, `ucp4_client.py` | implemented |

The settings line up one for one with `scripts/diykey.env.example`: `DIYKEY_CLIP_TAG_BLEND:84`,
`DIYKEY_VERIFY_OVERRIDE:94`, `DIYKEY_IDLE_UNLOAD_MIN:113`, `DIYKEY_DESCRIBE_ATTRS:120`,
`DIYKEY_VLM_ATTR_TIMEOUT:123`, `DIYKEY_VLM_VEHICLE_DETAIL:126`, `DIYKEY_DEEP_MODE:135`,
`DIYKEY_DESCRIBE_DEADLINE_S:140`, `DIYKEY_FACE_MAX_ALIGN_RMS:166`, `DIYKEY_LPR_OCR_MIN:178`,
`DIYKEY_FACE_ENHANCE_SCALE:183`, `DIYKEY_STT_CAMERAS:199`, `DIYKEY_STT_LANGUAGE:200`,
`DIYKEY_TASK_WORKERS:203`, `DIYKEY_PACKAGE_CAMERAS:222`, `DIYKEY_PERSON_REID:232`.

Feature flags are already derived from these switches in `ucp4_client.py:110-160`, and the
modules are wired into dispatch and warm-up (`ucp4_client.py:55-67`, `1435-1458`).

Default differences between the mockup and the code: `DIYKEY_IDLE_UNLOAD_MIN` is 60 in the env
example and 5 in the mockup; Deep Understanding and Describe attributes are opt-in in the code
(and need a VLM), while the mockup shows them on because its example host has one.

## Tab by tab

### Activity

Most inputs exist: `runtime.json` is written every 5 seconds with connection, AI mode, queues and
models; `system_stats.py` reads CPU, GPU, memory and temperature; `reporter.py` can post the same
state to the orchestrator. The new work is a bounded in-process event buffer that records each
task's start, end, camera, result and stage timings, plus counters and an SSE endpoint for the
feed. The current UI polls `/api/status` only (`stage7_webui/webui.py:207`).

### Services

The four services are real in Docker: `docker/compose.yaml`, `compose.vlm.yaml`,
`compose.stt.yaml` and `compose.session-search.yaml`, with PostgreSQL and pgvector. Start at
boot, Restart, Stop and Logs are not exposed by any API today; they would need either the Docker
socket, a host-side helper with a fixed command allowlist, or systemd unit control. The Docker
socket is root-equivalent and must not be mounted into the same container that accepts LAN
requests.

On the Orange Pi there is one supervised `run_all.py` process plus the host PostgreSQL, so the
same tab would have to show a different service model unless the deployment moves to one unit
per service.

### Modules

The switches are configuration, not live state. The current web UI can write only
`orchestrator.json` (`POST /api/config`), not `diykey.env`, and nothing restarts the process. An
Apply button needs a config writer, input validation, a restart path (the supervisor already
restarts stages on exit 75) and a clear "rebuild required" state for `DIYKEY_WITH_*`. Feature
flags are sent in `getInfo` when the key connects, so a reconnect or restart is needed for
Protect to see a module go on or off.

Camera pickers are feasible but need camera ids. The env keys take Protect camera ids; the
console would have to learn them from task metadata or from Protect, and map them to names.

### Models

Model selection and device choice already work through the `DIYKEY_*_MODEL` and
`DIYKEY_*_DEVICE` settings. Upload, validation, conversion and timing are new. Partial tooling
exists: `scripts/model_export/` exports the detector, RAM++, CLIP, OSNet, OWLv2 and GFPGAN, and
`rknn_convert/` converts models for the RK3588 NPU. A generic "any ONNX, OpenVINO IR, GGUF,
Ultralytics .pt or Hugging Face zip" pipeline is not there, and the runtime has no GGUF backend
(VLM runners are `mlx`, `transformers`, `openai`).

Endpoints are partly real: `DIYKEY_VLM=openai` with `DIYKEY_VLM_URL` and `DIYKEY_STT=openai` with
`DIYKEY_STT_URL` accept an OpenAI-compatible server. Anthropic is not implemented; it needs a
different request shape, and it has no embeddings or audio endpoint. E5 has no endpoint mode at
all, only a local model folder.

Two existing pieces confuse a "model" inventory: `stage4_modelserver/model_server.py` is a
`:7788` placeholder that returns `modelRunStatus: "skipped"`, and `stage5_faceid/` is the
unwired RKNN/512-d legacy path (`README.md:124`). The current UI's "Models" list is AI feature
metrics from `getInfo`, not the loaded files.

Two storage issues: `/models` is mounted read-only in Docker, and uploads need size limits,
hashing, a writable volume and a licence check before they are allowed to change a model.

## Mockup details that do not match the code

- The Activity feed shows a `generateDescription` task. No such action exists; automatic
  summaries arrive as `postVLM`, and on-demand or deep descriptions as `RequestAI`
  `on_demand_inference` and `describe` (`ucp4_client.py:1036-1043`, `1708`).
- The SSV "Offer Person" switch is correct: `supportPersonReId` is gated by
  `DIYKEY_PERSON_REID` alone and needs no re-ID model (`ucp4_client.py:140`). The old sentence in
  `docs/reference/features.md` said the opposite; it is corrected in this tree.
- Package detection has no `supportPackage` flag; Protect's package setting is camera-side.
  Switching the module only changes tag production.
- "Built-in" is a build fact, not a runtime state. RAM++, GFPGAN and OWLv2 are in the image only
  when built with `DIYKEY_WITH_*`; the rest are always in the image.
- All counters, memory figures and latencies in the mockup are example data.

## What is genuinely new work

1. Configuration API for `DIYKEY_*` (there is no settings get/set or feature-toggle RPC today),
   with validation and a restart or rebuild action.
2. Service supervision and log streaming, with a deliberate privilege boundary.
3. Activity event buffer, counters, SSE and stage timing instrumentation.
4. Model upload, validation, conversion and benchmark pipeline.
5. Anthropic adapter and E5 endpoint mode.
6. Camera id/name discovery for the package and STT camera pickers.
7. Authentication and session handling for a console exposed beyond loopback. Today writes need
   a token and a matching Host header (`webui.py:61-113`).

## Suggested order

1. Activity and Modules, read-only first, then Apply with an explicit restart.
2. Services read-only (status, memory, uptime, logs), then control behind the privilege boundary.
3. Model and device selection plus endpoint test, reusing the existing env keys.
4. Upload and convert last; it is a project of its own and the least portable part.

## Hardware reality

The mockup's latency and memory numbers are example data for an Intel Core Ultra. On the Orange
Pi, RAM tags, faces, LPR, re-ID, E5 and the reranker run on the CPU; CLIP ViT-L/14 and OWLv2 are
heavy, and a 2B VLM or large Whisper is not practical without an external x86/GPU endpoint. The
Docker path is where the mockup's device choices (Intel GPU, OVMS, OpenVINO) are real.

## Evidence

- `docker/compose.yaml`, `docker/compose.vlm.yaml`, `docker/compose.stt.yaml`,
  `docker/compose.session-search.yaml`, `docker/compose.igpu.yaml`
- `docs/how-to/docker.md:9-27` (feature table), `docs/how-to/docker.md:130-215` (models and build options),
  `docs/how-to/docker.md:205` (restart and rebuild)
- `docs/reference/features.md:22-40` (at-a-glance feature and setting table)
- `docs/how-to/linux.md:187` (no NPU path for the new stages)
- `diykey/stage3_wss/ucp4_client.py:110-160` (feature flags), `1435-1458` (warm-up)
- `diykey/stage7_webui/webui.py:204-268` (GET status, POST config)
- `scripts/diykey.env.example` (every setting above)
