<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# AGENTS.md: DIY-Key

Context for coding agents and collaborators (hutchx86, NorthernMan54). Read this,
then `docs/reference/spec.md` (the whole project: layout, runtimes, settings, protocol), `BACKLOG.md` (open
work) and the guide for your runtime (`docs/how-to/docker.md`, `docs/how-to/linux.md`, `docs/how-to/macos.md`).

## What this is

DIY-Key makes a Linux or macOS host present itself to UniFi Protect as an **AI Key**
(`UP-AI-KEY`, sysid `0xa5f0`) and do the AI Key's work. It runs in Docker, under systemd on
Linux (the Orange Pi 5 Plus / RK3588 is the original target) and under launchd on macOS. Works
with Protect 7.4.114; 7.3 support was dropped in 2.0 (`v1-pre-refactor` keeps it).
Interoperability only: no vendor code or binaries in the repo, no console modification.

## Working rules

- **`main` is the integration branch** and must keep Docker, Linux and macOS working. It holds
  v2 (this layout, Protect 7.4); `v1-pre-refactor` is the archive of the pre-v2 code for Protect 7.3. The
  `MacOS` branch is retired; its work is in `main`. Ask before pushing or opening a PR. Pull
  requests follow [CONTRIBUTING.md](CONTRIBUTING.md).
- **Never commit vendor material**: firmware, extracted packages, Protect's `service.js`/UI
  bundle, `ram_tags.csv`, model weights. They live outside the repo (see "Lab" below); reference
  them by path or env var.
- New files carry `# SPDX-License-Identifier: AGPL-3.0-or-later`. Match the surrounding style:
  module docstring that explains the *why* and cites what was confirmed live.
- Every RPC/schema fact should come from Protect's code or a live capture, and say which.
- Imports are absolute (`from diykey.ai import clip_embed`). Only what runs by path edits
  `sys.path`, to put the repo root on it: `run_all.py`, the `core/instance_manager.py` stub and
  the scripts in `tools/`. Each package imports only the ones below it (table in `docs/reference/spec.md`).
- Loggers are `diykey.<part>` (`diykey.ucp4`, `diykey.webui`, `diykey.pg`, ...).
- A new setting goes in `diykey/core/env_reference.py` (and `env_schema.py` when the web console
  edits it); then run `python3 tools/gen_env_examples.py`. A test fails until both are done.
- Tests: `PYTHONDONTWRITEBYTECODE=1 venv/bin/python -m unittest discover -s diykey/tests -t .` from the repo root, or
  `docker build -f deploy/docker/Dockerfile --target test .`. New pure logic gets tests.
- Restart a running instance after code changes: macOS `touch ~/.diy-key/<instance>/restart`,
  Linux `systemctl restart diy-key-instance-<name>`, Docker `docker compose up -d --build` in
  `deploy/docker/`.

## Layout

`docs/reference/spec.md` has the rule for each directory. In short:

| Path | Role |
|---|---|
| `diykey/run_all.py` | Starts and supervises every part with `python -m diykey.<module>`; moves a pre-v2 state folder once (`core/state.py`) |
| `diykey/core/` | `config.py` (identity, `diykey.cfg` + `DIYKEY_*`, state files, log redaction), `state.py` (state folders, the one-time move), `fw_release.py` (a new instance's firmware version), `env_schema.py` (features and editable settings, as data), `features.py` (what they mean for a `diykey.env`: rows, problems, advertised flags), `env_reference.py` (every setting), `urls.py` (plain http only to home hosts; no redirects) |
| `diykey/protocol/` | `discovery.py` (UDP/10001), `adopt_http.py` (HTTPS :8080) |
| `diykey/protocol/ucp4/` | `client.py` (connect, reconnect, read frames), `actions.py` (Protect's RPCs), `flags.py` (getInfo feature flags), `tasks.py` (task queue), `snapshot.py` (`runtime.json`), `nl_search_socket.py` (:7443), `firmware_update.py`, `firmware.py`, `state.py`, `wire.py` (record framing), `task_meta.py`, `errors.py` (ActionError and its codes) |
| `diykey/ai/handlers/` | One module per AI task: `recognize.py` (recognizeKeyFrames), `summary.py` (AI Summary), `describe.py` (Deep Analysis describe/embeddings), `enhance.py`, `speech.py`, `segment.py`; `warmup.py` (model loading, shared tagger); `recognize_post.py` (the recognizeKeyFrames result POST); `common.py` |
| `diykey/ai/` | The models: `ram_tagger`, `clip_embed`, `nl_search`, `e5_embed`, `rerank_server` (:8123 for Protect's `rerank()`), `face_recog`, `face_enhance`, `lpr`, `reid_model`, `vlm_describe`, `scene_memory`, `package_detect`, `speech_to_text`, `clip_fetch`, `idle_unload`, `ov_session`, `text_onnx` |
| `diykey/ai/cloud/` | AI services for summaries: `vision.py`, `consent.py` (which camera may go to which service), `chatgpt_auth.py` |
| `diykey/host/` | `system_stats.py` (systemMetrics), `pg_access.py` (psql, pg_hba admission), `pg_usage.py` (PsqlUsage), `activity.py`, `runtime_snapshot.py` (`runtime.json` and its freshness) |
| `diykey/library/` | The model library: `store.py`, `model_kinds.py` (does a file fit), `converter.py` (the converter's job folder) |
| `diykey/targets/` | Runtime knowledge: `__init__` (detect, apply, restart), `docker.py`, `launchd.py`, `systemd.py` (instance manager; `core/instance_manager.py` is a stub for it), `services.py` (System page), `envfile.py` |
| `diykey/orchestrator/` | diy-orchestrator reporter and control (`settings.set` refuses local-only settings) |
| `diykey/webui/` | Local web console: `server.py` (routes), `access.py`, `responses.py`, `status_api.py`, `cloud_api.py`, `convert_api.py`, `cameras.py`; the page `webui.html`, `webui.css`, `webui-mode.js`, `js/` (ES modules, entry `main.js`), `fonts/` |
| `deploy/` | `docker/` (Dockerfile, compose files), `linux/`, `macos/` (launchd.sh, service.sh, paths.sh, pg_init.sh; stubs stay in `scripts/`), `postgres/init.sql` |
| `tools/` | `model_export/` (exporters, the converter's `run_job.py`), `fetch/` (model downloads), `gen_env_examples.py`, `requirements.py`, `check_imports.py` (import rules) |

## Protocol facts (hard to rediscover; each names the Protect version it was read in)

- **Two WebSockets.** ucp4 to `:7442` (RPCs, tasks). And the **nl-search** socket a real AI Key
  opens to `wss://<console>:7443/wss/nl-search/v1` (header `x-ident`, subprotocol `ucp4`, pinned
  device cert). While one is open, Find Anything sends `NL_PARSE {querySentence, model}` /
  `IMAGE_SEARCH {imgUri}` to the AI Key; without it Protect falls back to a console-local AI
  Controller gRPC (`127.0.0.1:7087`, only UNVR-G2/G2-PRO/Edge). Source: Protect modules
  `409403`, `323448`, `272635`, `359662`; the AI Key's `ui-slm-runtime-engine/slm_server.py`.
- **`NL_PARSE` reply**: `keyTags[{matchedWord, tags}]`, `objectTypes`, `startTime`/`endTime`/
  `timeTag`, `txtEmbed` (768-d CLIP; `model` `clip-ViT-L-14`), `exact_match`. Protect's **exact
  mode** searches by object label and returns 0 without one, so set `exact_match` only for a bare
  object word. Protect **caches replies 5 min per (model, text) and every hit resets the timer**,
  so test changes with new wording.
- **Search runs on the AI Key's own PostgreSQL** (`ramDetections`, pgvector). Protect only writes
  a row for an object result that has `thumbnailTags` with `trackerID`, `keyMomentMs` (=
  `smartDetectObjects.detectedAt`) and a 768-d `imgEmbed`; it adds labels itself. Event-level tags
  and the description go to the **console's** DB instead. Similarity shown =
  `(cos − 0.08) / 0.32`; the UI slider filters after the SQL (default 50 %).
- **Tasks**: `recognizeKeyFrames` (video: `reqUrl` export; ask `format=mp4` instead of `ubv`;
  image/multipleImages for retroactive processing), `RequestAI` (`:7445/generate-embeddings`,
  `:7445/segment-video` and `:7968/describe` in deep mode, `:7968/on_demand_inference`),
  `enhanceImage`, `speechToText`. A `RequestAI` for any other model is logged and acked.
  Inputs are console URLs fetched with the device cert + `x-ident`/`x-type`/`x-sysid` headers.
- **`speechToText`**: `reqUrl` is an audio-only MP4 export of the event window; the result POST
  `{camera, event, stt: [{startMs, endMs, text}]}` carries **epoch ms** (captions show while
  start ≤ wall clock ≤ end). The speech-to-text flag is `getInfo.featureFlags.supportStt`:
  7.4.114 sets a missing one to on (its getInfo handler), so the key always sends it, off when
  speech to text isn't set up. (7.3 read `supportTts`.)
- **Deep Analysis session search** (7.3.74; the same objects are in 7.4.114) is a separate space: `NL_PARSE {model:
  "multilingual-e5-small"}` must answer that `model` with a 384-d `txtEmbed`, and sessions need
  a 384-d `descEmbedding`. With `featureFlags.deepUnderstandingHybridRerank` (default true) it
  returns 0 results unless the key's PostgreSQL has `vchord_bm25` + `pg_tokenizer` (preloaded,
  `search_path` with `tokenizer_catalog, bm25_catalog`), `plpython3u`, the e5 tokenizer at
  `/usr/local/lib/e5-small/tokenizer.json`, and `POST 127.0.0.1:8123/rerank {query, documents}`
  answers `{scores}` (logits, −1.05 = 50 %). Source: `ensureHybridSearchObjects@200725`,
  `readRankedSessionIds@596039`, `encodeSessionSearchQuery@409403`.
- **Boxes** in `thumbnailMeta`/`roiMeta`: `coord = [x, y, w, h]`, top-left, 0 to 1000 of the frame.
- **Feature gating**: `getInfo.featureFlags` (`supportPersonReId`, …) feed the console's
  in-memory `nvr.featureFlags.aiFeatureFlag`; the UI reads them at load, so a change needs a
  browser reload.
- **Other replies Protect checks**: `diskInfo` → `{storageSize: "<num string>"}`,
  `networkStatus.linkSpeedMbps`, `getInfo.poeType` (`802.3bt`), `X-Sysid` header.
  `changeUserPassword` must be applied to the AI Key's PostgreSQL role.
- **Firmware**: Protect sends ucp4 `updateFirmware {uri, md5, timeoutMs}` and waits for a
  reconnect reporting the new version. Release builds are listed at
  `https://fw-update.ui.com/api/firmware?filter=eq~~product~~AI-Key&filter=eq~~platform~~OrinNX256`.
- **Retroactive processing** is one-shot per AI Key record (starts only from `not_started`).
- **Task timeouts** (`resolveTaskTimeoutMs`, Protect 7.3.74): `generateDescription` and
  `generateEmbeddings` tasks fail as TIMEOUT after `featureFlags.deepTaskTimeoutMs` when that is
  positive, else 3 min; every other AI task after 30 min. The describe request's `timeoutMs`
  (30 s) is not enforced (confirmed live: results after 53 s were saved).
- **Face Enhance needs `faceEnhanceSettings.allCameras: true`** (Protect bug). The task start calls
  `pickTargetAiProcessor([FACE_ENHANCE])` without a camera id, while other features pass one
  (`pickTargetAiProcessor([SPEECH_TO_TEXT], cameraId)`). `findPreferenceAiProcessor` keeps a key
  only if `allCameras || (camera && cameras.includes(camera))`, so with a camera list every
  Enhance is dropped. The route still answers 200, and the drop is logged at debug level only.
  Confirmed live on 7.3.74: with `allCameras: true`, `enhanceImage` reaches the key; 7.4.114's
  code is unchanged. The UI has no picker for it; set it with `PATCH /api/nvr`
  `aiFeatureSettings`. User-facing note: `docs/reference/features.md`.
- **Second Stage Verification is gone in 7.4.114**: no `second_verifier_mlabel` call or
  reverification route in its service.js, and its getInfo handler deletes
  `featureFlags.supportSecondVerify`. The key no longer implements it (`v1-pre-refactor` does).
- **No device gRPC**: 7.4.114 serves ProtectAPI itself (`bindAsync` on its own host:port) and
  has no ProtectAPI client, so nothing calls an AI Key's gRPC service; the key runs none.

## Traps

- open_clip: use `ViT-L-14-quickgelu` with `pretrained="openai"` (plain `ViT-L-14` silently uses
  the wrong activation).
- Night/IR crops sit ~0.2 cosine from matching text, under Protect's 50 %; stored embeddings blend
  0.1 × the object's tag text (`DIYKEY_CLIP_TAG_BLEND`).
- Protect's `service.js` is ~10 MB minified: use `grep -b -o -F` + `tail -c`; regex context like
  `.{0,150}` hangs. A de-minified per-module copy (`service-expanded/modules/`) is far easier.
- Camera attributes (e.g. `color: white`) can be wrong; CLIP/detector results disagreeing with
  them is not necessarily a bug.

## Lab (example setup, adjust for yours)

- Console "Console A" (UCG-Max, `192.0.2.1`, Protect 7.4.114); each Mac runs one instance on an
  interface alias (`192.0.2.18`) with its own MAC, device ID and PostgreSQL.
- Outside the repo: the detector ONNX (pi-port's `yolov9-s-320.onnx`), Protect's `ram_tags.csv`
  and firmware archives in `~/.diy-key/firmware/`.
- Protect extracts (7.3.70 de-minified, 7.4.114's `service.js`): `<protect-extract>/`
  (`service-expanded/modules/`, `unifi-protect-ui-internal/`, `app/fixtures/ram_tags.csv`).
- Console logs worth tailing: `/srv/unifi-protect/logs/{aiprocessors,aiprocessors.db,service,errors,ds}.log`.
