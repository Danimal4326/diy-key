<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# DIY-Key specification

This is the reference for people working on DIY-Key itself: what each part of the repository is
for, the rules that keep the parts apart, and how the key runs, keeps its data and ships. User
guides are in [README.md](../../README.md) and the other files in `docs/`. When this file and the
code disagree, the code is right and this file needs fixing.

## 1. What DIY-Key is

DIY-Key makes a Linux or macOS host present itself to UniFi Protect as an **AI Key**
(model `UP-AI-KEY`, sysid `0xa5f0`) and do the AI Key's work: object tags, Find Anything search,
faces, licence plates, AI Summary, Deep Analysis, Face Enhance and speech to text. Protect
discovers it, adopts it and sends it tasks as it would a real AI Key. The key runs in Docker, under systemd on Linux and under launchd on macOS.

What it is not:

- **Not vendor code.** It is an interoperability project. The repository holds no Ubiquiti code,
  firmware, UI bundle, `ram_tags.csv` or model weights. Facts about Protect come from reading
  Protect's own code or from live captures, and the code says which.
- **Not a console modification.** Nothing is installed on or changed on the console. Everything
  happens over the interfaces Protect already uses for a real AI Key.
- **Not a model zoo.** Models are downloaded or exported at install time from their publishers,
  with pinned versions and checksums (section 8).

Works with UniFi Protect **7.4.114**. Protect 7.3 is not supported: 7.4 removed Second Stage
Verification and reads the speech-to-text flag as `supportStt` instead of `supportTts`, and the
key implements only what 7.4 asks for. The last code for 7.3 is on the `v1-pre-refactor` branch.

## 2. Layout

### Top level

| Path | What goes there | Rule |
|---|---|---|
| `diykey/` | The key: one Python package, installed from `pyproject.toml` | Everything that runs on the key, and nothing that only runs at build time or on a developer's machine |
| `diykey/tests/` | Unit tests (`unittest`), fixtures, fake models | Never shipped in the runtime image; may read `tools/` and `deploy/` files by path |
| `deploy/` | How each runtime installs and starts the key: Docker, Linux, macOS, PostgreSQL | Shell, compose, SQL and generated examples. Never imported by Python code |
| `tools/` | Build-time and developer tools: model export, model downloads, settings generator, requirements printer, import checker | May import `diykey`; `diykey/` never imports `tools/` |
| `docs/` | Published guides grouped under tutorials, how-to, reference and explanation. `docs/reference/settings.md` is generated | Guides say how to use the key; no benchmarks or history |
| `scripts/` | Two stubs that forward to `deploy/macos/` for launchd plists installed earlier | Nothing new goes here |
| `pyproject.toml` | Dependencies and extras, package data | The only dependency list; Docker reads it through `tools/requirements.py` |
| `README.md`, `CONTRIBUTING.md`, `CLAUDE.md`, `AGENTS.md`, `BACKLOG.md`, `CREDITS.md`, `SECURITY.md`, `LICENSE` | Front page, how to contribute, contributor context, open work, credits, security policy, AGPL-3.0 text | |
| `.github/` | Issue forms, the pull request template and CI | The workflow runs the unit suite |

### Packages under `diykey/`

| Package | What goes there |
|---|---|
| `diykey/run_all.py` | The supervisor: resolves identity and the state folder once, starts every part with `python -m diykey.<module>`, restarts them all on request (section 3) |
| `diykey/diykey.cfg` | INI defaults for identity, network and console; package data |
| `diykey/core/` | Shared infrastructure with no knowledge of Protect's tasks: `config.py` (identity, `diykey.cfg` plus `DIYKEY_*` overrides, state file paths, log redaction), `state.py` (state folders and the one-time move of a pre-v2 folder), `fw_release.py` (the firmware version a new instance starts on), `env_schema.py` (the features and the settings the web console may edit, as data, and `validate`), `features.py` (what that data means for a given `diykey.env`: rows, previews, problems, the flags Protect is offered), `env_reference.py` (every setting), `urls.py` (which addresses may get pictures, audio and keys over plain http; no redirects). `instance_manager.py` is a stub that runs `targets/systemd.py` |
| `diykey/protocol/` | Talking to Protect: `discovery.py` (UDP/10001), `adopt_http.py` (HTTPS :8080) |
| `diykey/protocol/ucp4/` | The ucp4 connection: `client.py` (connect, reconnect, read frames, the process entry point), `wire.py` (record framing), `actions.py` (Protect's RPCs and where each AI task goes), `flags.py` (getInfo feature flags, AI settings Protect sends back), `tasks.py` (task queue), `nl_search_socket.py` (the :7443 socket), `snapshot.py` (`runtime.json`), `firmware_update.py`, `firmware.py`, `state.py` (process state, identity files, restart request), `task_meta.py` (event meta helpers), `errors.py` (`ActionError` and its codes, shared with the handlers) |
| `diykey/ai/` | The models, one module per job: `ram_tagger`, `clip_embed`, `clip_tokenizer`, `clip_fetch`, `nl_search`, `e5_embed`, `rerank_server`, `text_onnx`, `ov_session`, `face_recog`, `face_enhance`, `lpr` (with `plate_fusion`, `plate_frames`, `plate_memory`), `reid_model`, `vlm_describe`, `scene_memory`, `package_detect`, `speech_to_text`, `idle_unload` |
| `diykey/ai/cloud/` | Cloud AI services for summaries: `vision.py`, `consent.py` (which camera may go to which service), `chatgpt_auth.py` |
| `diykey/ai/handlers/` | One module per AI task, the glue between a ucp4 task and the models: `recognize`, `summary`, `describe`, `enhance`, `speech`, `segment`; `warmup` (model loading, the shared tagger); `recognize_post` (the recognizeKeyFrames result POST, shared by `recognize` and `summary`); `common` (result callback headers and URLs) |
| `diykey/host/` | The machine the key runs on: `system_stats.py` (systemMetrics), `pg_access.py` (psql, admitting the console in `pg_hba.conf`), `pg_usage.py` (database fill level), `activity.py` (task log), `runtime_snapshot.py` (the `runtime.json` writer, and how old a snapshot may be) |
| `diykey/library/` | The web console's model library: `store.py` (where models live and what uses them), `model_kinds.py` (does a file fit a loader), `converter.py` (the job folder shared with the converter). Named `library` because a `models` folder next to `run_all.py` holds model files |
| `diykey/targets/` | Knowledge of each runtime: `__init__.py` (`detect`, `apply_info`, `restart`), `docker.py`, `launchd.py`, `systemd.py` (the Linux instance manager and unit detection), `services.py` (the System page's services and logs), `envfile.py` (reading and writing `diykey.env`) |
| `diykey/orchestrator/` | Reporting to a diy-orchestrator and running its commands: `reporter.py` (the process), `client.py`, `control.py`, `payload.py`, `settings.py` |
| `diykey/webui/` | The local web console: `server.py` (the HTTP handler and routes), `access.py` (token and CSRF), `responses.py` (static files and headers), `status_api.py`, `cloud_api.py`, `convert_api.py` (one module per API area), `cameras.py` (camera names and which AI service may see each); the page: `webui.html`, `webui.css`, `webui-mode.js` (theme before first paint), `js/` (one ES module per part of the page, entry `main.js`), `fonts/`. Scripts and styles are separate files because the page's CSP allows no inline script |

### Import rules

Imports are absolute (`from diykey.ai import clip_embed`). Only two files edit `sys.path`:
`run_all.py` (the repository root, so it can be run by path) and the `core/instance_manager.py`
stub (the same, for the same reason). `tools/check_imports.py` checks every import in `diykey/`
outside `tests/`, including those inside functions, against the table below and looks for import
cycles; `diykey/tests/test_import_rules.py` runs it, so a new import that breaks a rule fails the
tests.

| Package | May import | Never imports | Exceptions in the code |
|---|---|---|---|
| `core` | nothing else in `diykey` | everything else | `instance_manager.py`, a stub kept so installed units keep working, runs `targets.systemd` |
| `ai` (models, `cloud/`) | `core` | `protocol`, `host`, `targets`, `webui`, `orchestrator`, `library` | none |
| `ai/handlers` | `ai`, `core`, `protocol.ucp4` (`state`, `flags`, `tasks`, `task_meta`, `errors`), `host` (`activity`, `runtime_snapshot`) | `webui`, `targets`, `orchestrator`, `library`, the rest of `protocol` | none. From `protocol/ucp4`, `actions.py` dispatches tasks to the handlers, `client.py` and `snapshot.py` read `warmup` and `recognize`'s stage times, and `firmware_update.py` and `nl_search_socket.py` use `common`'s callback headers |
| `protocol` | `core`, `ai`, `ai/handlers`, `host` | `webui`, `targets`, `orchestrator`, `library` | none |
| `host` | `core` | everything else | none |
| `library` | `core`, `targets.envfile` | `protocol`, `ai` | `converter.py` imports `core.config` only inside a function, so the converter image runs it with the standard library alone |
| `targets` | `core`, `host.runtime_snapshot` | `protocol`, `ai`, `orchestrator`, `webui` | none |
| `orchestrator` | `core`, `host`, `targets`, `library` | `protocol`, `ai`, `webui` | none; `library` supplies the installed model choices for `settings.get` |
| `webui` | `core`, `host`, `ai.cloud`, `library`, `orchestrator`, `targets` | `protocol` | none: the web console learns about the running core only from files (`runtime.json`, `activity.jsonl`) |
| `run_all.py` | `core`, `targets` | everything else | none |

No two packages import each other, and no handler imports the module that dispatches to it.
Three cycles stay inside one package; the checker lists them (`KNOWN_CYCLES`) and fails on any
other:

- `targets/__init__.py` imports `docker`, `launchd`, `services` and `systemd`, which import the
  package for its shared helpers. They use those helpers only when called, after the package has
  loaded.
- `ai/ram_tagger.py` imports `lpr` and `package_detect` inside the functions that need them; both
  import `ram_tagger`.
- `core/config.py` imports `core/state.py` inside `state_dir_path`; `state.py` imports `config`.

Outside the package: `tools/` imports `diykey` (`gen_env_examples.py`, the converter's
`run_job.py`, `export_osnet.py`), never the reverse. Nothing imports `deploy/`. Tests read
`deploy/` and `tools/` files by path (the settings check, the Dockerfile's plate-model names,
the hybrid PostgreSQL image, the converter) and skip those checks when the folders are absent.

## 3. Processes

`diykey/run_all.py` is the only entry point a runtime starts. Units, plists and Docker's `CMD`
run it by path; it puts the repository root on `PYTHONPATH` for every child. From the repository
root, `python -m diykey` (`diykey/__main__.py`) runs it as well. It needs root on
Linux (interface binding, macvlan); on macOS it can run without root but then binds the wildcard
address.

At start it:

1. In a container, takes the web console's settings from the mounted `diykey.env`.
2. Resolves the interface, MAC (Ubiquiti OUI `FC:EC:DA` plus the interface's last three
   bytes unless given), the bind address (the interface's own IP, so instances can share a host)
   and the state folder. A pre-v2 state folder inside the checkout is moved once
   (`core/state.py`, which leaves `MOVED.txt` behind).
3. Pins the firmware version a new instance reports (`core/fw_release.py`).
4. Starts the parts below, each as `python -m diykey.<module>` with the same identity
   arguments.

| Part | Module | Required | Notes |
|---|---|---|---|
| Discovery | `diykey.protocol.discovery` | yes | UBNT discovery responder, UDP/10001 |
| Adoption API | `diykey.protocol.adopt_http` | yes | HTTPS :8080 |
| Key core | `diykey.protocol.ucp4.client` | yes | ucp4 to the console, the nl-search socket, the task queue, the models; also runs the rerank server on `127.0.0.1:8123` in a thread, and serves the loaded detector on the local modeld socket when `DIYKEY_MODELD_SOCKET` is set |
| Orchestrator reporter | `diykey.orchestrator.reporter` | no | Off with `DIYKEY_ORCHESTRATOR=0`; idles until configured |
| Web console | `diykey.webui.server` | no | `127.0.0.1:8091` by default (`DIYKEY_WEBUI_BIND`, `DIYKEY_WEBUI_PORT`); off with `DIYKEY_WEBUI=0` |

If a required part exits, `run_all.py` stops the rest and exits 1, so the runtime's supervisor
restarts the whole key. An optional part's exit is logged and the key keeps running. Any part
can be run by hand the same way, for example `python -m diykey.webui.server --state-dir <dir>`.

Restarts:

- **Protect's `reboot` RPC and a simulated firmware update:** the core exits with a
  non-zero code (`protocol/ucp4/state.py`), `run_all.py` exits 1, and the runtime starts it again.
- **The web console's Restart** (and the orchestrator's `settings.restart`) go through
  `targets.restart()`: on Docker it sends `SIGHUP` to `run_all.py`, which stops every part and
  re-executes itself with its original environment plus the console-editable settings from the
  mounted file; on systemd it runs `systemctl restart <unit>`; on launchd it touches the
  instance's `restart` file, which the wrapper watches; standalone it can only tell the user to
  restart the process.

Not started by `run_all.py`: PostgreSQL (each runtime runs its own, section 7), the optional model
servers for AI Summary and speech to text (OpenVINO Model Server in Docker, or any
OpenAI-compatible endpoint), and the model converter (section 8).

## 4. Runtimes

`targets.detect()` decides which runtime a key is on: Docker when `/.dockerenv` exists or
`DIYKEY_CONTAINER=1`, launchd on macOS, systemd when the process sits in a `diy-key-instance-*`
unit (or `DIYKEY_UNIT` names one), otherwise standalone. `targets.apply_info()` tells the web
console when a saved setting takes effect and what a restart runs.

| Runtime | Installed with | State folder | `diykey.env` | Saved settings apply |
|---|---|---|---|---|
| Docker | `cd deploy/docker && docker compose up -d --build` | the `state` volume at `/state` | `deploy/docker/diykey.env`, mounted at `/config/diykey.env` (`DIYKEY_ENV_FILE`); compose variables in `deploy/docker/.env` | Web console restart (`SIGHUP` to `run_all.py`) for console-editable settings; anything else, or `.env`, on `docker compose up -d` |
| Linux systemd | `sudo venv/bin/python diykey/core/instance_manager.py create <name>` | `/var/lib/diy-key/<name>/`; registry `/var/lib/diy-key/registry.json` | `/var/lib/diy-key/<name>/diykey.env`, the unit's optional `EnvironmentFile` | `systemctl restart diy-key-instance-<name>` (the web console runs it) |
| macOS launchd | `sudo DIYKEY_INSTANCE=<name> deploy/macos/launchd.sh install` | `~/.diy-key/<name>/state/` | `~/.diy-key/<name>/diykey.env` | `touch ~/.diy-key/<name>/restart` (the web console does it) |
| Standalone (Linux) | `sudo venv/bin/python diykey/run_all.py ...` | `/var/lib/diy-key/default` as root, else `~/.diy-key/default/state`; or `--state-dir` | `<state folder>/diykey.env`, written by the web console but not loaded by `run_all.py` | Load the environment and restart the process yourself |

Per runtime:

- **Docker** (`deploy/docker/`). `compose.yaml` runs three services: `net` holds the key's own
  LAN address and MAC on a macvlan network; `diykey` and `postgres` join its network namespace.
  `net` also joins `diy-inference`, where `compose.inference.yaml`'s detector service answers;
  `compose.all.yaml` includes both files. The inference container also runs the model converter
  the web console queues. Overlays add the Intel GPU
  (`compose.igpu.yaml`), the NPU (`compose.npu.yaml`), AI Summary (`compose.vlm.yaml`), speech to
  text (`compose.stt.yaml`) and Deep Analysis search (`compose.session-search.yaml`); the model
  servers' graphs are in `deploy/docker/vlm/`, `deploy/docker/stt/` and
  `deploy/docker/stt-cpu/`. Local files that stay out of git live next to the compose files:
  `.env`, `diykey.env`, `pg_superuser.secret`, `models/`, `models-lib/`, `pg-ssl/`. The container
  never gets the Docker socket, so the key cannot recreate itself.
- **Linux systemd** (`diykey/targets/systemd.py`). One unit per instance,
  `diy-key-instance-<name>.service`, on its own macvlan sub-interface with its own MAC and DHCP
  lease or static address. Commands: `create`, `destroy`, `refresh`, `list`. The MAC, device ID
  and the interpreter that ran `create` are kept in the registry; `refresh` rewrites the unit
  with them (`--python` changes the interpreter).
  `deploy/linux/diykey.env.example` is the settings template.
- **macOS launchd** (`deploy/macos/`). `launchd.sh` installs a root daemon
  (`local.diykey.<instance>`) that runs `service.sh`. The wrapper reads `diykey.env`, adds the
  instance's address as an interface alias, starts the instance's PostgreSQL, runs `run_all.py`
  from the checkout's `venv/`, sends output through `log_writer.py` to `logs/diykey.log`, and
  restarts everything when the `restart` file changes. `paths.sh` is the single description of
  the instance folder (`diykey.env`, `state/`, `pg/`, `logs/`, `restart`, `service.pid`);
  `diykey/targets/launchd.py` holds the same layout for Python. `pg_init.sh` creates the instance
  database once.
- **Standalone.** For development and one-off runs. Everything works except automatic restarts.

## 5. Settings

Two layers, in this order (later wins): `diykey/diykey.cfg` (identity, network, console address,
logging), then `DIYKEY_*` environment variables, then command-line flags. Each runtime fills the
environment from its `diykey.env` (section 4). Identity (`DIYKEY_MAC`, `DIYKEY_DEVICE_ID`) must
not change once adopted: Protect would see a new device.

Two modules describe the settings:

- **`diykey/core/env_reference.py`: every user-facing setting**, once. `SECTIONS` groups `key()`
  entries; each has an example value, optional per-runtime values, the runtimes it applies to
  (`docker`, `linux`, `macos`), which examples set it uncommented, help text and a `local_only`
  mark. It also lists `INTERNAL` names (set by the image, compose, `run_all.py` or the macOS
  wrapper, not by users), `COMPOSE` names (variables of `deploy/docker/.env`), `RENAMED` names
  and the scene-memory thresholds read by prefix (`DIYKEY_SCENE_`).
- **`diykey/core/env_schema.py`: what the web console may edit**, a subset. `MODULES` (one per
  AI feature, with its settings, devices and readiness check) and `SYSTEM` build `SETTINGS`: each
  key's type, limits and choices. The env writer (`targets/envfile.py`) validates every write
  against it, so a browser cannot add a key or write a value one runtime's parser would read
  differently. Values are written plain and unquoted; comments and unknown keys stay where they
  are, and each edit keeps a timestamped `.bak-*` copy.

Generated files. `python3 tools/gen_env_examples.py` writes, from `env_reference.py` (and the
help text in `env_schema.py`):

- `deploy/docker/diykey.env.example`
- `deploy/linux/diykey.env.example`
- `deploy/macos/diykey.env.example`
- `docs/reference/settings.md`

Never edit those four by hand. `--check` lists stale files without writing.

The guard test (`TestSettingsReference` in `diykey/tests/test_env_schema.py`) fails when:

- any `.py` or `.sh` file under `diykey/` (tests excluded) names a `DIYKEY_*` variable that is in
  none of `KEYS`, `INTERNAL` or `COMPOSE`;
- a setting in `env_schema.SETTINGS` is missing from `env_reference.py`;
- the generated files differ from what the generator would write.

So adding a setting means: read it in the code, add it to `env_reference.py` (and to
`env_schema.py` if the web console should edit it), run the generator.

Renamed keys. `DIY_ORCHESTRATOR_*` became `DIYKEY_ORCHESTRATOR_*` (`ENDPOINT`, `KEY`,
`CONTROL_KEY`, `INTERVAL`, `CA`, `COMMANDS_ENDPOINT`, `ALLOW_HTTP`). `orchestrator/client.py`
still reads an old name and logs a warning once; `docs/reference/settings.md` lists them.

Local-only keys. `DIYKEY_VLM`, `DIYKEY_VLM_URL`, `DIYKEY_VLM_API_KEY`, `DIYKEY_STT`,
`DIYKEY_STT_URL`, `DIYKEY_STT_API_KEY` and `DIYKEY_STT_CAMERAS` decide where VLM/cloud API
requests and audio go, so the orchestrator's `settings.set` refuses them
(`env_reference.LOCAL_ONLY`, checked in `orchestrator/control.py`). Only someone at the key's
own web console or its `diykey.env` can change them. `DIYKEY_VLM_URL` and `DIYKEY_STT_URL` take
plain `http://` only for a host on the user's own network (`core/urls.py`, as the cloud consent
does), and the key follows no redirect from them. The shared-inference settings (`DIYKEY_MODELD_*`,
`DIYKEY_FACE_*`, `DIYKEY_LPR_*` endpoints, tokens, modes and fallbacks) are managed from the
orchestrator deployment Models editor; those URLs follow the same HTTPS/private-HTTP and
no-redirect rules.

Settings that are not in `diykey.env`: which cameras may go to which cloud service
(`<state>/cloud.json`), orchestrator endpoint and keys (`<state>/orchestrator.json`, which wins
over the environment) and camera names (`<state>/cameras.json`). These are read on each use, so
changing them needs no restart.

## 6. The protocol at a glance

Facts below come from Protect's code and live captures; `AGENTS.md` has the details and sources.

### Ports

| Where | Port | What |
|---|---|---|
| key | UDP 10001 | Discovery (`protocol/discovery.py`) |
| key | TCP 8080 | Adoption API, HTTPS (`protocol/adopt_http.py`) |
| key | TCP 5432 | The key's PostgreSQL; Protect connects as `unifi-protect` |
| key, loopback | 8123 | Rerank server for Protect's `rerank()` (`ai/rerank_server.py`) |
| key, loopback | 8091 | Web console |
| console | 7442 | ucp4 WebSocket (mTLS) |
| console | 7443 | nl-search WebSocket, `wss://<console>:7443/wss/nl-search/v1` |
| console | 7444 | Internal API: task inputs and result callbacks |

### Discovery and adoption

1. **Discovery.** Protect's UBNT discovery probe gets a TLV reply that mirrors the request's
   version and command; the platform TLV (`0x0C`) is `UP-AI-KEY`.
2. **Adoption.** Protect polls `GET /api/info` about every 60 s. Clicking Adopt sends
   `POST /api/adopt` with `hosts`, `token`, `protocol` and `consoleId`; `adopt_http.py` writes
   them to `adopt_state.json` atomically. The key's self-signed EC P-256 certificate
   (`server.crt`, `server.key`), made once, is pinned by the console and is also the client
   identity for every later connection.
3. **ucp4.** `protocol/ucp4/client.py` opens the mTLS WebSocket to `hosts[0]` (port 7442). Each
   frame holds records with an 8-byte header and a JSON or raw payload; a message is a head
   record (action, id, type) and a body record (`wire.py`). Without a token the key can still
   reconnect to the console address in `diykey.cfg`.
4. **nl-search.** While connected, `nl_search_socket.py` keeps the second socket open (header
   `x-ident`, subprotocol `ucp4`). While it is open, Find Anything queries come to the key
   instead of to a console-local AI controller.

### Protect's RPCs

`protocol/ucp4/actions.py` answers `getInfo` (type, sysid, version, MAC, `poeType: 802.3bt`,
`featureFlags`), `networkStatus` (`linkSpeedMbps`), `diskInfo` (`storageSize` as a string),
`systemMetrics` (CPU, GPU, Memory, PsqlUsage as fractions), `getTaskQueueInfo`,
`changeUserPassword` (applied to the PostgreSQL role), `changeAiInferAgentSettings`,
`changeDescribePrompts`, `firmwareState`, `updateFirmware`, `getSupportInfo`, `reboot`,
`factoryReset` and `restoreDefault` (both clear the adoption but keep the keypair and the
firmware version, then wait for a new adopt). A short list of firmware housekeeping actions is acked with
`{}`. Any other action gets error code -95, as the real firmware answers, so Protect never
believes an unimplemented feature worked.

Feature flags (`flags.py`) follow which features are switched on and can run on this host:
Protect offers a feature only when getInfo carries its flag. Protect sends its AI settings back
on every connect.

Firmware. Protect sends `updateFirmware {uri, md5, timeoutMs}` and waits for a reconnect that
reports the new version. `firmware_update.py` pins that version and restarts; `firmware.py` keeps
a copy of the offered file outside the repository (`DIYKEY_FW_DIR`). A new instance starts on the
latest public AI Key release (`core/fw_release.py`).

### AI tasks

| Protect sends | Handler (`diykey/ai/handlers/`) | Models (`diykey/ai/`) | Result |
|---|---|---|---|
| `recognizeKeyFrames` (video, image or images) | `recognize.py`, with `summary.py` for the AI Summary | `clip_fetch`, `ram_tagger`, `clip_embed`, `face_recog`, `lpr`, `vlm_describe` or `cloud/`, `scene_memory`, `package_detect` | Multipart POST to `resUrl`: JSON parts `ram`, `face`, `lpr` (all with the task's `eventId`) plus per-tracker JPEGs |
| `RequestAI` to `:7968/on_demand_inference` | `summary.py`, fast lane | `vlm_describe` | `{description}` |
| `RequestAI` to `:7968/describe` (Deep Analysis) | `describe.py` | `vlm_describe`, `e5_embed` | `{camera, event, pass, description, labels, descEmbedding, model}` to `/internal/aiprocessors/descriptions/<taskId>` |
| `RequestAI` to `:7445/generate-embeddings` | `describe.py` | `reid_model` | Re-ID vectors per object |
| `RequestAI` to `:7445/segment-video`, `:7445/segment` | `segment.py`, fast lane | shared tagger, `reid_model` | `{results}` |
| `RequestAI` to any other model | `protocol/ucp4/actions.py` | - | Logged and acknowledged, no result |
| `enhanceImage`, `enhanceImageGroup` | `enhance.py` | `face_enhance` | JPEG to `resUrl`; the original when enhancement gives nothing |
| `speechToText` | `speech.py` | `speech_to_text` | `{camera, event, stt: [{startMs, endMs, text}]}`, epoch ms |
| `NL_PARSE`, `IMAGE_SEARCH` on the nl-search socket | `protocol/ucp4/nl_search_socket.py` | `nl_search`, `clip_embed`, `e5_embed` | Reply on the socket: `keyTags`, `objectTypes`, time range, `txtEmbed` (768-d CLIP, or 384-d e5 when Protect asks for `multilingual-e5-small`) |
| `rerank()` from the key's PostgreSQL | - | `rerank_server`, `text_onnx` | `{scores}` as logits |

The `:7445` and `:7968` addresses in `RequestAI` name services on a real AI Key; the key routes
on the URL's ending and never listens on them. `warmup.py` loads the models at start; models
that reload in seconds (the VLM, MLX Whisper, face enhance) are dropped after `DIYKEY_IDLE_UNLOAD_MIN` unused.

Task queue (`protocol/ucp4/tasks.py`). Model work runs on `DIYKEY_TASK_WORKERS` workers from a
bounded queue; old tasks are dropped. Clips for queued events are prefetched. The on-demand
summary and the segment requests run on their own threads because Protect gives up on them after
15 s. Protect times out `generateDescription` and `generateEmbeddings` after
`featureFlags.deepTaskTimeoutMs` (3 min when unset) and every other AI task after 30 min.

Inputs and callbacks. Task inputs are console-relative URLs; the key fetches them and posts
results to `https://<console>:7444<resUrl>` with its device certificate and the headers
`x-ident` (MAC without separators), `x-type: UP-AI-KEY` and `x-sysid: 0xa5f0`
(`ai/handlers/common.py`). Video exports are asked for as `format=mp4` so ffmpeg can read them.

Console-side gates worth knowing: Face Enhance reaches the key only with
`faceEnhanceSettings.allCameras: true`; retroactive processing runs once per AI Key record.

## 7. Data the key keeps

### The state folder

One folder per instance (section 4). Losing `adopt_state.json`, `server.crt` or `server.key` means
adopting again; back the folder up.

| File | Written by | What it holds |
|---|---|---|
| `adopt_state.json` | `protocol/adopt_http.py` | Token, console hosts and console ID from adoption |
| `server.crt`, `server.key` | `protocol/adopt_http.py` | The device keypair the console pins (key 0600) |
| `fw_version.json` | `core/fw_release.py`, `protocol/ucp4/firmware_update.py` | The firmware version the key reports |
| `describe_prompts.json` | `protocol/ucp4/actions.py` (`changeDescribePrompts`) | Protect's Deep Analysis prompts |
| `runtime.json` | `protocol/ucp4/snapshot.py` via `host/runtime_snapshot.py` | Connection state, loaded models, queues and flags sent, for the web console and the reporter (0600, atomic) |
| `activity.jsonl` | `host/activity.py` | Bounded task log, one JSON object per line |
| `cameras.json` | `webui/cameras.py` (web console) | Camera names the user gave; Protect sends only IDs |
| `cloud.json` | `ai/cloud/consent.py` (web console) | Per service: which cameras may be sent, and its keys |
| `cloud-status.json`, `chatgpt-auth.json` | `ai/cloud/vision.py`, `ai/cloud/chatgpt_auth.py` | Last cloud result; ChatGPT sign-in tokens |
| `orchestrator.json`, `orchestrator-status.json` | `orchestrator/settings.py` | Orchestrator endpoint and keys (0600); last report |
| `orchestrator-commands.json` | `orchestrator/control.py` | Commands already seen, so a redelivery is not run twice |
| `webui-token` | `webui/server.py` | The web console's write token (0600), unless `DIYKEY_WEBUI_TOKEN` is set |
| `scene_memory/`, `package_memory/` | `ai/scene_memory.py`, `ai/package_detect.py` | Per-camera memory of what is always in view, and parcels already reported |
| `plate_memory.json` | `ai/plate_memory.py` | Plates the key has sent: how often, when, and where each camera last saw them (bounded, atomic) |
| `clips/` | `ai/clip_fetch.py` and the handlers | Recent task clips and frames; pruned |
| `convert-jobs/`, `models/` | `library/converter.py`, `library/store.py` | Converter jobs and the model library, outside Docker (Docker uses `/convert-jobs` and `/models-lib`) |
| `MOVED.txt` | `core/state.py` | Left in a pre-v2 folder after the one-time move; points at the new one |

### PostgreSQL

A real AI Key carries a PostgreSQL that Protect uses for search, and so does every DIY-Key
instance: Docker's `postgres` service (pgvector image, or the hybrid image from
`deploy/postgres/postgres-hybrid/` for Deep Analysis search), the host's PostgreSQL on Linux, a
per-instance cluster in `~/.diy-key/<name>/pg/` on macOS. `deploy/postgres/init.sql` is the one
bootstrap: role and database `unifi-protect` (superuser, the real device's default password) and
`pg_freespacemap`. Docker mounts it; `deploy/macos/pg_init.sh` runs it; the Linux guide creates
the same objects.

Protect connects to `:5432` once ucp4 is up, migrates its own AI-result schema, and rotates the
password with `changeUserPassword`, which the key applies over the local socket. Before each ucp4
connection `host/pg_access.py` makes sure the console's address is admitted and that Protect can
log in; only the console may connect over TCP, and only with SSL. What Protect keeps there:

- `ramDetections`: one row per tagged object with its 768-d CLIP `imgEmbed` (pgvector), written
  only for objects whose result carries `thumbnailTags` with `trackerID` and `keyMomentMs`. Find
  Anything searches these rows by cosine distance.
- Deep Analysis session search: a 384-d `descEmbedding` per session, BM25 objects
  (`vchord_bm25`, `pg_tokenizer`) and a `plpython3u` `rerank()` that calls `127.0.0.1:8123`.

Event-level tags and descriptions go to the console's own database, not the key's.
`host/pg_usage.py` samples how full the database is for `systemMetrics`' `PsqlUsage`; Protect
trims search rows when it reaches 80 % of `DIYKEY_PSQL_BUDGET_GB`.

## 8. Testing and shipping

### Install and test

```bash
python3 -m venv venv && venv/bin/pip install -c deploy/constraints.txt -e ".[lpr]"     # add clip, clip-openvino, vlm, openvino
PYTHONDONTWRITEBYTECODE=1 venv/bin/python -m unittest discover -s diykey/tests -t .    # from the repository root
docker build -f deploy/docker/Dockerfile --target test .     # the same tests on the image's dependencies
```

Python 3.11 or later. Extras: `clip` (torch and open_clip), `clip-openvino` (CLIP from the
OpenVINO export, no torch), `lpr`, `vlm` (transformers), `openvino` (Intel GPU and NPU). Tests use fakes and
tiny generated models; none needs a network, a console or real model weights. New pure logic gets
tests.

### The Docker image

`deploy/docker/Dockerfile`, built from the repository root (`docker build -f
deploy/docker/Dockerfile -t diy-key .`; compose does the same). `Dockerfile.dockerignore` lets in
only `diykey/`, `pyproject.toml`, `tools/` and `deploy/`, and keeps out state, keys, local
settings, secrets and model files. Stages:

| Stage | Contents |
|---|---|
| `export-tools` | torch (CPU) and the export requirements, plus a separate venv for the CLIP exporter |
| `models` | Runs the exporters: YOLOv9 detector and OSNet re-ID always; RAM++, CLIP, GFPGAN and OWLv2 when `WITH_RAM_PLUS`, `WITH_CLIP` (default on), `WITH_FACE_ENHANCE`, `WITH_PACKAGE` are 1 |
| `converter` | `export-tools` plus `tools/model_export/run_job.py` and the two package modules it needs; the inference image copies its RKNN venv |
| `base-cpu`, `base-openvino`, `deps` | Python slim with ffmpeg, psql and openssl; the requirements from `pyproject.toml` via `tools/requirements.py`; plate models checked against `diykey/lpr-models.sha256`; YuNet and SFace face models with pinned sha256; with `ACCEL=openvino`, Intel's GPU and NPU runtime |
| `test` | `deps` plus `diykey/`, `tools/`, `deploy/` and `pyproject.toml`; runs the unit tests, including the checks that read `tools/` and `deploy/`. Not built by default |
| runtime (last) | `deps`, the package without `tests/` at `/opt/diy-key/diykey`, the exported models in `models/`, `image.env` (the image's own `DIYKEY_*` values, which a cleared setting returns to), `VOLUME /state`, `CMD python run_all.py --state-dir /state` |

The runtime image has no tests, no `tools/`, no `deploy/` and never `ram_tags.csv`: that is
Ubiquiti's file, mounted by the user under `/models`.

### Models

- **Export** (`tools/model_export/`, documented in its `README.md`). One script per model that is
  not published in the form the key loads: `export_yolov9.py`, `export_ram_plus.py`,
  `export_clip.py`, `export_osnet.py`, `export_gfpgan.py`, `export_face.py`, `export_owlv2.py`.
  Each pins its source, checks every download's sha256, exports, and checks the result before
  writing. Most need torch; `export_face.py` only downloads. They run in their own venv or the
  Docker build, never in the key.
- **The converter** (`tools/model_export/run_job.py`). The web console cannot run exporters; it
  writes a job folder (`job.json`, then `status.json` and `log.txt` from the converter, `cancel`
  to stop; protocol in `diykey/library/converter.py`). The converter takes the oldest queued job, runs
  its exporter under `nice -n 15` with at most 8 threads, and installs the result into the model
  library with a `model.json`. It heartbeats `converter.json` so the console can say when none is
  running. In Docker the inference container starts it; elsewhere, run it from the export venv.
- **Fetch scripts** (`tools/fetch/`). `fetch-vlm.sh`, `fetch-stt.sh` and
  `fetch-session-search.sh` download already-published models for the Docker overlays at pinned
  revisions and check each file against the lists in `tools/fetch/vlm/`, `tools/fetch/stt/` and
  `tools/fetch/session-search/`. Output defaults to `deploy/docker/models/<model>`; files that
  already match are skipped.
- **The library** (`diykey/library/`). Built-in models from the image, plus one folder per
  imported or converted model with a `model.json`. `model_kinds.py` refuses an upload that does not
  match what its loader expects (ranks, dimensions, required files), without running it.

## 9. Conventions

- **Licence headers.** Every source file starts with `SPDX-License-Identifier:
  AGPL-3.0-or-later` in its comment syntax; Markdown files start with
  `<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->`. Generated files carry it too. Files
  that cannot hold a comment (JSON fixtures), checksum lists and third-party licence texts are
  exempt. Some contributor notes (`AGENTS.md`, `docs/explanation/future-backlog.md`,
  `docs/explanation/notes/memory-speed-2026-11.md`) and
  `diykey/diykey.cfg` still lack it; add it when you touch them.
- **Module docstrings** say why the module exists and cite where a protocol fact came from
  (Protect module, firmware file, live capture).
- **Logging.** Each module logs to `diykey.<part>` (`diykey.ucp4` for the ucp4 connection and the
  task handlers, `diykey.webui`, `diykey.pg`, `diykey.clip`, ...), the names
  `DIYKEY_DEBUG_LOGGERS` takes.
- **Comments** say why the code is the way it is, briefly. No history ("used to", "now"), no
  session notes, no stack traces or log dumps.
- **Docs are user guides.** They say how to use the key. Benchmarks, measurements and evidence go
  in pull request descriptions, not in `docs/`. Settings are linked to `docs/reference/settings.md`, never
  listed by hand.
- **Writing.** Plain, direct sentences in sentence case. No "successfully", no exclamation marks.
- **No vendor material.** Firmware, extracted packages, Protect's `service.js` or UI bundle,
  `ram_tags.csv` and model weights live outside the repository and are referenced by path or
  setting. `.gitignore` and the Docker ignore file keep model files, keys and certificates out.
- **No lab details.** No real IP addresses (use `192.0.2.x`), host names, console names, MAC
  addresses, serials or personal paths in code, docs or tests.
- **Tests and commits.** Unit tests pass before a change is shared. `main` must keep Docker,
  Linux and macOS working.

## 10. Bringing another project to this layout

1. **One package, one entry point.** Put the code under a single package with `__init__.py`
   everywhere and absolute imports. A supervisor (`run_all.py`) starts each part with
   `python -m <package>.<module>` and is the only file run by path.
2. **Split by what the code talks to.** `core/` (config, identity, settings schema),
   `protocol/` (the outside system), `ai/` or the domain logic (imports `core` only),
   `handlers/` (glue from protocol messages to domain logic), `host/` (the machine),
   `targets/` (runtimes), `webui/` (reads files, never imports `protocol/`).
3. **Check the import rules.** Grep for cross-package imports and write down every exception;
   move code until the list is short and each entry has a reason.
4. **Keep runtime knowledge in one package.** Detection, env file location and restart per
   runtime live in `targets/`; nothing else guesses.
5. **State outside the checkout.** `/var/lib/<project>/<instance>` on Linux, `~/.<project>/<instance>`
   on macOS, a volume in Docker. Move an old in-tree folder once and leave a note.
6. **One settings reference.** Every environment variable in one module, with help text and
   runtimes; generate the per-runtime examples and the settings doc from it; add a test that fails
   when the code reads an unlisted name or a generated file is stale.
7. **One dependency list.** `pyproject.toml` with extras per optional stack; the Dockerfile reads
   it through a small script so code changes don't reinstall dependencies.
8. **Separate deploy from tools.** `deploy/<runtime>/` holds what installs and starts the
   service; `tools/` holds build and developer helpers. Neither is imported by the package.
9. **Docker stages.** A `test` target that runs the unit tests, a runtime image without tests or
   tools, and models built or fetched with pinned versions and checksums.
10. **Headers and docs.** SPDX header on every file; docs as user guides; no vendor material or
    lab details in the repository.
