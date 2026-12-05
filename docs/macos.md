# DIY-Key on macOS (Protect 7.3)

How to build, configure and run DIY-Key as an AI Key on a Mac with UniFi Protect 7.3.70. One
Mac can run several instances; each is an AI Key with its own IP address, identity, state and
PostgreSQL.

## What it does

| Protect feature | DIY-Key | Notes |
|---|---|---|
| Adoption, settings sync, firmware state | ✅ | `getInfo` advertises the AI Key feature flags (person re-ID, face, LPR, RAM, …) |
| Basic Understanding (`recognizeKeyFrames`) | ✅ | Clip fetched as MP4, frames tagged by a COCO ONNX detector, per-object CLIP embeddings |
| Retroactive processing | ✅ | Image tasks (`multipleImages`); one-shot per adoption |
| Second Stage Verification (`RequestAI`) | ✅ | Box (0–1000 `[x,y,w,h]`) matched against the detector. Protect sends it only for cameras on the AI Key's reverification list |
| Find Anything (typed search) | ✅ | The AI Key's nl-search WebSocket; CLIP ViT-L/14 text/image embeddings |
| Firmware update | Simulated | Real file stored, version pinned, nothing installed |
| Face / LPR / face enhancement / VLM descriptions | ✅ (models needed) | See the settings table below; each needs its model, and the VLM its `DIYKEY_VLM` backend |
| Speech-to-text | ✅ (server needed) | `DIYKEY_STT=openai` and a Whisper server with an OpenAI-compatible transcription endpoint; off by default |

## Prerequisites

```bash
brew install postgresql@17 pgvector ffmpeg python@3.14
```

- A COCO object detector exported to ONNX in the Ultralytics anchor-free layout
  (`[1, 84, N]` output), e.g. Frigate's `yolov9-s-320.onnx`; `scripts/model_export/` builds it
  (and the optional RAM++ model).
- Optional, for Find Anything: ~2 GB of disk for torch and the CLIP ViT-L/14 weights (downloaded
  from Hugging Face on first use).
- Optional, for query tags: Protect's `app/fixtures/ram_tags.csv` from your console's Protect
  install (`/usr/share/unifi-protect/app/fixtures/ram_tags.csv`).

## Build

From the repository root:

```bash
python3 -m venv venv
venv/bin/pip install -r diykey/requirements.txt
# Then only the optional stacks you use: requirements-clip.txt, requirements-lpr.txt,
# requirements-vlm.txt.
venv/bin/python -m unittest discover -s diykey/tests   # tests that need a model skip if it isn't installed
```

## Configure an instance

Everything for instance `<name>` lives in `~/.diy-key/<name>/` (see `scripts/diykey_paths.sh`):

```
diykey.env        settings (DIYKEY_* only)
state/            adopt state, server.crt/key (pinned by Protect), fw_version.json, clips/
pg/               the instance's PostgreSQL cluster
logs/             diykey.log (rotated), postgres.log
restart           touch to restart DIY-Key
```

1. **Pick a free IP** on the console's network and add it to the interface (not persistent):
   ```bash
   sudo ifconfig en0 alias 192.0.2.18 255.255.255.255
   ```
2. **Write `~/.diy-key/<name>/diykey.env`** from `scripts/diykey.env.example`: a new MAC
   (`FCECDA` + 6 random hex digits), device ID (`uuidgen | tr A-Z a-z`), the bind IP and
   the console address. Keep the identity fixed once adopted.
3. **Create the instance's PostgreSQL** (listens on the bind IP, admits only the console over SSL;
   each ucp4 connect moves that rule to the console being connected to, so a console that moves or
   re-adopts the key still gets in):
   ```bash
   DIYKEY_INSTANCE=<name> scripts/diykey_pg_init.sh
   ```

### Settings (`diykey.env`)

| Key | Purpose |
|---|---|
| `DIYKEY_IFACE`, `DIYKEY_MAC`, `DIYKEY_DEVICE_ID`, `DIYKEY_HOSTNAME` | Identity (required except hostname). A `DIYKEY_GUID` line is ignored: Protect looks up the AI Key's guid itself |
| `DIYKEY_BIND_IP` | The instance's own address: listeners, outbound ucp4 and nl-search, PostgreSQL |
| `DIYKEY_CONSOLE_HOST` | Console address for the tokenless reconnect. The PostgreSQL access rule follows the adopted console (`adopt_state.json` hosts), so it's only the starting rule |
| `DIYKEY_RAM_MODEL` | COCO ONNX detector for tags, verification and crops; also advertises Recognize Anything and retroactive processing. Unset = no RAM result |
| `DIYKEY_CLIP=1` | CLIP ViT-L/14 embeddings: per-object rows for search, query embeddings |
| `DIYKEY_CLIP_MODEL` | Directory with the OpenVINO export of the same CLIP (`manifest.json`, `clip-vit-l-14-{image,text}.xml/.bin`, `bpe_simple_vocab_16e6.txt.gz`): runs CLIP without torch and turns it on unless `DIYKEY_CLIP` is off. Needs `requirements-clip-openvino.txt` |
| `DIYKEY_CLIP_DEVICE` | OpenVINO device for `DIYKEY_CLIP_MODEL`: `CPU` (default) or `GPU` (Intel iGPU, low queue priority; falls back to CPU). `DIYKEY_CLIP_FP16=1` runs the GPU in f16: much faster, with search scores off by less than a point |
| `DIYKEY_FACE`, `DIYKEY_LPR`, `DIYKEY_FACE_ENHANCE` | Advertise face recognition, licence plates, face enhancement (on by default; `0` hides the capability) |
| `DIYKEY_VLM` | AI summary backend, `mlx`, `transformers` or `openai` (a VLM behind an OpenAI-compatible chat-completions endpoint); unset, `off` or `0` = not advertised |
| `DIYKEY_VLM_MODEL` | AI summary model: an mlx-community repo (`mlx`), a local InternVL2-style checkpoint path (`transformers`), or the model name the server expects (`openai`) |
| `DIYKEY_VLM_URL` | `openai` only: the full chat-completions URL, e.g. `http://127.0.0.1:8000/v3/chat/completions` (OpenVINO Model Server; most other servers use `/v1/chat/completions`). Each summary request may take `DIYKEY_VLM_TIMEOUT` seconds |
| `DIYKEY_VLM_TIMEOUT` | `openai` only: seconds one summary request may take, for an AI Summary and a deep-mode description alike (default 14). Raise it when your VLM server is slower; a summary opened in the app still has to arrive within Protect's 15 s |
| `DIYKEY_DESCRIBE_ATTRS` | `1` to answer Protect's own describe prompts (`changeDescribePrompts`) with the VLM in deep mode, on the crop of the session's main object (person, then vehicle, then animal, as Protect ranks them), adding attribute labels such as carry, mobility, ageRange, bodyStyle, vehicleUse. Placeholder answers (unknown, none) and values outside Protect's lists are dropped. Works with every `DIYKEY_VLM` backend (`mlx`, `transformers`, `openai`). Each description takes a few seconds longer; Protect still accepts it. Default off; a warning at start says when `DIYKEY_VLM` can't run it, and one per describe when the reply isn't usable JSON |
| `DIYKEY_VLM_ATTR_TIMEOUT` | `openai` only: seconds a describe-prompt request may take (default 20). These replies are longer than a summary. The request gets at most the time left before `DIYKEY_DESCRIBE_DEADLINE_S`, and is skipped (no labels) when less than 3 s remain |
| `DIYKEY_VLM_VEHICLE_DETAIL` | With `DIYKEY_DESCRIBE_ATTRS`: `1` to also keep the VLM's vehicle brand, model and year labels (`vehicleBrand`, `vehicleModel`, `vehicleYear`). Default off: a small VLM (around 2B) often gets them wrong, which puts wrong answers in search. Turn it on only with a model that reads them reliably. Vehicle type, colour, body style and use, and every person attribute, are always kept |
| `DIYKEY_STT` | Speech to text: `openai` sends each speech event's audio (16 kHz mono WAV) to a transcription server and posts the lines to Protect; unset, `off` or `0` = refused and not advertised. It writes what people say near the cameras into the console's database |
| `DIYKEY_STT_URL`, `DIYKEY_STT_MODEL` | The server's full transcription URL, e.g. `http://127.0.0.1:8001/v3/audio/transcriptions` (OpenVINO Model Server; most others `/v1/audio/transcriptions`), and the model name it expects. 300 s timeout. Without an `http(s)` URL, speech to text stays off and is not advertised |
| `DIYKEY_STT_CAMERAS` | Comma-separated Protect camera ids that may be transcribed; any other camera's task is refused before its audio is fetched. Unset = every camera Protect sends |
| `DIYKEY_STT_LANGUAGE` | ISO 639-1 code (`en`, `de`, ...) passed to the server; unset = the model detects the language |
| `DIYKEY_DEEP_MODE` | `1` (with `DIYKEY_VLM`) offers Deep Understanding to Protect. When it is on for the NVR, Protect turns RAM off on this key and asks it for descriptions instead; the key replies with a VLM description of a representative frame, `key:value` labels from the RAM tagger if `DIYKEY_RAM_MODEL` is set (gender, clothing colour, vehicle type, species, ... for the session's main object), and, with `DIYKEY_E5_MODEL`, the description's vector for Deep Analysis search. A vehicle session also gets a `color:` label from the vehicle's own crop (none at night), so a colour search such as "a white car" keeps to white cars. Deep mode's person re-ID tasks need `DIYKEY_REID_MODEL` and fail without it |
| `DIYKEY_DESCRIBE_DEADLINE_S` | Deep mode: seconds a description may take from when Protect asks for it, waiting behind other descriptions included, before the key reports it failed (default 170, 10 to 1800). Keep it under 180: Protect gives up on a description after 3 minutes |
| `DIYKEY_E5_MODEL` | Folder with multilingual-e5-small (`.onnx` + `tokenizer.json`, from `docker/fetch-session-search.sh`): the 384-d vectors Deep Analysis search uses for searches and descriptions. Unset = off (`DIYKEY_E5=1` alone only logs a warning). `DIYKEY_DESC_EMBED=0` keeps them off descriptions; `DIYKEY_E5_DEVICE` as in [models.md](models.md#deep-analysis-search) |
| `DIYKEY_RERANK_MODEL` | Folder with the reranker (ms-marco-MiniLM-L6-v2) that Protect's `rerank()` calls on `127.0.0.1:8123`; the first instance on the Mac to start serves all of them. Session search also needs PostgreSQL extensions that have no macOS packages (see Notes). `DIYKEY_RERANK_MIDPOINT`, `DIYKEY_RERANK_TEMPERATURE`, `DIYKEY_RERANK_DEVICE`: [models.md](models.md#deep-analysis-search) |
| `DIYKEY_FACE_MODELS` | Folder holding the YuNet and SFace `.onnx` files (default `<diykey>/models`) |
| `DIYKEY_FACE_ENHANCE_MODEL` | GFPGAN v1.3 ONNX for face enhancement; unset = the original face is uploaded. It also needs the YuNet file from `DIYKEY_FACE_MODELS` to line the face up; a face it cannot find goes back unchanged |
| `DIYKEY_FACE_ENHANCE_SCALE` | Size of the enhanced face as a multiple of Protect's crop, 1 to 4 (default 2, at most 1024 px a side). Night (black-and-white) faces stay black and white |
| `DIYKEY_LPR_OCR_MODEL`, `DIYKEY_LPR_DETECTOR_MODEL` | Plate OCR model (a fast-plate-ocr name, default `cct-s-v2-global-model`, or a local model folder) and plate detector name; see [models.md](models.md#licence-plates) |
| `DIYKEY_LPR_THRESH`, `DIYKEY_LPR_MIN_PX` | Plate-detector score floor (default 0.5) and minimum plate width in pixels (60) |
| `DIYKEY_LPR_OCR_MIN` | Lowest per-character OCR confidence a plate may have before it is dropped (default 0.4); stops unreadable plates (IR flare, blur) being sent |
| `DIYKEY_FACE_MIN_PX` | Narrowest face sent to Protect, in frame pixels (default 40; the camera-linked path keeps a 20 px floor) |
| `DIYKEY_FACE_MAX_ALIGN_RMS`, `DIYKEY_FACE_MAX_LANDMARK_ERR`, `DIYKEY_FACE_MIN_SHARPNESS` | Face quality gates: a face whose landmarks sit further from a frontal face than this, in pixels, on average (default 12) or at any one point (default 20) is not sent, nor one less sharp than 20. `0` turns that gate off. The defaults drop profiles and keep three-quarter views; raise the first two to keep more side views |
| `DIYKEY_REID_MODEL` | OSNet-AIN x1.0 MSMT17: person re-ID vectors and tap-to-find. The `.pth` checkpoint runs with torch (Apple GPU); an `.onnx` from `scripts/model_export/export_osnet.py` runs with onnxruntime on the CPU, no torch |
| `DIYKEY_REID_DEVICE` | With an `.onnx` re-ID model: `GPU` (Intel GPU) or `CPU-OV` runs it with OpenVINO in f32 (needs the `openvino` package); unset = onnxruntime, also the fallback if OpenVINO or the device is missing |
| `DIYKEY_PACKAGE_MODEL` | OWLv2 ONNX from `scripts/model_export/export_owlv2.py`: adds a package detection (tile, search row, AI Trigger "package") to events of the cameras in `DIYKEY_PACKAGE_CAMERAS`, once per delivery. Not Protect's own Package detection. Unset = off; see [docker.md](docker.md#package-detection) |
| `DIYKEY_PACKAGE_CAMERAS` | Comma-separated Protect camera ids package detection runs on; unset = none |
| `DIYKEY_PACKAGE_MIN`, `DIYKEY_PACKAGE_FRAMES` | Detector score a parcel needs (default 0.25; 0.1 more without RAM++) and how many of the event's last key frames are searched (default 2, a second or more each on the CPU) |
| `DIYKEY_PACKAGE_DEVICE` | `CPU-OV` or `GPU` runs the package model with OpenVINO (needs the `openvino` package); unset = onnxruntime on the CPU |
| `DIYKEY_TASK_WORKERS`, `DIYKEY_TASK_QUEUE_MAX`, `DIYKEY_TASK_DROP_AGE_S` | Task pool: workers (default 1), max queued (200; full = drop), max wait before discard (900 s) |
| `DIYKEY_PREFETCH_WORKERS` | Threads that download each event's clip and grab its frames as soon as the task arrives (default 2, `0` = off, download on the task worker). The task worker then only runs the models, so a slow download doesn't hold up the next event. In the timing line, `clip=`/`frames=` are then the prefetch times and `fetchwait=` is what the worker still waited |
| `DIYKEY_VLM_QUEUE` | `0` to write automatic summaries on the main task worker. Default on: they have their own queue and worker, so tags aren't held up |
| `DIYKEY_TRUST_CLAIMED_TYPE` | `1` to tag every object crop with the type Protect claims (person/vehicle/animal). Default off: with RAM++ loaded, a crop where neither COCO nor RAM++ sees that kind of object (and, for a vehicle, the camera gave no vehicle type) doesn't get the type as a tag, so alarm rules and tag search don't match a crack called "animal". Protect's own label for the object is unchanged |
| `DIYKEY_CLIP_VETO` | When Protect says "animal" but CLIP is at least this sure the crop is something else (a crack, stain, shadow, stump, bin, person, car...), the object loses its animal and species tags (default 0.9, `0` = off; needs `DIYKEY_CLIP=1`). Protect's own label is unchanged |
| `DIYKEY_VERIFY_OVERRIDE` | Second Stage Verification: the detector score at which another type replaces the camera's (default 0.8). Below it, or with nothing found, the detection is kept, as the firmware's verifier does |
| `DIYKEY_SPECIES_MIN_PX` | Animal crops keep RAM++'s species (cat, dog, deer...) so Find Anything can match them, but only when the event's whole frames name the same species. Without whole frames (retroactive image tasks), the crop's short side must reach this many pixels instead (default 160) |
| `DIYKEY_WORD_LINKER` | Optional path to the firmware's `ui_slm_word_linker.json` (ui-slm-runtime-engine, outside the repo): maps query words to RAM tags (`pickup` → truck) at weight ≥ 0.8. Regular plurals (`boxes` → box) work without it |
| `DIYKEY_RAM_TAGS` | Path to Protect's `ram_tags.csv` (query tags; otherwise a built-in list of names checked against it) |
| `DIYKEY_NL_SEARCH` | `0` to not open the nl-search connection (default on) |
| `DIYKEY_CLIP_TAG_BLEND` | Weight of the tag text blended into stored embeddings (default 0.1, 0 = off). The same vector feeds search and AI Key Advanced alarm scores: higher = more alarms fire on crops matching their tags, but wrong tags inflate scores too |
| `DIYKEY_VLM_EVENT_CONTEXT` | `0` to summarise the whole frame as the firmware does. Either way the frame is the firmware's key frame: the thumbnail whose objects' confidences sum highest. Default on: automatic summaries describe a crop 3x the box of a person on that frame, else its largest box (1.5x for a vehicle at the frame edge) and say what triggered the event |
| `DIYKEY_SCENE_MEMORY` | `1` to learn per camera what is always in the picture, so a parked car stops appearing in tags and summaries and changes get reported (default off; see below) |
| `DIYKEY_SCENE_VEHICLE_*`, `DIYKEY_SCENE_ANIMAL_*`, `DIYKEY_SCENE_PERSON_*` | Scene-memory thresholds, starting guesses: `_EVENTS` (3), `_MINUTES` (vehicle 30, others 10), `_IOU` (0.6, 0.2), `_SIM` (0.85, animal 0.75, person 0.7); animal and person also `_SCORE` (0.7, 0.6) and `_EXPIRE_MINUTES` (60, 15) |
| `DIYKEY_SCENE_FIXTURE_DAYS`, `_FIXTURE_EVENTS`, `_FIXTURE_IOU`, `_MISSING_EVENTS`, `_TRIGGER_OVERLAP`, `_APPEARANCE_WEIGHT`, `_KEEP_DAYS` | Same-look-and-spot age for a fixture (7 days, at least 7 events, IoU 0.6); events missing before a move is reported (2); overlap with the trigger box that isn't evidence (0.3); appearance weight for animals and people (0.75); how long unconfirmed objects are kept (3 days) |
| `DIYKEY_FW_VERSION`, `DIYKEY_DISCOVERY_FW_VERSION` | Firmware version to report, and discovery's long firmware string. Unset, a new instance asks Ubiquiti's firmware server for the latest AI Key release at its first start and keeps it (2.2.8 if the server can't be reached; the next start tries again). The version is kept in `state/fw_version.json`, which Protect's firmware updates then move; once that file exists, these settings no longer change it |
| `DIYKEY_FW_LOOKUP` | `0` to skip that lookup (offline installs) and start on the built-in version |
| `DIYKEY_FW_DIR`, `DIYKEY_FW_DOWNLOAD`, `DIYKEY_FAKE_UPDATE_S` | Where offered firmware is kept (default `~/.diy-key/firmware`), whether, and how long the fake install takes |
| `DIYKEY_PG`, `DIYKEY_PG_BIN` | `0` to run without the instance's PostgreSQL; Homebrew `postgresql@17` bin dir |
| `DIYKEY_PG_HBA_SYNC` | `0` to leave `pg_hba.conf` alone. The connect-time checks still run: rule present, file parses, PostgreSQL listening, and Protect opened a session within 3 minutes (log `pg-access`) |
| `DIYKEY_DEBUG`, `DIYKEY_DEBUG_LOGGERS`, `DIYKEY_LOG_MAX_MB`, `DIYKEY_LOG_KEEP` | Logging (`DIYKEY_DEBUG_LOGGERS`: comma list of loggers, e.g. `diykey.lpr`, at debug) |
| `DIYKEY_IDLE_UNLOAD_MIN` | Unload the VLM and face enhance after this many minutes unused; they reload in seconds on the next request, and an incoming event starts the VLM reload early. Off when unset. RAM++ and CLIP stay loaded: they are much slower to reload |

AI Key Advanced alarms (Alarm Manager rules with a natural-language sentence and a threshold) need
`DIYKEY_CLIP=1`, `DIYKEY_RAM_MODEL`, `DIYKEY_RAM_TAGS` and the nl-search connection; startup logs
one warning naming whatever is missing. Protect parses a rule's sentence once (at first use) and
caches the result (tags and text embedding) on the rule; a rule saved while these were missing may
keep an empty tag list and never fire, so recreate it after fixing them.

Scene memory (`DIYKEY_SCENE_MEMORY=1`) keeps `state/scene_memory/<camera>.json`. It needs
`DIYKEY_CLIP=1` for vehicles and animals and `DIYKEY_REID_MODEL` for people. It learns only from
frames at events, so a change is noticed at the next event, and a moved camera resets what it has
learned, reporting the old objects as gone once. People are never removed from tags, however long
they stay. A fixture (7 days unchanged) is ignored and dropped silently, so a car parked that long
no longer gets a "has moved" sentence. Delete a camera's file to start it over.

## Run

```bash
DIYKEY_INSTANCE=<name> scripts/diykey_service.sh      # in a terminal; Ctrl-C stops it and its PostgreSQL
touch ~/.diy-key/<name>/restart                        # restart with new code/settings
tail -f ~/.diy-key/<name>/logs/diykey.log
```

The service refuses to start until the bind IP is on the interface, starts the instance's
PostgreSQL, restarts DIY-Key if it exits, and exports the PostgreSQL socket so Protect's rotated
database password is applied. Then click **Adopt** on the AI Key in Protect.

That run lasts as long as its terminal. To keep an instance running, across reboots too, install
it as a root launchd daemon, which also adds the bind IP and starts PostgreSQL (as the owner of
`pg/`, since PostgreSQL refuses root). Stop any terminal run first:

```bash
sudo DIYKEY_INSTANCE=<name> scripts/macos_launchd.sh install
DIYKEY_INSTANCE=<name> scripts/macos_launchd.sh status
```

`touch ~/.diy-key/<name>/restart` still works without sudo; the script's header lists the rest.

## Local web UI

The console runs with the instance on `127.0.0.1:8091` by default. It writes
`~/.diy-key/<name>/diykey.env` and **Save and restart** touches
`~/.diy-key/<name>/restart`, which the wrapper watches; there is no privileged call. Logs come
from `~/.diy-key/<name>/logs/diykey.log`. Set `DIYKEY_WEBUI_BIND=<address>` and
`DIYKEY_WEBUI_ALLOW_REMOTE=1` in that env file to reach it from the LAN. See
[`webui.md`](webui.md).

## Check it works

- `logs/diykey.log`: `WSS CONNECTED`, `nl-search connected to wss://<console>:7443/wss/nl-search/v1`,
  and per event `clip for event …`, `event …: <description>`, `POST …/recognize-anything -> 200`.
- Search rows: `psql -h ~/.diy-key/<name>/pg -d unifi-protect -c 'select count(*) from "ramDetections"'`.
- Find Anything: `NL_PARSE '<query>' -> tags … types … embed 768` in the log. Protect caches each
  query's reply for 5 minutes (every repeat resets it), so use new wording after a change.
- On the console: `/srv/unifi-protect/logs/aiprocessors.log`, `aiprocessors.db.log`, `ds.log`.

## Move to another Mac

**New pairing** (a fresh AI Key on the console; e.g. moving to a replacement Mac):

1. In Protect, **Unadopt/Forget** the old AI Key while it is still online, then stop the old
   service (Ctrl-C in its terminal stops DIY-Key and its PostgreSQL). Nothing in
   `~/.diy-key/<name>/` needs to come along: a new pairing gets a new identity, cert and database.
2. On the new Mac: clone, check out `main`, install the prerequisites and build (above).
3. Copy the files that are not in the repo (vendor material or weights, never committed):
   - the detector ONNX (e.g. `yolov9-s-320.onnx`) → path in `DIYKEY_RAM_MODEL`;
   - Protect's `ram_tags.csv` → path in `DIYKEY_RAM_TAGS`;
   - optional: `~/.diy-key/firmware/` (only to skip re-downloading offered firmware);
   - the CLIP weights download again on first use (or copy `~/.cache/huggingface/hub/`).
4. Configure an instance (above) with a **new** MAC, device ID and a free IP; don't reuse
   the old identity, or the console may treat it as the old, pinned device.
5. Run, then adopt in Protect. Retroactive processing starts again for the new AI Key record.

**Same identity** (keep the adoption): stop the old instance, copy all of `~/.diy-key/<name>/`
(`state/` holds the cert Protect pinned, `pg/` the database Protect migrated), keep
`DIYKEY_BIND_IP` (Protect remembers the address) or update it in Protect, and fix the paths in
`diykey.env`.

## Notes

- Firmware Protect offers is kept in `~/.diy-key/firmware` with its md5; never commit vendor
  firmware. `<aikey-fw>/fetch.sh` (outside the repo) fetches any version from
  `fw-update.ui.com` the way Protect does.
- Deep Analysis search is supported in Docker only. Protect also needs VectorChord-bm25,
  pg_tokenizer and PL/Python in the instance's PostgreSQL, plus the e5 `tokenizer.json` at
  `/usr/local/lib/e5-small/`. The two extensions have no macOS builds; building them from
  source (Rust, cargo-pgrx) against Homebrew's `postgresql@17` is untested. Without them,
  setting `DIYKEY_E5_MODEL` and `DIYKEY_RERANK_MODEL` changes nothing you can see.
- PostgreSQL statement logging may be on for debugging:
  `psql -h ~/.diy-key/<name>/pg -d postgres -c "ALTER SYSTEM RESET log_statement" -c "SELECT pg_reload_conf()"`.
