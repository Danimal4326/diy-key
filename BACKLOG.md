<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# DIY-Key backlog

Open work, for every runtime. Newest first within each section. Longer-term work is in [docs/explanation/future-backlog.md](docs/explanation/future-backlog.md).

## Next session

- **`systemMetrics` omits `curTops`**: aikey-fw 2.2.8 `aikey_monitor.py` sends it alongside
  CPU/GPU/Memory/PsqlUsage (PsqlUsage is in, `host/pg_usage.py`). It is a derived GPU/CPU figure;
  `protocol/ucp4/flags.py` already has each feature's TOPS (`AI_FEATURE_TOPS`).

## Investigate

- **Person re-ID matches are poor**: search works (open a recording, overlay menu -> ReID, pause,
  tap a person), but the key embeds the box crop with its background rather than the firmware's
  silhouette, Protect's cutoff is loose (`minSimilarity = 100 - (20 + sensitivity/10)`), and IR
  crops match badly. Measure OSNet same/different-person scores on stored rows.
- **Deep mode sends no describe requests** (a test Mac, deep mode on in Protect from
  2026-11-16 21:40): in 36 h no `RequestAI` to `:7968/describe` or `:7445/generate-embeddings`, so
  `DIYKEY_DESCRIBE_ATTRS` never runs. Protect has never sent `changeDescribePrompts` either
  (no `state/describe_prompts.json`, checked 2026-11-18), so it seems not to treat this AI Key as
  deep-capable. Find in Protect's code what gates both (`getInfo` feature flag or capability,
  camera setting, event type?). Until then no attribute labels reach Protect (species, carrying,
  ageRange, ...); species still goes out as an object tag.
  Gate (Protect extract, 2026-11-18): the key must report `featureFlags.aiMode: "deep"` in
  `getInfo`. Both `changeDescribePrompts` and the describe dispatch (`isDeepMode`) check it.
  Protect sets it with `changeAiInferAgentSettings {modelMode: "deep"}` only if the NVR has
  `aiFeatureSettings.deepUnderstandingSettings.enabled` and the key advertises
  `supportDeepMode`/`supportVlm` (Protect 7.3.70; 7.4.114 keeps the same gate: the `aiMode`
  device attribute, set by `changeAiInferAgentSettings {modelMode}`). DIY-Key advertises them only with
  `DIYKEY_DEEP_MODE=1` and a working `DIYKEY_VLM`. Check on the test Mac:
  `grep -o "'supportDeepMode': [A-Za-z]*\|'aiMode': '[a-z]*'" logs/diykey.log | sort | uniq -c`
  and for `modelMode` in `changeAiInferAgentSettings`. A second test instance logs only
  `aiMode: basic`.
- **Session search needs e5** (2026-11-18, built, not live-checked): Protect's session search
  encodes the query with `NL_PARSE {model: multilingual-e5-small}` and drops any reply that isn't
  that model at 384-d (`encodeSessionSearchQuery`, Protect 7.3.74 and 7.4.114). DIY-Key answered with CLIP, so `/detection-sessions/search`
  returned `{"sessions":[]}`. `DIYKEY_E5_MODEL` (an ONNX model folder) now answers e5 queries and
  adds e5 `descEmbedding` to describe replies. Sessions described before it have no vector. The
  session-search UI is also gated on an owner email ending `@ui.com`/`@ubnt.com` (`isInternalOwner`); the server isn't.
  The VLM labels include junk (`accessory:none`, `accessory:red scarf`) to filter.
- **`segment-video` is ack-only**: Protect sends `RequestAI` `:7445/segment-video` {cameraId,
  timestamp, videoUrl (10 s ubv export)} with a `camera-upload` resUrl; 13 since 2026-11-16 on
  one camera, before deep mode was on. We reply `{}` and upload nothing. Find what it is for
  (Locate? tap-to-select?) and what the upload should hold.
- **Summary subject**: the VLM describes parked cars as part of the action ("passing by a red
  car"). Try a snapshot with the triggering object outlined (magenta, thin; prompt names the
  outline), offline on saved clips first, plain vs boxed side by side.
- **Brand search** ("rogers van", live 2026-11-11): CLIP can't read logos at 224 px, so the word
  only lowers similarity (51 %, rank 439 of 1,188; "red van" ranks it 2nd). Option: OCR on the
  object's crop, blended into the stored embedding like the tag blend. Small VLMs invent car
  makes, so don't take brands from the summary alone.
- **Keep a small crop JPEG per stored object**, so a search miss can be checked after the clip
  is gone.
- **Memory on 16 GB Macs**: applied on a test Mac 2026-11-10 (`DIYKEY_FACE_ENHANCE_PROVIDER=mlprogram`,
  `DIYKEY_CLIP_FP16=1`, `DIYKEY_VLM_MODEL=mlx-community/InternVL3_5-1B-4bit`): warm-up 13.1 GB ->
  5.0 GB, swap stopped growing. With `DIYKEY_TASK_WORKERS=2` (2026-11-11): median 8.3 s/event,
  p90 queue wait 2 ms (was up to 899 s), no drops. Details:
  [docs/explanation/notes/memory-speed-2026-11.md](docs/explanation/notes/memory-speed-2026-11.md). Open:
  - Make MLProgram GFPGAN and FP16 CLIP the macOS defaults now they've run for days.
  - RAM++ is 1.2-3 s per call and 2-3 calls per event, the biggest stage: try one frame, or FP16
    (the AI Key's tagger runs FP16).
  - RAM++ compile on restart: 6.5-8 min cold, ~90 s once CoreML has cached it (2026-11-11).
  - Summaries take 5-8 s here vs 1.25 s on a faster test Mac; try a single 448 px frame (the firmware uses
    one 448 tile).
  - The `transformers` VLM backend is broken on transformers 5.x (`all_tied_weights_keys`, no
    `einops`).
- **Slow clip downloads** come from the console (memory/CPU, Network app, tshark), not from mp4
  vs ubv or parallel fetches (measured on a test Mac and the console, 2026-11-10). Prefetch hides most of
  it; nothing to fix on our side unless it gets worse.
- **`X-Token` re-sent after every restart**: `used_tokens` is per process, so a fresh start sends
  the old single-use token again. The console still accepts the connection; check whether it
  should only be sent before adoption completes.
- **Retroactive processing is one-shot**: Protect only starts it from `not_started`. Re-adopting
  resets it; decide whether a documented re-adopt is enough.

## Verify live

- The `carrying:package` describe label (a person frame with a package tag) in Find Anything.
- `speechToText` on a real speech event, and the firmware's signal-to-noise and
  language-confidence (0.75) gates, which the key does not apply yet.
- `NL_PARSE` plurals and the firmware word linker (`DIYKEY_WORD_LINKER`, on a test Mac
  since 2026-11-11): search "trees" / "pickup" and check the log line `nl-search word linker: ... words`.
- `IMAGE_SEARCH`, and whether the 0.1 tag blend holds up with many rows and daytime crops.
- Description colour from the tracked vehicle's crop: a car passing a parked red car should no
  longer read "Red car, ...".
- `thumbnailTags` rows for image (retroactive) tasks, not just video tasks.

## Build

Gaps against a generic AI Key feature list (2026-11-12). That list is not from Protect or the
firmware: confirm each field and action from Protect's code or a live capture before building.

- **Describe labels: built 2026-11-16, not live-checked.** Tags -> key:value labels
  (`ram_tagger.describe_labels`: gender, clothingType, upper/lowerClothingColor, accessory,
  vehicleType + color, species, carrying:package). `changeDescribePrompts` is stored
  (`state/describe_prompts.json`, hash echoed as `featureFlags.describeConfigHash`, cleared on
  factory reset); with `DIYKEY_DESCRIBE_ATTRS=1` deep describe runs Protect's prompt for the
  frame's main person/vehicle/animal on its crop (+15 % margin) and sends the reply's labels
  first. Protect does send changeDescribePrompts to a key in deep mode, and resends it until
  `getInfo` reports its hash (reconcileAiKeyConfig, Protect 7.3.74 and 7.4.114; log "changeDescribePrompts:
  stored N bytes"). To verify live: how good InternVL3.5-1B's JSON is ("describe
  attributes (person): [...]" vs the "VLM attributes (person): ...; no labels" warning), and
  the extra seconds per describe.
  Still missing: footwear (Protect drops it); vehicleBrand/Model/Year (the VLM path drops
  them unless DIYKEY_VLM_VEHICLE_DETAIL=1: a 2B model guesses them).
- **Support bundle**: `getSupportInfo` is ack-only. Return a bundle with our logs, queue stats and
  warm-up timings, in whatever shape Protect expects.
- **`RequestTts`** is ack-only; the firmware ships `ui-tts-agent`. Find what Protect uses it for.
- **Throughput test**: target ~1,000 detections/hour; the most seen live is ~150/hour. Replay saved
  clips as a synthetic burst to find the ceiling with 2 workers.
- **Callback reconciliation**: after a result POST, confirm Protect stored it (e.g. the
  `ramDetections` row for each `thumbnailTags` object), not just HTTP 200; log mismatches.
- **PPE (`ppe_mlabel`) gets no answer** (2026-11-16, Protect 7.3.70 DS + AI Key 2.2.8
  firmware; not rechecked on 7.4, whose DS is a separate binary). The key logs and
  acknowledges a `RequestAI` for it without posting a result; the real model is helmet/vest:
  - Protect's Rust DS (`src/services/ppe/service.rs`, `ppe.log`) batches per camera, captures a
    snapshot it serves at `/internal/ppe/snapshot/:token`, and injects `RequestAI` with
    `targetUri :7788/v1/models/ppe_mlabel/inference` and `resUrl` `/internal/ppe/result/:token`
    over the AI Key connection. "PPE result: empty (AI Key still accumulating)" is a normal
    reply; violations map to `missingHelmet` / `missingVest` / `missingSafetyGlasses`,
    alarm checkboxes "No Hard Hat" / "No Safety Vest".
  - AI Key 2.2.8 `ui-infer-gateway` (FastAPI on :7788, `models/ppe.py`, `config.yaml`):
    request `params.aggEvent[]` = `{eventId, cameraId, imageURL, objects:[{trackerId,
    coords:[x,y,w,h] 0-1000]}]}`; `ppe_mlabel.engine` (N,3,224,224) letterboxed, sigmoid over
    `[helmet, vest, is_full_body]`; a crop counts only if `is_full_body >= 0.28`, and an
    object is emitted after `agg_min_samples: 3` samples per (cameraId, trackerId), max
    aggregated. Reply `{model, action, inference_time_ms, result:[{eventId, cameraId,
    objects:[{trackerId, helmet, vest}]}]}` (scores 0-1; empty objects while accumulating).
  - Not live: no `ppe.log` on the console (no industrial camera, so the DS never sends).
  - To build: answer `ppe_mlabel` with that shape (needs a helmet/vest classifier, or the
    ONNX behind `ppe_mlabel.engine` if one can be found); test with a recorded request.

## Operations

- **Resource baseline, a 16 GB test Mac, 2026-11-16** (037486e, up 34 h, 2 task workers):
  - diy-key: 5.8 GB footprint, 55 CPU-min in 34 h (~2.7 % of a core on average, idle between
    events); 770 events (~22/h): total median 5.1 s, p90 11.3 s; queue wait median 0, p90 1 ms;
    tagging median 3.1 s; clip fetch wait median 2.2 s, p90 10.2 s (console side).
  - diy-port (ONVIF, same Mac): ~1 GB, ~100 % of a core steady: avclient 46 % plus 4 video
    ffmpeg ~12 % each (hw decode, 10 fps, JPEG/detect frames); the Go restreamer 8 %, 34 MB,
    plus 6 audio ffmpeg (AAC -> Opus) at 0.6 % each.
  - System (16 GB): load 2.5-4, 89 MB free, 5.5 GB compressed, swap 5.2 of 6.1 GB. An active
    Screen Sharing session costs ~90 % of a core (`screensharingd`) plus WindowServer ~35 %.
  - Memory is the limit for a second instance; CPU is not, unless diy-port grows.
- **Second instance for a separate console** (3 ONVIF cameras behind diy-port), on the same Mac:
  ~5.3 GB with every model; trim to ~2.5-4 GB (face, face enhance and LPR off, 1 task worker,
  VLM optional). Needs its own alias, MAC, device ID and PostgreSQL (`diykey_pg_init.sh`
  not yet run for real); launchd setup needs sudo.
- PostgreSQL statement logging is off (`log_statement = none`, checked 2026-11-16);
  `logs/postgres.log` is not rotated.
