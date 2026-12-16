<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Features

What each AI feature gives you in UniFi Protect, how to turn it on, and how to tell it works.
Written for Protect 7.4.114.

Each feature needs two things:

- **On the key**: the setting and model. The settings are listed in [settings.md](settings.md),
  how to set them per runtime in [docker.md](../how-to/docker.md), [linux.md](../how-to/linux.md) and
  [macos.md](../how-to/macos.md), and the models are in [models.md](models.md). A feature the key is not set up for is not offered to Protect, so its
  option stays greyed out. Face recognition, licence plates and Face Enhance are the exception:
  like a real AI Key, the key offers them unless set to `0`, and without their model their
  tasks fail.
- **In Protect**: the feature switched on for the cameras you want, in Protect's AI settings.
  Protect only sends the key work for those cameras.

After changing the key's settings, restart it (Docker: `docker compose up -d`, which recreates the
container with the new settings). After the key starts offering a new feature, reload Protect in
the browser, so the UI shows the option.

## At a glance

| Feature | What you get in Protect | Key setting |
|---|---|---|
| Object tags and descriptions | Tags and a short description on each event; tag search | `DIYKEY_RAM_MODEL` (`DIYKEY_RAM_PLUS_MODEL` for more tags) |
| Retroactive processing | Tags for recordings made before the key was adopted | `DIYKEY_RAM_MODEL` |
| Find Anything | Search events in plain words ("white van", "dog in the yard") | `DIYKEY_CLIP_MODEL` |
| Person re-ID | Tap a person to find the same person in other events | `DIYKEY_REID_MODEL`; `DIYKEY_PERSON_REID=0` turns it off |
| Face recognition | Faces grouped into people on the Faces page | `DIYKEY_FACE` |
| Face Enhance | The Enhance button on the Faces page | `DIYKEY_FACE_ENHANCE_MODEL` |
| Licence plates | Plate number, vehicle type and colour on each car's card; vehicles grouped by plate | `DIYKEY_LPR` |
| AI Summary | A written summary of an event | `DIYKEY_VLM` |
| Deep Understanding | Protect's deep mode: a description and labels for each session | `DIYKEY_DEEP_MODE` with `DIYKEY_VLM`; `DIYKEY_DESCRIBE_ATTRS` for attributes |
| Deep Analysis search | Search sessions by their descriptions | `DIYKEY_E5_MODEL`, `DIYKEY_RERANK_MODEL` |
| Speech to text | Captions of what people say near a camera | `DIYKEY_STT`, `DIYKEY_STT_CAMERAS` |

## Object tags and descriptions

Each event gets tags (what is in it: car, dog, backpack, colours, the scene) and a short
description. Protect shows them on the event and uses them in search.

- **Protect:** turn on object indexing (Recognize Anything) for the cameras.
- **Works when:** events show tags, and the key's log has a `timing ms camera=…` line for each
  event.
- With `DIYKEY_SCENE_MEMORY=1` the key learns what is always in the picture for each camera, so
  a parked car stops showing up in every event.

## Retroactive processing

Protect sends the key recordings from before it was adopted, so older events get tags too.

- It runs **once per adopted key**. To run it again, remove the key from Protect and adopt it
  again.
- With many recordings it keeps the key busy for a long time, and new events wait their turn.

## Find Anything

Search all events in plain words. Results are the objects whose picture best matches the words.

- **Protect:** Find Anything appears once the key is connected. It needs the key's search
  connection (`DIYKEY_NL_SEARCH`, on by default).
- **The similarity slider** (default 50 %) hides weak matches. Night and infrared pictures
  match less well; lower the slider if a night search finds nothing.
- **A bare object word** ("dog", "car") searches by object type. Any other phrase searches by
  picture.
- **Works when:** the key's log shows `NL_PARSE '<your words>' -> …` for each search.

## Person re-ID

Tap a person in an event to find the same person in other events. The key stores a "looks
like" vector for each person it sees. Events from before the key had the model have none.

- The key offers person re-ID to Protect by default; `DIYKEY_PERSON_REID=0` withdraws it. Reload
  Protect in the browser after changing it.

## Face recognition

Faces are grouped on the Faces page, and you can name the groups.

- **Protect:** turn on face recognition. Its global switch can only be changed by the console's
  owner, and turning it on adds faces to every smart camera. To limit it to some cameras, set the
  per-camera list as well.
- Very small faces are skipped (`DIYKEY_FACE_MIN_PX`), and so are blurred faces and faces
  turned too far from the camera. The defaults keep three-quarter views and drop profiles; to
  keep more side views, raise `DIYKEY_FACE_MAX_ALIGN_RMS` (default 12) and
  `DIYKEY_FACE_MAX_LANDMARK_ERR` (default 20).

## Face Enhance

The **Enhance** button on a face in the Faces page sharpens that face. It only runs when you
press it.

- **Key:** GFPGAN (`DIYKEY_FACE_ENHANCE_MODEL`) and the face detector from
  `DIYKEY_FACE_MODELS`, which lines the face up first. Mind GFPGAN's non-commercial licence
  terms ([docker.md](../how-to/docker.md#models-in-the-image)).
- **Protect:** Face Enhance must be set to **all cameras**. See the known issue
  [Enhance does nothing](#enhance-does-nothing).
- The enhanced face comes back at twice the size of Protect's crop
  (`DIYKEY_FACE_ENHANCE_SCALE`, 1 to 4). A night (black-and-white) face stays black and white,
  and a crop in which no face is found comes back unchanged.
- `DIYKEY_IDLE_UNLOAD_MIN` (minutes) frees GFPGAN's memory when Enhance isn't used; the next
  Enhance loads it again in seconds.
- **Works when:** the key's log shows `action='enhanceImage'`, and the face changes to the
  enhanced picture.

## Licence plates

Plates are read on vehicle events, and Protect groups vehicles by plate.

- **Protect:** turn on licence plate recognition for the cameras.
- Only the event's own vehicles are read, so a car parked in view doesn't get its plate read at
  every event.
- Each car gets one card on the License Plates page, showing its plate number, vehicle type and
  colour. The type comes from the camera, or from CLIP when the camera gives none.
- A plate the reader can't make out (infrared glare, blur) is not sent (`DIYKEY_LPR_OCR_MIN`,
  default 0.4).
- Protect groups by the best read only, so a misread plate makes a second vehicle. To trade
  speed for accuracy, choose a different reading model ([models.md](models.md#licence-plates)),
  or turn on reading across frames (below).
- **Works when:** the car's card in Protect shows its plate number.

### Reading across frames

With `DIYKEY_LPR_FUSION=1` the key reads each vehicle in several frames and combines them into
one plate, instead of keeping the single best read. A sharp, close frame counts for more than a
blurred or distant one. You get fewer wrong plates and more plates read, for more CPU time on
each vehicle event. It is off by default.

- **More frames.** Besides the frames Protect points at, the key reads up to
  `DIYKEY_LPR_FUSION_FRAMES` (default 6) more frames of each vehicle from the event's video: the
  sharpest ones while the vehicle is close. Set it to `0` to read only Protect's frames, which is
  quicker.
- **Plate formats.** Plates are checked against the formats of European countries, which fixes
  look-alike characters such as `O` and `0`. A plate that fits no format, such as a personalised
  plate, is sent as read.
- **Known plates.** The key remembers the plates it sends. When a read is one character away
  from a plate it has sent at least three times, and the reader was unsure of that character,
  the key sends the known plate, so a car that comes every day stays one vehicle in Protect. A
  read too unsure to send on its own is sent when it matches a known plate. `DIYKEY_LPR_KNOWN=0`
  turns this off.
- **Parked cars.** A parked car can start event after event. Its plate is sent once an hour from
  the same place on the same camera (`DIYKEY_LPR_COOLDOWN_MIN`, in minutes; `0` sends it every
  time). In the events in between, the car is shown without a plate.
- The remembered plates are kept in `plate_memory.json` in the key's state folder, on the key
  only. Delete the file to start again.

All licence plate settings are in [settings.md](settings.md#licence-plates).

## AI Summary

A written summary of what happens in an event.

- **Protect:** turn on AI Summary for the cameras.
- **On-demand summary:** the button that asks for a summary appears only on events that don't
  have one yet.
- Setting it up: [docker.md](../how-to/docker.md#ai-summary-vlm), or `DIYKEY_VLM` on Linux and macOS.
- To free the model's memory when it isn't used, set `DIYKEY_IDLE_UNLOAD_MIN` (minutes); it
  loads again in seconds when the next event comes in. This applies to a model the key runs
  itself (`mlx`, `transformers`), not to a VLM server.

## Deep Understanding

Protect's deep mode: it describes whole sessions instead of single events. Each session gets a
sentence and labels for its main object (person, vehicle or animal), such as gender, clothing
colour, vehicle type or species.

- **Key:** `DIYKEY_DEEP_MODE=1` together with an AI Summary model, and `DIYKEY_RAM_MODEL` for the
  labels.
- **Protect:** turn on Deep Understanding for the console. While it is on, Protect stops sending
  this key ordinary tag work.
- **Vehicle colour:** a vehicle session gets a colour label from the vehicle itself (not at
  night), so a search such as "a white car" keeps to white cars.
- **Attributes:** with `DIYKEY_DESCRIBE_ATTRS=1` the AI Summary model also answers Protect's own
  questions about the main object (age range, what a person carries, a vehicle's body style and
  use, ...). It works with every `DIYKEY_VLM` backend. Vehicle brand, model and year are left
  out unless `DIYKEY_VLM_VEHICLE_DETAIL=1`; a small model often gets them wrong.
- **Slow hardware:** descriptions may take longer on a slow VLM, and in a burst, since the key
  describes one session at a time. The key gives a description up only near Protect's own
  3-minute limit (`DIYKEY_DESCRIBE_DEADLINE_S`); raise `DIYKEY_VLM_TIMEOUT` if each sentence
  needs more than 14 s.
- **Works when:** the key's log shows `describe … POST … -> 200` for each session, and with
  attributes, `describe attributes (person): […]`.
- Setting it up: [docker.md](../how-to/docker.md#deep-understanding); on Linux and macOS, the same
  settings in the instance's `diykey.env`.

## Deep Analysis search

Search sessions by what their descriptions say ("a man walking a dog at night").

- **Key:** Deep Understanding, plus the two text models (`DIYKEY_E5_MODEL`,
  `DIYKEY_RERANK_MODEL`) and search extensions in the key's PostgreSQL. `DIYKEY_E5=1` on its own
  only logs a warning.
- Only sessions described after it is on can be found.
- **Works when:** the key's log shows `NL_PARSE … -> e5 embed 384` for each search.
- Setting it up: [docker.md](../how-to/docker.md#deep-analysis-search), or [linux.md](../how-to/linux.md) for a
  Debian/Ubuntu host. Not supported on macOS yet: the PostgreSQL extensions have no macOS
  builds.

## Speech to text

Captions of what people say near a camera.

- **Privacy:** Protect sends the key the audio of every camera it has speech to text on for, and
  the text is stored on the console. List the cameras the key may transcribe in
  `DIYKEY_STT_CAMERAS`. The key refuses any other camera before fetching its audio.
- **Protect:** turn on speech to text for the same cameras.
- Setting it up: [docker.md](../how-to/docker.md#speech-to-text), or
  [macos.md](../how-to/macos.md#speech-to-text) on an Apple Silicon Mac, where the key runs the
  model itself.

## Known issues

### Enhance does nothing

**Symptom:** pressing Enhance on a face shows nothing. The key's log shows no `enhanceImage`.

**Cause:** Protect (7.3.74 and 7.4.114) only uses an AI Key for Enhance when Face Enhance is set
to all cameras. With a camera list it drops the job without an error, even for a camera on the list.
Speech to text and the other features honour the list; Enhance doesn't.

**Workaround:** set Face Enhance to all cameras. Protect's UI has no switch for this, so set it
through Protect's API: in the NVR's `aiFeatureSettings`, set `faceEnhanceSettings` to
`{"enabled": true, "allCameras": true, "cameras": []}`. Enhance only runs when you press it, so
this adds no background work, and Enhance then reaches the key.

### Descriptions take longer with attributes on

**Symptom:** with `DIYKEY_DESCRIBE_ATTRS=1`, each deep-mode description arrives a few seconds
later.

**Cause:** the key asks the AI Summary model a second time, about the session's main object.

**Workaround:** none needed: Protect still accepts the descriptions. The second question gets
at most `DIYKEY_VLM_ATTR_TIMEOUT` on a server-based model, and only the time left before
`DIYKEY_DESCRIBE_DEADLINE_S`; when too little is left it is skipped and the session gets no
attribute labels.

### Some attributes are wrong

**Symptom:** some of a session's labels are wrong, most often a vehicle's use or a person's
hair.

**Cause:** a small AI Summary model guesses at what it can't see well in a small crop.

**Workaround:** use a larger model, or turn attributes off (`DIYKEY_DESCRIBE_ATTRS` unset). The
description and the other labels are not affected.

### Older sessions match colour searches by text only

**Symptom:** for sessions described before the key sent colour labels, a search such as "a white
car" goes only by the colour word in the description.

**Cause:** those sessions have no colour label for Protect's colour check.

**Workaround:** none needed; sessions described from then on carry the label.

### The key's utilisation shows over 100 %

**Symptom:** Protect's AI Key card shows utilisation such as 1268 %.

**Cause:** Protect adds up, for each finished task, the time from the end of the event to the
result. Retroactive processing finishes tasks for events from days earlier, so those tasks count
as very long.

**Workaround:** none needed. It drops out of the 24-hour window on its own.

### A search gives the same result after a change

**Cause:** Protect remembers the answer to each search phrase for 5 minutes, and each new search
for that phrase restarts the 5 minutes.

**Workaround:** when testing, change the wording.

### Some alarm triggers are greyed out

**Cause:** the Package, PPE Violation and Line Crossing triggers depend on the cameras, not on
the key. Each turns on once one adopted camera qualifies: Line Crossing needs a line drawn on a
camera, Package needs a camera that detects packages itself, and PPE Violation needs a camera
with a helmet or vest safety zone.

**Workaround:** draw a line, or set up the zone, on a camera that supports it.

### Protect logs "Failed to get device details from Network application … 404"

**Cause:** Protect asks the UniFi Network app for each device's uplink and Wi-Fi state. Network
doesn't know the key's MAC, so it answers 404, and Protect keeps the values it had.

**Workaround:** none needed; it is harmless.

### Alarm rules can't be added through Protect's API

**Cause:** on consoles where the UniFi OS alarm manager is on, Protect's own automation routes
are turned off.

**Workaround:** make the rule, for example an AI Trigger, in the alarm manager's UI.
