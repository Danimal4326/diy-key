<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# DIY-Key in Docker (Linux x86-64)

A container image and a compose file for running DIY-Key on an ordinary x86-64 Linux host with
Docker, next to its PostgreSQL. The image is built from this checkout; nothing vendor-made is in
it. For the Orange Pi / systemd runtime see [`linux.md`](linux.md), for macOS
[`macos.md`](macos.md).

## Quick start

Protect finds an AI Key on its own LAN, so the key gets its own address there (a macvlan
network, see [Network](#network)). Pick a free address outside your router's DHCP pool first.

```bash
git clone https://github.com/hutchx86/diy-key && cd diy-key/deploy/docker
cp .env.example .env && install -m 600 diykey.env.example diykey.env
openssl rand -hex 24 > pg_superuser.secret
uuidgen                                   # the key's device ID, for .env
```

Then set the network and identity in `.env`:

```bash
DIYKEY_PARENT_IFACE=eth0                  # this host's network card on the console's LAN (ip -br link)
DIYKEY_SUBNET=192.0.2.0/24                # that LAN
DIYKEY_GATEWAY=192.0.2.1                  # its router
DIYKEY_IP=192.0.2.18                      # the key's address: free, outside the DHCP pool
DIYKEY_CONSOLE_HOST=192.0.2.1             # your Protect console
DIYKEY_MAC=FC:EC:DA:00:00:01              # unique on the LAN, with colons; keep it once adopted
DIYKEY_DEVICE_ID=                         # paste the uuidgen output
COMPOSE_FILE=compose.all.yaml             # the key and the detector service
```

Start it, then click **Adopt** on the `AI Key` device in Protect:

```bash
docker compose up -d --build
docker compose logs -f diykey             # "WSS CONNECTED" once Protect has adopted it
```

Then switch the AI features on for your cameras in Protect: object indexing, face recognition,
licence plates, AI Summary, speech to text. [features.md](../reference/features.md) says where for each one.

This host can't reach the key's address itself (a macvlan limit); the console and other machines
on the LAN can. The rest of this guide covers the Intel GPU and NPU, AI Summary, speech to text
and the optional models.

## What you get

| Feature | In the image | Notes |
|---|---|---|
| Discovery, adoption, ucp4, firmware update (simulated) | yes | `DIYKEY_FW_DOWNLOAD=0`: nothing is downloaded |
| Face recognition | yes | YuNet + SFace (OpenCV zoo, pinned, sha256-checked) |
| Licence plates | yes | fast-alpr (pinned), models fetched at build time and sha256-checked; choose them with `DIYKEY_LPR_OCR_MODEL` / `DIYKEY_LPR_DETECTOR_MODEL` ([models.md](../reference/models.md#licence-plates)) |
| RAM tags, retroactive processing | yes | YOLOv9-s 320 px, built by `tools/model_export/` during the image build |
| RAM++ tags | optional | `DIYKEY_WITH_RAM_PLUS=1` in `.env` builds it in; then set `DIYKEY_RAM_PLUS_MODEL` |
| Find Anything (CLIP) | yes | CLIP ViT-L/14 as OpenVINO IR, no torch; `DIYKEY_WITH_CLIP=0` in `.env` leaves it out |
| Person re-ID (tap-to-find) | yes | OSNet-AIN as ONNX |
| Face enhancement (Faces page) | optional | `DIYKEY_WITH_FACE_ENHANCE=1` in `.env` builds GFPGAN in; hidden from Protect otherwise |
| AI summary (VLM) | optional | a second container on an Intel GPU: [AI Summary (VLM)](#ai-summary-vlm); otherwise hidden from Protect |
| Speech to text | optional | another container, Whisper on an Intel GPU or the CPU: [Speech to text](#speech-to-text); off and hidden from Protect otherwise |
| Deep Analysis search | optional | text models fetched into `deploy/docker/models` and a PostgreSQL image with search extensions: [Deep Analysis search](#deep-analysis-search); off otherwise |
| Package detection | optional | `DIYKEY_WITH_PACKAGE=1` in `.env` builds OWLv2 in; then list the cameras: [Package detection](#package-detection) |

Everything runs on the CPU, or the detector, RAM++ and CLIP on an Intel GPU: see
[Models in the image](#models-in-the-image) and [Intel GPU (OpenVINO)](#intel-gpu-openvino).

## Layout

```
deploy/docker/
├── Dockerfile               # model export stage, then python:3.11-slim-bookworm + diykey/ + models; --target test runs the tests
├── Dockerfile.dockerignore  # only diykey/, pyproject.toml and tools/ (model export, requirements) go into the build
├── compose.yaml             # diykey + pgvector/pgvector:0.8.0-pg17 (build context: the repository root)
├── compose.inference.yaml   # the shared detector service on its own
├── compose.all.yaml         # compose.yaml and compose.inference.yaml as one project
├── compose.inference.igpu.yaml  # optional: the detector service on the Intel GPU
├── compose.igpu.yaml        # optional: detector, RAM++ and CLIP on the Intel GPU
├── compose.npu.yaml         # optional: some models on an Intel NPU
├── pg-entrypoint.sh         # PostgreSQL: SSL certificate and pg_hba.conf, then the image's entrypoint
├── .env.example             # network + identity (compose variables)
├── diykey.env.example       # AI settings (container environment)
├── compose.vlm.yaml         # optional: AI Summary (VLM) server on the Intel GPU
├── vlm/                     # its OVMS graph
├── compose.stt.yaml         # optional: speech-to-text server (Whisper) on the Intel GPU or CPU
├── stt/, stt-cpu/           # its OVMS graphs (GPU, CPU)
└── compose.session-search.yaml  # optional: Deep Analysis search (text models, PostgreSQL extensions)

deploy/postgres/
├── init.sql                 # the unifi-protect role and database, on the first start
└── postgres-hybrid/         # the PostgreSQL image with BM25, the tokenizer and PL/Python

tools/fetch/
├── fetch-vlm.sh, fetch-stt.sh, fetch-session-search.sh   # download and check the optional models
└── vlm/, stt/, session-search/                            # the models' checksums
```

Your own files live in `deploy/docker/` too: `.env`, `diykey.env`, `pg_superuser.secret`,
`models/`, `models-lib/` and `pg-ssl/`. All of them are git-ignored.

## Network

Protect finds the AI Key by UDP discovery and identifies it by MAC, so the container needs its
own address and a fixed MAC on the console's LAN: compose puts it on a **macvlan** network.

- Pick a free address outside the DHCP pool; Docker assigns it without asking the DHCP server.
- The console must reach the key on UDP 10001 (discovery), TCP 8080 (adoption) and TCP 5432
  (PostgreSQL); the key connects out to the console on 7442 (ucp4), 7443 (nl-search) and 7444.
- With macvlan the Docker host itself cannot reach the container's address (a macvlan
  limitation); other LAN hosts and the console can.
- The container runs as root (`run_all.py` scopes sockets to `eth0`) with Docker's default
  capabilities; it does not need `NET_ADMIN` or `privileged`.

The key's address and MAC belong to a small `net` container that only holds the network
namespace. `diykey` and PostgreSQL both join it (`network_mode: service:net`), so `:5432` is on the
key's address like on the real device. `diykey` restarts itself on a reboot or firmware update
from Protect; with the namespace held elsewhere, PostgreSQL stays reachable through that.

## Inference service

One detector service can serve every key and diy-port container on the host, so the detector is
loaded once. The same container runs the model converter child; the key writes conversion jobs
to the shared `diy-key_convert-jobs` volume and the inference container installs the result into
`models-lib`. Pick how it starts:

| You want | Run in `deploy/docker/` |
|---|---|
| Key and detector together | set `COMPOSE_FILE=compose.all.yaml` in `.env`, then `docker compose up -d --build` |
| Detector and key as two projects | `docker compose -f compose.inference.yaml up -d --build`, then `docker compose up -d --build` |
| Key only | leave `COMPOSE_FILE` unset, `docker compose up -d --build`; there is no converter and queued conversions wait |

The key and the service meet on the `diy-inference` network, in either start order; Compose warns
that the second project did not create it, which is expected. With `DIYKEY_MODELD_MODE=auto` (the
default) the key uses a service it finds at `http://inference:8090` and loads no detector of its
own. Without one, or while it is away, the key runs the detector itself and looks again every 30
seconds. The service is also published on host port `8090` for a host-network diy-port. Run it
from `compose.all.yaml` or from `compose.inference.yaml`, not both: they publish the same port.

With `compose.all.yaml`, the `COMPOSE_FILE` line matters: without it a later
`docker compose up -d --build` updates the key and leaves the detector service on its old
image. Where this guide adds overlays to `COMPOSE_FILE`, start the list with
`compose.all.yaml` in place of `compose.yaml`.

For the detector service on an Intel GPU (see [Intel GPU](#intel-gpu-openvino) for the host),
also add `compose.inference.igpu.yaml`:

```bash
COMPOSE_FILE=compose.all.yaml:compose.igpu.yaml:compose.inference.igpu.yaml
```

`compose.yaml` needs Docker Engine 28.1 or later: the key sits on two networks, and the LAN one
has to be `eth0` and carry its MAC.

Set `DIYKEY_MODELD_MODEL` in `.env` only when the detector is somewhere else; by default the
inference service uses the image's built-in YOLOv9-s 320. Set `DIYKEY_MODELD_TOKEN` to require a
bearer token. To use another inference container or a remote daemon, set
`DIYKEY_MODELD_MODE=remote` and `DIYKEY_MODELD_URL` in `.env`. The daemon can run without the key,
for example:

```bash
docker run -d --name diy-modeld --network host --workdir /opt/diy-key \
  -v "$PWD/models:/models:ro" -e DIYKEY_RAM_MODEL=/opt/diy-key/diykey/models/yolov9-s-320.onnx \
  diy-inference:local python -m diykey.ai.modeld_http
```

The inference container is detector-only. RAM++, CLIP, faces, LPR, Face Enhance and the
text/speech models still run inside the key or their existing containers. The converter runs at
`nice -n 15` and the container has a low CPU share, so an export yields to the key and an NVR.

## Setup

The [Quick start](#quick-start) covers the first run. `.env` holds the network, the console's
address, the identity and which optional models go into the image; `diykey.env` holds the AI
settings. Put optional files (such as `ram_tags.csv`) in `models/`, see [Your own files](#your-own-files).

`.env`, `diykey.env`, `pg_superuser.secret`, `models/`, `models-lib/` and `pg-ssl/` are
git-ignored. Every setting `diykey.env` can hold is in [settings.md](../reference/settings.md); notes marked
*Docker* there say what differs in a container.

### Moving from docker/ to deploy/docker/

The Docker files used to live in `docker/` at the top of the repository. After the `git pull`
that moves them, your own files are still in `docker/`. Move them once, from the repository root,
and start the key from its new folder:

```bash
for f in .env diykey.env pg_superuser.secret models models-lib pg-ssl; do
  if [ -e "docker/$f" ]; then mv "docker/$f" deploy/docker/; fi
done
cd deploy/docker && docker compose up -d --build
```

- The compose project is still named `diy-key`, so this replaces the running containers and
  keeps the volumes (`state`, `pgdata`, the compile caches): the adopted identity and the
  database carry over, and Protect sees the same key.
- `COMPOSE_FILE` and paths such as `./models/...` or `./stt-cpu` in `.env` are relative to
  `deploy/docker/` now and work unchanged. A relative path that pointed outside `docker/` needs
  one more `../`; absolute paths are unchanged.
- The fetch scripts are in `tools/fetch/` and still write to the folder compose mounts,
  `deploy/docker/models/`.
- Once it runs, `docker/` holds nothing the key uses.

**Identity.** Set `DIYKEY_MAC` (Ubiquiti OUI `FC:EC:DA` plus three bytes unique on your LAN)
and `DIYKEY_DEVICE_ID` (a `uuidgen` value) once. Protect pins them, and the TLS keypair in the
`state` volume, at adoption: do not change them or drop the volume while adopted. Protect looks
up the AI Key's product guid itself; a `DIYKEY_GUID` left in `.env` is ignored.

**Firmware version.** At its first start a new instance asks Ubiquiti's firmware server for the
latest AI Key release and reports that version from then on (kept in the `state` volume, and
moved by Protect's firmware updates). If the server can't be reached it reports 2.2.8 and tries
again at the next start. To choose the version yourself, set `DIYKEY_FW_VERSION` in
`diykey.env` before the first start; `DIYKEY_FW_LOOKUP=0` skips the lookup.

**PostgreSQL.** `deploy/postgres/init.sql` creates the `unifi-protect` superuser role and
database the console expects, with the real device's default password, on the first start of an
empty volume. Protect connects over SSL, runs its own schema migration and later rotates the
password; DIY-Key applies the new one as OS user `postgres` over the shared
`/var/run/postgresql` socket.

Access matches macOS's `deploy/macos/pg_init.sh`. On every start, `pg-entrypoint.sh` sets
`ssl = on` and writes `pg_hba.conf` from `DIYKEY_CONSOLE_HOST`:

```
local   all            all                          trust          # diy-key, over the shared socket
hostssl unifi-protect  unifi-protect  <console>/32  scram-sha-256  # Protect, SSL only
```

Nothing else is admitted over TCP: no connection without SSL, from another address, to another
database, or as the `postgres` superuser (`pg_superuser.secret` is then only the local
superuser's password, which the image requires). The file lives outside the data volume, so
after changing `DIYKEY_CONSOLE_HOST` a `docker compose up -d` applies it.

Each time the key connects to the console, diykey checks this access: that the rule admits the
console it is connecting to, that PostgreSQL listens on the key's address, and a few minutes
later that Protect has opened a session. It does not rewrite the file in Docker. The log shows
`PostgreSQL access: console <address> admitted`, then `Protect opened N session(s)`; if Protect
never logs in, a warning says so and quotes PostgreSQL's refusals. Without that login Protect
keeps the key's results out of search, so a console that moved to another address needs
`DIYKEY_CONSOLE_HOST` changed and `docker compose up -d`.

The console does not check the server certificate, so a self-signed one
(`CN=diy-key`, 10 years) is made the first time the container starts, and again if the
container is recreated. To use your own, put `server.crt` and `server.key` in `deploy/docker/pg-ssl/`
(or the folder named by `DIYKEY_PG_SSL_DIR` in `.env`); they are copied in on every start.

## Models

The image build runs [`tools/model_export/`](../../tools/model_export/README.md) in a separate
stage: each script downloads pinned code and weights, exports the model and checks it against
the original before writing it, and only the exported files reach the image. CLIP is exported
from a venv of its own (open_clip and RAM++ need different `timm` versions). The first build
downloads torch twice and 1.7 GB of CLIP weights, and needs about 6 GB of RAM for the CLIP
export; later builds reuse Docker's cache.

### Models in the image

Every model, its setting and how to get it without Docker: [models.md](../reference/models.md).

| Model | Build (`.env`) | Size in the image | Settings (`diykey.env`) | CPU / Intel GPU |
|---|---|---|---|---|
| YOLOv9-s 320 (detector) | always | 28 MB | `DIYKEY_RAM_MODEL` | onnxruntime / OpenVINO: `DIYKEY_ACCEL=openvino`, `DIYKEY_OPENVINO_DEVICE` |
| RAM++ | `DIYKEY_WITH_RAM_PLUS=1` | 1.85 GB | `DIYKEY_RAM_PLUS_MODEL` | as the detector |
| CLIP ViT-L/14, OpenVINO IR (Find Anything) | on; `DIYKEY_WITH_CLIP=0` leaves it out | 860 MB, plus 220 MB for OpenVINO and Pillow in the CPU image | `DIYKEY_CLIP_MODEL`, `DIYKEY_CLIP_DEVICE` | OpenVINO `CPU` (default) / `GPU` |
| OSNet-AIN x1.0, ONNX (person re-ID) | always | 9.5 MB | `DIYKEY_REID_MODEL`, `DIYKEY_REID_DEVICE` | onnxruntime (default) / OpenVINO `CPU-OV` (default with `compose.igpu.yaml`) or `GPU` |
| GFPGAN v1.3, ONNX (Faces-page Enhance) | `DIYKEY_WITH_FACE_ENHANCE=1` | 342 MB | `DIYKEY_FACE_ENHANCE_MODEL`, `DIYKEY_FACE_ENHANCE` | onnxruntime CPU only |
| OWLv2 B/16, ONNX (package detection) | `DIYKEY_WITH_PACKAGE=1` | 343 MB | `DIYKEY_PACKAGE_MODEL`, `DIYKEY_PACKAGE_CAMERAS`, `DIYKEY_PACKAGE_DEVICE` | onnxruntime (default) / OpenVINO `CPU-OV` or `GPU` |

`diykey.env.example` sets the paths of the models that are always built in. Each model has its
own device setting:

- **Detector and RAM++**: onnxruntime on the CPU, or OpenVINO with `DIYKEY_ACCEL=openvino` on
  `DIYKEY_OPENVINO_DEVICE` (default `GPU`).
- **CLIP**: always OpenVINO, on `DIYKEY_CLIP_DEVICE` (default `CPU`).
- **Re-ID**: onnxruntime on the CPU, or OpenVINO with `DIYKEY_REID_DEVICE=CPU-OV` (its CPU
  plugin, the default with `compose.igpu.yaml`) or `GPU`.
- **GFPGAN**: onnxruntime on the CPU.
- **OWLv2**: onnxruntime on the CPU, or OpenVINO with `DIYKEY_PACKAGE_DEVICE=CPU-OV` or `GPU`.

A device that cannot be opened falls back to the CPU, with a warning in the log.

**Find Anything** is offered to Protect only when the image has CLIP: an image built with
`DIYKEY_WITH_CLIP=0` sets `DIYKEY_CLIP=0`. In the default image, `DIYKEY_CLIP=0` in `diykey.env`
hides it too.

**Face enhancement** is opt-in: GFPGAN is ~340 MB and runs only when someone clicks Enhance on
the Faces page (about a second per face on the CPU). After building it in, remove
`DIYKEY_FACE_ENHANCE=0` from `diykey.env` and uncomment `DIYKEY_FACE_ENHANCE_MODEL`. Its
`GFPGAN-LICENSE` sits next to the model. The enhanced face comes back twice the size of
Protect's crop; `DIYKEY_FACE_ENHANCE_SCALE` (1 to 4) changes that. A crop in which no face can
be found goes back unchanged. `DIYKEY_IDLE_UNLOAD_MIN=<minutes>` frees GFPGAN's memory after it
sits unused that long; the next Enhance loads it again in seconds.

GFPGAN's code is Apache-2.0, but its weights were trained on
[FFHQ](https://github.com/NVlabs/ffhq-dataset), which NVIDIA licenses under CC BY-NC-SA 4.0
(non-commercial use only). Whether that licence carries over to the weights is unsettled.
Building GFPGAN in is your choice and meant for non-commercial use; don't publish an image built
with it.

**RAM++**: uncomment `DIYKEY_RAM_PLUS_MODEL` in `diykey.env` after building it in. It needs
several GB of RAM while building.

**Licence notices.** CLIP and OSNet are MIT-licensed, and their notices ship next to the
models: `CLIP-LICENSE` and `OPEN_CLIP-LICENSE` in `models/clip/`, `OSNET-LICENSE` in
`models/reid/`. OWLv2 is Apache-2.0: `OWLV2-LICENSE` in `models/package/`.

### Your own files

A host folder is mounted read-only at `/models` (default `deploy/docker/models`, or `DIYKEY_MODELS_DIR`
in `.env`) for files that are not built in:

| File | Setting | Source |
|---|---|---|
| `ram_tags.csv` | `DIYKEY_RAM_TAGS` | Protect's tag list, copied from your own console (optional; do not redistribute) |
| your own export of a model above | that model's setting | replaces the built-in one, or adds RAM++ or GFPGAN to an image built without them (CLIP needs the packages `DIYKEY_WITH_CLIP=1` installs) |

**RAM++ and `ram_tags.csv`.** Protect keeps a tag only if it is an enabled row of its own
`ram_tags.csv` and drops the rest. That file is Ubiquiti's, so it is not in the image or the
repository. Without it, diy-key keeps only a built-in set of about 30 RAM++ tags that Protect
is known to accept. RAM++ then costs about 2.8 GB of memory and a few seconds per task on the
CPU for a few extra tags, which is why the image builds it only on request. With the file copied
from your own console (`/usr/share/unifi-protect/app/fixtures/ram_tags.csv`, set
`DIYKEY_RAM_TAGS=/models/ram_tags.csv`), more than half of RAM++'s 4,585 tags get through, and
RAM++ is worth turning on. The detector's tags (person, car, dog, …) do not depend on the file.

After changing settings, run `docker compose up -d` (with the same `-f` files, if you pass them):
it recreates `diykey` with them.
`docker compose restart diykey` keeps the settings the container was created with. After
changing a `DIYKEY_WITH_*` setting, rebuild: `docker compose up -d --build`.

## Intel GPU (OpenVINO)

On a host with an Intel GPU, the detector, RAM++ and CLIP can run on it through OpenVINO, which
takes their load off the CPU and is faster: use it when the host has one. A key that uses the
[detector service](#inference-service) also needs `compose.inference.igpu.yaml` for the
detector. diy-key asks for
low GPU priority, so an NVR detector on the same iGPU (Frigate, for example) is scheduled first.
Face recognition, licence plates and face enhancement stay on the CPU. Re-ID stays on the CPU
too, but on OpenVINO's CPU plugin: several times faster than onnxruntime, with the same
vectors.

The iGPU image also carries Intel's GPU compute runtime (OpenCL, compute-runtime 25.13 with
IGC 2.10, from Intel's GitHub releases, sha256-pinned): about 270 MB more than the CPU image.
With `DIYKEY_WITH_CLIP=0` the CPU image has no OpenVINO either, and the difference is 450 MB.

**Host.** The kernel must bind the GPU to `i915` or `xe`, which creates a render node
`/dev/dri/renderD*`. Find the Intel one (vendor `0x8086`) and its group:

```bash
for d in /sys/class/drm/renderD*; do
  echo "$d $(cat $d/device/vendor) $(basename "$(readlink $d/device/driver)")"
done
stat -c %g /dev/dri/renderD128       # the numeric group of the Intel node
```

Pass in only the Intel node. With a second GPU (NVIDIA, for example), that card has its own
render node; leave it out.

**Turn it on.** In `.env`:

```bash
COMPOSE_FILE=compose.yaml:compose.igpu.yaml
DIYKEY_RENDER_DEVICE=/dev/dri/renderD128
DIYKEY_RENDER_GID=993                # from stat -c %g; the image has no render group
```

then `docker compose up -d --build`. The override builds the image with `ACCEL=openvino`, passes
the device, adds the group and sets `DIYKEY_ACCEL=openvino` (`DIYKEY_OPENVINO_DEVICE` defaults
to `GPU`), `DIYKEY_CLIP_DEVICE=GPU` and `DIYKEY_REID_DEVICE=CPU-OV`. Check the log:

```
OpenVINO: /opt/diy-key/diykey/models/yolov9-s-320.onnx on GPU.0 (Intel(R) Graphics (iGPU), f16, ...)
CLIP ViT-L-14 (openai) loaded on OpenVINO GPU.0 (Intel(R) Graphics (iGPU), f32, ...) from /opt/diy-key/diykey/models/clip
re-ID: osnet_ain_x1_0_msmt17.onnx on OpenVINO CPU f32
```

To run re-ID elsewhere (`GPU`, `NPU`, or `CPU` for onnxruntime), choose it in the web console or
set `DIYKEY_REID_DEVICE` in `diykey.env`, which wins over the override's value.

CLIP's first start on the GPU compiles for a few seconds; the result is cached in the `state`
volume (`openvino-cache`, about 1.7 GB), so later starts are quicker. If the GPU cannot be opened, diy-key logs
`OpenVINO GPU unavailable ...; using onnxruntime` (detector, RAM++) or `CLIP: OpenVINO GPU
failed ...` and runs on the CPU. OpenVINO's telemetry is turned off in the image (`OPENVINO_TELEMETRY_OPTOUT=1`).

**Fall back to the CPU.** Remove the `COMPOSE_FILE` line (or stop passing `-f compose.igpu.yaml`)
and run `docker compose up -d`. Without `DIYKEY_ACCEL` the same image runs everything on the CPU,
so no rebuild is needed.

### Intel NPU

The same image can run the detector and RAM++, person re-ID and package detection on the NPU of
an Intel Core Ultra. Find Anything stays on the CPU or GPU, because the NPU's lower precision
changes its picture vectors; session search and the reranker stay there too.

The host kernel must bind the NPU to `intel_vpu`, which creates `/dev/accel/accel0`. It usually
has the same group as the render node (`stat -c %g /dev/accel/accel0`). Add the override in
`.env`, then run `docker compose up -d --build`:

```bash
COMPOSE_FILE=compose.yaml:compose.igpu.yaml:compose.npu.yaml
```

Pick **NPU** under **Runs on** in the web console, or set `DIYKEY_OPENVINO_DEVICE=NPU` (detector
and RAM++), `DIYKEY_REID_DEVICE=NPU` or `DIYKEY_PACKAGE_DEVICE=NPU`. The first start on the NPU
prepares each model, over a minute for RAM++; later starts read it from the `state` volume. The
feature's details in the console say where each model really runs: one the NPU can't take runs on
the CPU instead.

## Operations

From `deploy/docker/`:

```bash
docker compose ps
docker compose logs -f diykey
docker compose up -d --build         # after git pull
```

### Local web UI

The console is on port 8091 inside the key's network namespace. It binds loopback until you set
`DIYKEY_WEBUI_BIND` in `diykey.env` and `DIYKEY_WEBUI_ALLOW_REMOTE=1`; the key's own LAN address
is then reachable from the network, like the real device's page. It needs the access token
(`DIYKEY_WEBUI_TOKEN`, or `/state/webui-token` created on first start).

`compose.yaml` mounts `diykey.env` read-write at `/config/diykey.env`, so the console writes the
same file Compose reads. The key reads it again every time it starts, and restarts itself after a
change in the console. For the settings the console offers, `diykey.env` wins over `environment:`
in a compose file. After editing other settings by hand, run `docker compose up -d`. Build-time
choices (`DIYKEY_WITH_*` in `.env`) still need
`docker compose up -d --build`. See [`webui.md`](webui.md).

Roll back: remove the AI Key in Protect, then `docker compose down`. `down -v` also deletes the
database and the adopted identity; the next start is a new device that must be adopted again.

## AI Summary (VLM)

Protect shows an AI Summary on each event: a sentence about one still of it. diy-key writes it
with a vision-language model, which in Docker runs in a second container: OpenVINO Model Server
(OVMS) with OpenVINO's int4 export of Qwen3-VL-2B-Instruct, on the host's Intel GPU.
`compose.vlm.yaml` adds it:

- `vlm` joins the key's network namespace, like `postgres`, but listens on `127.0.0.1:8000`
  only: nothing on the LAN, the console included, can reach it.
- diykey sends each still as a 448 px JPEG to `/v3/chat/completions` (OpenAI chat format), with
  `DIYKEY_VLM=openai`, `DIYKEY_VLM_URL` and `DIYKEY_VLM_MODEL` set by the override.
- It runs at low GPU queue priority, so a detector on the same GPU (Frigate, for example) is
  served first.
- Compiled GPU kernels are kept in the `vlm-cache` volume (1.7 GB), so only the first start
  compiles.

**Host.** An Intel GPU bound to `i915` or `xe`, which gives it a render node `/dev/dri/renderD*`.
Find the Intel one (vendor `0x8086`) and its group, and pass in only that node (a second GPU,
NVIDIA for example, has its own node; leave it out):

```bash
for d in /sys/class/drm/renderD*; do echo "$d $(cat $d/device/vendor)"; done
stat -c %g /dev/dri/renderD128
```

**Turn it on.** Fetch the model (1.7 GB, into `deploy/docker/models/Qwen3-VL-2B-Instruct-int4-ov`):

```bash
cd deploy/docker
../../tools/fetch/fetch-vlm.sh
```

It downloads a pinned revision from Hugging Face and checks every file against
`tools/fetch/vlm/Qwen3-VL-2B-Instruct-int4-ov.sha256`; run again, it fetches only files that do
not match. The model is not in the image or the repository. To keep it elsewhere, pass the folder
(`../../tools/fetch/fetch-vlm.sh /srv/models/qwen3-vl`) and set the same one as `DIYKEY_VLM_DIR`
in `.env`.
Then in `.env`:

```bash
COMPOSE_FILE=compose.yaml:compose.vlm.yaml
DIYKEY_RENDER_DEVICE=/dev/dri/renderD128
DIYKEY_RENDER_GID=993                # from stat -c %g; the image has no render group
```

and `docker compose up -d`. `docker compose logs -f vlm` shows the model load.

**What to plan for:**

| | |
|---|---|
| Memory | about 2.5 GB of system RAM while running (most of it GPU buffers); about 4.4 GB while the first start compiles |
| Start | slower the first time, while it compiles; a few seconds with the compile cache |
| Summary | about a second per still; longer while a detector keeps the GPU busy |

**Turn it off.** Drop `compose.vlm.yaml` from `COMPOSE_FILE` and `docker compose up -d
--remove-orphans`. diykey then falls back to `DIYKEY_VLM=off` from `diykey.env` and does not
advertise AI Summary to Protect. `docker volume rm diy-key_vlm-cache` frees the compile cache.

**Licences.** Qwen3-VL-2B-Instruct is Apache-2.0 (Alibaba Qwen), as is OpenVINO's export of it
and OpenVINO Model Server (Intel). Both are fetched from their publishers; neither is
redistributed here.

## Deep Understanding

In deep mode, Protect stops asking the key for tags and asks it to describe each detection
session instead: a sentence from the VLM, plus `key:value` labels for the session's main object
(person, vehicle or animal) that Protect's session search uses. A vehicle session gets a
`color:` label from the vehicle's own crop (none at night), so a search such as "a white car"
keeps to white cars.

**Turn it on.** The VLM must be running ([AI Summary (VLM)](#ai-summary-vlm)). Then in
`diykey.env`:

```bash
DIYKEY_DEEP_MODE=1
```

`docker compose up -d`, reload Protect in the browser, and turn on Deep Understanding
in Protect. Person sessions also get re-ID vectors from the OSNet model in the image. The key's
log shows one line per session: `describe <ids> pass=...: POST ... -> 200`.

**Attributes.** Protect sends its own questions for each kind of object (age range, what a
person carries, a vehicle's body style and use, ...). To have the VLM answer them on the main
object's crop, add:

```bash
DIYKEY_DESCRIBE_ATTRS=1
```

The log then shows `describe attributes (person): [...]` per session. Each description takes a
few seconds longer, which Protect still accepts. Answers Protect has no value for, and
placeholders such as "unknown", are dropped. A 2B model sometimes guesses wrong, most often on
what it can't see well, such as a vehicle's use or a person's hair. `DIYKEY_VLM_ATTR_TIMEOUT`
limits each attribute request, and `DIYKEY_VLM_VEHICLE_DETAIL=1` also keeps a vehicle's brand,
model and year, which a small VLM often gets wrong
([settings](../reference/settings.md#ai-summary-and-deep-understanding)).

**Slow hardware.** The key describes one session at a time, so in a burst a session can wait
for the ones before it. A description may take as long as it needs until
`DIYKEY_DESCRIBE_DEADLINE_S`, counted from when Protect asked for it; after that the key reports
it failed, since Protect gives up on it at 3 minutes anyway. Keep it under 180 (default 170).
`DIYKEY_VLM_TIMEOUT` (default 14 s) limits one request for the sentence, for an AI Summary and a
description alike: raise it when your VLM is slower, but a summary you open in the app still has
to arrive within Protect's 15 s ([settings](../reference/settings.md#ai-summary-and-deep-understanding)).

To search sessions by their descriptions, add [Deep Analysis search](#deep-analysis-search).

**Turn it off.** Turn Deep Understanding off in Protect, or remove `DIYKEY_DEEP_MODE` and
`docker compose up -d`. Descriptions already written stay.

## Speech to text

When a camera hears someone speaking, Protect makes an audio event and asks the AI Key to
transcribe it. The transcript is shown with the event, as captions while it plays, and is
searchable. diy-key fetches the event's audio from the console, turns it into 16 kHz mono WAV with
ffmpeg and sends it to a speech-to-text server: OpenVINO Model Server (OVMS) with OpenVINO's export
of OpenAI Whisper, in another container. `compose.stt.yaml` adds it:

- `stt` joins the key's network namespace and listens on `127.0.0.1:8001` only (the VLM has
  8000), so nothing on the LAN can reach it.
- diykey posts each event's audio to `/v3/audio/transcriptions` (OpenAI format), with
  `DIYKEY_STT=openai`, `DIYKEY_STT_URL` and `DIYKEY_STT_MODEL` set by the override, and posts the
  sentences back to Protect with their wall-clock times.
- It runs at low GPU queue priority, like the VLM. Compiled GPU kernels are kept in the
  `stt-cache` volume (1.7 GB), so only the first start compiles.

**Privacy.** This writes what people say near your cameras into the console's database, word for
word, where anyone who can see the events can read and search it. It is off until you add
`compose.stt.yaml`. Protect also has its own Speech to Text setting, with a camera list. To be
sure a camera is never transcribed whatever Protect asks, list the cameras that may be in
`diykey.env`:

```bash
DIYKEY_STT_CAMERAS=<camera id>,<camera id>
```

Camera ids are Protect's: the key's log shows them (`speechToText refused for camera <id>`, and
the `camera` of each request). diykey refuses the task for any camera not listed, before it
fetches any audio. Unset (or empty) allows every camera Protect
sends. Transcripts are not written to diykey's log; `DIYKEY_DEBUG=true` writes them.

**Language.** Whisper detects it. To fix it, set `DIYKEY_STT_LANGUAGE` (ISO 639-1, e.g. `en`)
in `diykey.env`.

**Turn it on.** Needs the same Intel GPU render node and group as the VLM ([AI Summary
(VLM)](#ai-summary-vlm), "Host"). Fetch the model (1.6 GB, into
`deploy/docker/models/whisper-large-v3-turbo-fp16-ov`):

```bash
cd deploy/docker
../../tools/fetch/fetch-stt.sh
```

It downloads a pinned revision from Hugging Face and checks every file against
`tools/fetch/stt/whisper-large-v3-turbo-fp16-ov.sha256`. To keep it elsewhere, pass the model and
folder (`../../tools/fetch/fetch-stt.sh whisper-large-v3-turbo-fp16-ov /srv/models/whisper`) and
set the folder as `DIYKEY_STT_DIR` in `.env`. Then in `.env`:

```bash
COMPOSE_FILE=compose.yaml:compose.stt.yaml       # or compose.yaml:compose.vlm.yaml:compose.stt.yaml
DIYKEY_RENDER_DEVICE=/dev/dri/renderD128
DIYKEY_RENDER_GID=993                # from stat -c %g; the image has no render group
```

and `docker compose up -d`. The key's log shows `STT warm-up took ...`, and one line per event:
`speechToText event=... camera=...: 4 segments, 322 chars, fetch=... wav=... stt=...; POST ->
200`. Protect shows the Speech to Text setting once the key advertises it; turn it on there too.

**Which model.** The time per event grows with its length.

| Model | Device | Use it when | Memory |
|---|---|---|---|
| Whisper large-v3-turbo (default) | iGPU | the host has an Intel GPU: the most accurate, a few seconds for a short speech event | about 2.4 GB |
| Whisper large-v3-turbo | CPU, 4 threads | the same accuracy with the GPU kept free: about twice as slow | about 3.1 GB |
| Whisper base | CPU, 4 threads | no Intel GPU, or to save memory: under a second for a short event, but gets more words wrong | about 0.4 GB |

The first start on the iGPU compiles for a few seconds; later starts use the compile cache.
Camera audio (distance, wind, several people) is harder than clear speech, which is why
large-v3-turbo is the default.

**On the CPU.** To keep the GPU free, or for the light model, set in `.env`:

```bash
DIYKEY_STT_GRAPH=./stt-cpu
DIYKEY_STT_DIR=./models/whisper-base-fp16-ov     # after ../../tools/fetch/fetch-stt.sh whisper-base-fp16-ov
```

`stt-cpu/graph.pbtxt` runs on 4 CPU threads; large-v3-turbo works there too (leave
`DIYKEY_STT_DIR` unset). The override still passes the render device; on a host without an Intel
GPU, remove `devices` and `group_add` from a copy of `compose.stt.yaml`.

**Silence and noise.** Whisper is known to write words that were never said into silence
("Thank you."). diykey sends no audio that is digital silence, and drops lines that have no letter
or digit (Whisper writes "." for noise). An event with nothing left completes in Protect with no
transcript.

**Turn it off.** Drop `compose.stt.yaml` from `COMPOSE_FILE` and `docker compose up -d
--remove-orphans`. diykey then stops advertising speech to text and refuses Protect's task.
Transcripts already stored stay in the console. `docker volume rm diy-key_stt-cache` frees the
compile cache.

**Licences.** Whisper large-v3-turbo is MIT and Whisper base Apache-2.0 (OpenAI), as are
OpenVINO's exports of them; OpenVINO Model Server is Apache-2.0 (Intel). Both are fetched from
their publishers; neither is redistributed here.

## Deep Analysis search

In deep mode, Protect asks the key to describe each detection session in a sentence. Deep
Analysis search finds sessions by those descriptions ("a man walking a dog at night").
Protect returns no results from an AI Key that lacks any of these three, so
`compose.session-search.yaml` adds them together:

- **Text vectors.** diykey encodes each description and each search with multilingual-e5-small
  (`DIYKEY_E5_MODEL`). Find Anything keeps using CLIP.
- **Keyword search.** postgres is built from `deploy/postgres/postgres-hybrid/Dockerfile`: the same pgvector
  image plus VectorChord-bm25, pg_tokenizer, PL/Python and the e5 tokenizer. When the key
  connects, Protect adds a keyword (BM25) index to its session table and a `rerank()` function.
- **Reranking.** Protect's `rerank()` sends the best 30 or fewer candidates to
  `127.0.0.1:8123`. diykey answers there with a small cross-encoder (`DIYKEY_RERANK_MODEL`).
  postgres shares diykey's network namespace, and the port is on loopback only.

**Before you start.** Deep mode must already work ([Deep Understanding](#deep-understanding)):
a VLM, `DIYKEY_DEEP_MODE=1` in `diykey.env`, and Deep Analysis on in Protect. Only sessions described
after this is on can be found: older descriptions have no vector.

**Turn it on.** Fetch the two models (580 MB, into `deploy/docker/models/`):

```bash
cd deploy/docker
../../tools/fetch/fetch-session-search.sh
```

Then in `.env` add the override, after `compose.vlm.yaml`:

```bash
COMPOSE_FILE=compose.yaml:compose.vlm.yaml:compose.session-search.yaml
```

and `docker compose up -d --build`. This builds the PostgreSQL image, which takes a minute, and
keeps the database volume. diykey restarts too, and Protect sets up its search objects when the
key reconnects. To check:

```bash
docker compose exec postgres psql -U postgres -d unifi-protect -c '\d "smartDetectSessionsSearch"'
```

lists a `descBm25` column. In diykey's log, `NL_PARSE ... -> e5 embed 384` marks a search and
`rerank: N documents` its reranking.

**Cost.**

| | |
|---|---|
| Disk | 580 MB of models; the PostgreSQL image is 80 MB larger |
| Memory | about 0.9 GB more in diykey (e5 0.75 GB, the reranker 0.13 GB) |
| CPU | a few milliseconds per description or search; about 0.1 s to rerank one search |

**Languages.** e5 understands many languages, but the reranker is English-only, and Protect
hides results it scores low. A search in another language therefore usually shows nothing. To
try another cross-encoder, put its folder (one `.onnx` and its `tokenizer.json`) under
`deploy/docker/models` and set `DIYKEY_RERANK_MODEL=/models/<folder>` in `.env`. Its scores then need
`DIYKEY_RERANK_MIDPOINT` and `DIYKEY_RERANK_TEMPERATURE` in `diykey.env`
([models.md](../reference/models.md#deep-analysis-search)).

**Turn it off.** First remove what Protect added, since the plain image can't read it:

```bash
docker compose exec postgres psql -U postgres -d unifi-protect \
    -c 'DROP EXTENSION IF EXISTS vchord_bm25, pg_tokenizer, plpython3u CASCADE'
```

Then drop `compose.session-search.yaml` from `COMPOSE_FILE` and `docker compose up -d`. Session
search returns nothing again. The descriptions stay.

**Licences.** multilingual-e5-small is MIT (Microsoft). ms-marco-MiniLM-L6-v2 is Apache-2.0
(sentence-transformers). pg_tokenizer is Apache-2.0 (TensorChord); its library also carries
built-in tokenizer vocabularies that diy-key does not use, among them Gemma's (Google's Gemma
terms). PL/Python is under the PostgreSQL licence. **VectorChord-bm25 is dual-licensed AGPL-3.0 or Elastic License 2.0**
(TensorChord), used here under the AGPL like diy-key; if you pass on an image you built, its
AGPL terms apply to that extension. All of them are fetched from their publishers when you build
or fetch; none is redistributed here.

## Package detection

On the cameras you list, diy-key looks for parcels left in view and adds each new one to the
event Protect sent it, as a **package** detection:

- a detection tile with its own thumbnail, on the event;
- tags `package`, `cardboard box` and `box`, and a search row: Find Anything "package" or
  "parcels at the door" finds the parcel itself;
- an Alarm Manager **AI Trigger** with the sentence "package" on that camera fires when a parcel
  arrives.

It is sent once per delivery: a parcel still in the same spot at the next event is not sent
again, so the AI Trigger does not fire at every event while it sits there. When its spot has
been seen empty at three events in a row, the next parcel there counts as a new delivery.

**What it is not.** It does not add Protect's own Package detection: the event's type does not
change, and Protect's Package notification, its "Package" trigger and the Package filter need a
camera that detects packages itself (a doorbell with a package lens). It does not say when a
parcel is picked up. A real AI Key does none of this; it is diy-key's own feature, off unless
you turn it on.

**Turn it on.** In `.env`, `DIYKEY_WITH_PACKAGE=1`, then `docker compose up -d --build`. The
build downloads 0.6 GB of weights and adds 343 MB to the image. Then in `diykey.env`:

```bash
DIYKEY_PACKAGE_MODEL=/opt/diy-key/diykey/models/package/owlv2-package.onnx
DIYKEY_PACKAGE_CAMERAS=<camera id>,<camera id>
```

Camera ids are Protect's: each event's `timing` line in the key's log shows its `camera=`. Then
`docker compose up -d`. For the alert, add an Alarm Manager rule with the trigger **AI
Trigger**, the sentence `package`, and the front-door camera as its scope. Protect reads a rule's
sentence once, when the rule is saved: a rule saved with an older diy-key, which did not know
the word, has to be saved again.

It works best with **CLIP** (in the image by default) and **RAM++** (`DIYKEY_WITH_RAM_PLUS=1`):

- without CLIP, a package still gets its tile, but no search row and no AI Trigger;
- with RAM++, each parcel the detector finds is checked on its own crop, and the detector's
  score can be lower; without it the score must clear `DIYKEY_PACKAGE_MIN` + 0.1.

Raise `DIYKEY_PACKAGE_MIN` (default 0.25) if bins or mats come through. `DIYKEY_PACKAGE_FRAMES`
and `DIYKEY_PACKAGE_DEVICE` are in [settings](../reference/settings.md#package-detection).

**Plan for**, on the listed cameras only (other cameras cost nothing):

- a second or more of CPU per frame, so a few seconds more per event with the default two
  frames;
- with RAM++ on the CPU, a few seconds more for each parcel it checks (at most five per event;
  much less on an Intel GPU), so a parcel sitting in view costs that at every event;
- about 1.5 GB more memory with onnxruntime, 1 GB with `DIYKEY_PACKAGE_DEVICE=CPU-OV`, loaded at
  start.

**Log lines.**

```
package detector: /opt/diy-key/diykey/models/package/owlv2-package.onnx on onnxruntime CPU, prompts a package, a parcel, ...
package warm-up took 2.2 s
event <id>: package 300000 at [484, 795, 35, 48], score 0.46 (needs 0.25), confidence 64, RAM++ package 0.77, cardboard box 0.89, box 0.95
event <id>: package at [484, 795, 35, 48] still there (score 0.46); not sent again
package: spot [484, 795, 35, 48] empty at 3 events; forgotten
```

The event's `timing` line shows `package=<ms>/<frames>`. What diy-key remembers per camera is in
the `state` volume, `package_memory/`.

**Turn it off.** Empty `DIYKEY_PACKAGE_CAMERAS` or `DIYKEY_PACKAGE_MODEL` and
`docker compose up -d`. Package detections already sent stay on their events.

**Licence.** OWLv2's weights are Apache-2.0 (Google); `OWLV2-LICENSE` sits next to the model.

## Tests

The unit tests run in a build stage of their own, from the repository root:

```bash
docker build -f deploy/docker/Dockerfile --target test .
```

The build fails if a test fails. The runtime image has no tests in it.
