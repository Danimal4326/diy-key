<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# DIY-Key in Docker (Linux x86-64)

A container image and a compose file for running DIY-Key on an ordinary x86-64 Linux host with
Docker, next to its PostgreSQL. The image is built from this checkout; nothing vendor-made is in
it. For the Orange Pi / systemd runtime see [`linux.md`](linux.md), for macOS
[`macos.md`](macos.md).

## What you get

| Feature | In the image | Notes |
|---|---|---|
| Discovery, adoption, ucp4, firmware update (simulated) | yes | `DIYKEY_FW_DOWNLOAD=0`: nothing is downloaded |
| Face recognition | yes | YuNet + SFace (OpenCV zoo, pinned, sha256-checked) |
| Licence plates | yes | fast-alpr, models fetched at build time |
| RAM tags, Second Stage Verification, retroactive processing | yes | YOLOv9-s 320 px, built by `scripts/model_export/` during the image build |
| RAM++ tags | optional | `DIYKEY_WITH_RAM_PLUS=1` in `.env` builds it in; then set `DIYKEY_RAM_PLUS_MODEL` |
| Find Anything (CLIP), face enhancement | no | no torch / GFPGAN in the image; enhancement is hidden from Protect in the example settings |
| AI summary (VLM) | optional | a second container on an Intel GPU: [AI Summary (VLM)](#ai-summary-vlm); otherwise hidden from Protect |

Everything runs on the CPU (onnxruntime), or the detector and RAM++ on an Intel GPU: see
[Intel GPU (OpenVINO)](#intel-gpu-openvino).

## Layout

```
docker/
├── Dockerfile               # model export stage, then python:3.11-slim-bookworm + diykey/ + models
├── Dockerfile.dockerignore  # only diykey/ and scripts/model_export/ go into the build
├── compose.yaml             # diykey + pgvector/pgvector:0.8.0-pg17
├── compose.igpu.yaml        # optional: detector and RAM++ on the Intel GPU
├── pg-entrypoint.sh         # PostgreSQL: SSL certificate and pg_hba.conf, then the image's entrypoint
├── .env.example             # network + identity (compose variables)
├── diykey.env.example       # AI settings (container environment)
├── compose.vlm.yaml         # optional: AI Summary (VLM) server on the Intel GPU
├── fetch-vlm.sh             # downloads and checks its model
├── vlm/                     # its OVMS graph and the model's checksums
└── init/10-unifi-protect.sql
```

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

## Setup

```bash
cd docker
cp .env.example .env                 # network, console address, identity
cp diykey.env.example diykey.env     # AI settings
openssl rand -hex 24 > pg_superuser.secret
mkdir -p models                      # optional files, see below
docker compose up -d --build
docker compose logs -f diykey
```

Then click **Adopt** on the `AI Key` in Protect.

`.env`, `diykey.env`, `pg_superuser.secret`, `models/` and `pg-ssl/` are git-ignored.

**Identity.** Set `DIYKEY_MAC` (Ubiquiti OUI `FC:EC:DA` plus three bytes unique on your LAN),
`DIYKEY_DEVICE_ID` and `DIYKEY_GUID` (two `uuidgen` values) once. Protect pins them, and the TLS
keypair in the `state` volume, at adoption: do not change them or drop the volume while adopted.

**PostgreSQL.** `init/10-unifi-protect.sql` creates the `unifi-protect` superuser role and
database the console expects, with the real device's default password, on the first start of an
empty volume. Protect connects over SSL, runs its own schema migration and later rotates the
password; DIY-Key applies the new one as OS user `postgres` over the shared
`/var/run/postgresql` socket.

Access matches upstream's `scripts/diykey_pg_init.sh`. On every start, `pg-entrypoint.sh` sets
`ssl = on` and writes `pg_hba.conf` from `DIYKEY_CONSOLE_HOST`:

```
local   all            all                          trust          # diy-key, over the shared socket
hostssl unifi-protect  unifi-protect  <console>/32  scram-sha-256  # Protect, SSL only
```

Nothing else is admitted over TCP: no connection without SSL, from another address, to another
database, or as the `postgres` superuser (`pg_superuser.secret` is then only the local
superuser's password, which the image requires). The file lives outside the data volume, so
after changing `DIYKEY_CONSOLE_HOST` a `docker compose up -d` applies it.

The console does not check the server certificate (confirmed live), so a self-signed one
(`CN=diy-key`, 10 years) is made the first time the container starts, and again if the
container is recreated. To use your own, put `server.crt` and `server.key` in `docker/pg-ssl/`
(or the folder named by `DIYKEY_PG_SSL_DIR` in `.env`); they are copied in on every start.

## Models

The image build runs [`scripts/model_export/`](../scripts/model_export/README.md) in a separate
stage: it downloads the pinned YOLOv9 code and weights, exports the detector and checks it, and
only the ~28 MB ONNX file reaches the image. The first build downloads torch and takes a few
minutes; later builds reuse Docker's cache. With `DIYKEY_WITH_RAM_PLUS=1` in `.env` the same
stage also builds RAM++ (~1.85 GB in the image, several GB of RAM while building); uncomment
`DIYKEY_RAM_PLUS_MODEL` in `diykey.env` to use it.

A host folder is mounted read-only at `/models` (default `docker/models`, or `DIYKEY_MODELS_DIR`
in `.env`) for files that are not built in:

| File | Setting | Source |
|---|---|---|
| `ram_tags.csv` | `DIYKEY_RAM_TAGS` | Protect's tag list, copied from your own console (optional; do not redistribute) |
| your own detector or RAM++ export | `DIYKEY_RAM_MODEL` / `DIYKEY_RAM_PLUS_MODEL` | replaces the built-in one |

**RAM++ and `ram_tags.csv`.** Protect keeps a tag only if it is an enabled row of its own
`ram_tags.csv` and drops the rest. That file is Ubiquiti's, so it is not in the image or the
repository. Without it, diy-key keeps only a built-in set of about 30 RAM++ tags that Protect
is known to accept. RAM++ then costs about 2.8 GB of memory and 2.5 s per task on the CPU for a
few extra tags, which is why the image builds it only on request. With the file copied from
your own console (`/usr/share/unifi-protect/app/fixtures/ram_tags.csv`, set
`DIYKEY_RAM_TAGS=/models/ram_tags.csv`), about 2,600 of RAM++'s 4,585 tags get through, and
RAM++ is worth turning on. The detector's tags (person, car, dog, …) do not depend on the file.

Restart after changing settings: `docker compose restart diykey`. After changing
`DIYKEY_WITH_RAM_PLUS`, rebuild: `docker compose up -d --build`.

## Intel GPU (OpenVINO)

On a host with an Intel GPU, the detector and RAM++ can run on it through OpenVINO, which takes
their load off the CPU. On an Arrow Lake iGPU the detector took about 11 ms and RAM++ about
0.27 s per image. diy-key asks for low GPU priority, so an NVR detector on the same iGPU
(Frigate, for example) is scheduled first. Face recognition and licence plates stay on the CPU.

The iGPU image also carries Intel's GPU compute runtime (OpenCL, compute-runtime 25.13 with
IGC 2.10, from Intel's GitHub releases, sha256-pinned) and OpenVINO: about 450 MB more.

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
to `GPU`). Check the log:

```
OpenVINO: /opt/diy-key/diykey/models/yolov9-s-320.onnx on GPU.0 (Intel(R) Graphics (iGPU), f16, ...)
```

If the GPU cannot be opened, diy-key logs `OpenVINO GPU unavailable ...; using onnxruntime` and
runs on the CPU. OpenVINO's telemetry is turned off in the image (`OPENVINO_TELEMETRY_OPTOUT=1`).

**Fall back to the CPU.** Remove the `COMPOSE_FILE` line (or stop passing `-f compose.igpu.yaml`)
and run `docker compose up -d`. Without `DIYKEY_ACCEL` the same image runs everything on the CPU,
so no rebuild is needed.

## Operations

```bash
docker compose ps
docker compose logs -f diykey
docker compose up -d --build         # after git pull
```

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

**Turn it on.** Fetch the model (1.7 GB, into `docker/models/Qwen3-VL-2B-Instruct-int4-ov`):

```bash
cd docker
./fetch-vlm.sh
```

It downloads a pinned revision from Hugging Face and checks every file against
`vlm/Qwen3-VL-2B-Instruct-int4-ov.sha256`; run again, it fetches only files that do not match.
The model is not in the image or the repository. To keep it elsewhere, pass the folder
(`./fetch-vlm.sh /srv/models/qwen3-vl`) and set the same one as `DIYKEY_VLM_DIR` in `.env`.
Then in `.env`:

```bash
COMPOSE_FILE=compose.yaml:compose.vlm.yaml
DIYKEY_RENDER_DEVICE=/dev/dri/renderD128
DIYKEY_RENDER_GID=993                # from stat -c %g; the image has no render group
```

and `docker compose up -d`. `docker compose logs -f vlm` shows the model load.

**Cost**, measured on a Core Ultra 9 285K (Arrow Lake iGPU):

| | |
|---|---|
| Memory | about 2.5 GB of system RAM while running (0.6 GB process, 1.9 GB GPU buffers); about 4.4 GB while the first start compiles |
| Start | 12 s the first time, 2.4 s with the compile cache |
| Summary | 0.8-1.1 s per still, the first after a start about 1.4 s; 1.6-1.9 s while a detector keeps the GPU busy |

**Turn it off.** Drop `compose.vlm.yaml` from `COMPOSE_FILE` and `docker compose up -d
--remove-orphans`. diykey then falls back to `DIYKEY_VLM=off` from `diykey.env` and does not
advertise AI Summary to Protect. `docker volume rm diy-key_vlm-cache` frees the compile cache.

**Licences.** Qwen3-VL-2B-Instruct is Apache-2.0 (Alibaba Qwen), as is OpenVINO's export of it
and OpenVINO Model Server (Intel). Both are fetched from their publishers; neither is
redistributed here.

## Tests

The unit tests run in the built image:

```bash
docker build -f docker/Dockerfile -t diy-key .
docker run --rm --network none diy-key python -m unittest discover -s tests
```
