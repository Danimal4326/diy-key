<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# DIY-Key in Docker (Linux x86-64, CPU)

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
| RAM tags, Second Stage Verification, retroactive processing | with your model | mount a COCO ONNX detector, set `DIYKEY_RAM_MODEL` |
| RAM++ tags | with your model | mount the export, set `DIYKEY_RAM_PLUS_MODEL` |
| Find Anything (CLIP), AI summary (VLM), face enhancement | no | no torch / VLM / GFPGAN in the image; summary and enhancement are hidden from Protect in the example settings |

Everything runs on the CPU (onnxruntime).

## Layout

```
docker/
├── Dockerfile               # python:3.11-slim-bookworm + diykey/ + face/plate models
├── Dockerfile.dockerignore  # only diykey/ goes into the build, without state or models
├── compose.yaml             # diykey + pgvector/pgvector:0.8.0-pg17
├── .env.example             # network + identity (compose variables)
├── diykey.env.example       # AI settings (container environment)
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

PostgreSQL shares the key's network namespace (`network_mode: service:diykey`), so `:5432` is on
the key's address like on the real device. If you recreate the `diykey` container on its own,
recreate `postgres` too (`docker compose up -d` does both).

## Setup

```bash
cd docker
cp .env.example .env                 # network, console address, identity
cp diykey.env.example diykey.env     # AI settings
openssl rand -hex 24 > pg_superuser.secret
mkdir -p models                      # detector etc., see below
docker compose up -d --build
docker compose logs -f diykey
```

Then click **Adopt** on the `AI Key` in Protect.

`.env`, `diykey.env`, `pg_superuser.secret` and `models/` are git-ignored.

**Identity.** Set `DIYKEY_MAC` (Ubiquiti OUI `FC:EC:DA` plus three bytes unique on your LAN),
`DIYKEY_DEVICE_ID` and `DIYKEY_GUID` (two `uuidgen` values) once. Protect pins them, and the TLS
keypair in the `state` volume, at adoption: do not change them or drop the volume while adopted.

**PostgreSQL.** `init/10-unifi-protect.sql` creates the `unifi-protect` superuser role and
database the console expects, with the real device's default password, on the first start of an
empty volume. Protect connects over SSL (a self-signed certificate is made on first start; the
console does not check it), runs its own schema migration and later rotates the password;
DIY-Key applies the new one as OS user `postgres` over the shared `/var/run/postgresql` socket.
`pg_superuser.secret` is the local `postgres` superuser's password; the image's default
`pg_hba.conf` accepts password logins from any address, so keep it strong.

## Models

Mount a host folder at `/models` (default `docker/models`, or `DIYKEY_MODELS_DIR` in `.env`) and
point `diykey.env` at the files in it:

| File | Setting | Source |
|---|---|---|
| COCO detector, e.g. `yolov9-s-320.onnx` | `DIYKEY_RAM_MODEL` | an Ultralytics-style anchor-free ONNX export (output `[1, 84, N]`) |
| `ram_plus/ram_plus.onnx` + `ram_plus_tags.txt` + `ram_plus_thresholds.txt` | `DIYKEY_RAM_PLUS_MODEL` | an ONNX export of RAM++ (optional) |
| `ram_tags.csv` | `DIYKEY_RAM_TAGS` | Protect's tag list, copied from your own console (optional; do not redistribute) |

Restart after changing settings: `docker compose restart diykey`.

## Operations

```bash
docker compose ps
docker compose logs -f diykey
docker compose up -d --build         # after git pull
```

Roll back: remove the AI Key in Protect, then `docker compose down`. `down -v` also deletes the
database and the adopted identity; the next start is a new device that must be adopted again.

## Tests

The unit tests run in the built image:

```bash
docker build -f docker/Dockerfile -t diy-key .
docker run --rm --network none diy-key python -m unittest discover -s tests
```
