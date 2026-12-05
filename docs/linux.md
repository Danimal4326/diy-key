<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# DIY-Key on Linux (Orange Pi 5 Plus / RK3588)

How to run the AI work on the deployed runtime: Debian/Ubuntu on an Orange Pi 5 Plus, one
systemd unit per instance, a system PostgreSQL with pgvector. For macOS see
[`macos.md`](macos.md).

## What runs where

| | macOS (`diykey_service.sh`) | Linux (this doc) |
|---|---|---|
| Process supervision | shell wrapper, `~/.diy-key/<name>/` | systemd, `core/instance_manager.py` |
| Address | `ifconfig <if> alias` | macvlan child interface (or a real NIC) |
| State | `~/.diy-key/<name>/state/` | `diykey/instances/<name>/` |
| PostgreSQL | per-instance cluster in `pg/` | system cluster on `:5432` (role/db `unifi-protect`) |
| Rotated PG password | `DIYKEY_PG_SOCKET=<name>/pg` | automatic: psql as `postgres` over `/var/run/postgresql` |
| Settings file | `~/.diy-key/<name>/diykey.env` | `<state-dir>/diykey.env` (unit `EnvironmentFile`) |

The AI code itself is platform-neutral: the COCO detector runs through `onnxruntime`
(CPUExecutionProvider), and CLIP uses whichever of MPS/CUDA/CPU torch finds. Nothing in
`ram_tagger`, `clip_embed`, `nl_search`, `second_verifier`, `clip_fetch` or `firmware` is
macOS-specific.

## Dependencies

```bash
sudo apt-get install -y python3-venv ffmpeg postgresql isc-dhcp-client
# Also install postgresql-server-dev-<major> and postgresql-<major>-pgvector for your
# release (Debian 13 is PG17, Ubuntu 24.04 is PG16). The DHCP client is only needed
# when create runs without --ip.

python3 -m venv ~/diykey-venv
. ~/diykey-venv/bin/activate
pip install -r diykey/requirements.txt
# Optional AI stacks, only for the features you enable:
# pip install -r diykey/requirements-clip.txt   # DIYKEY_CLIP
# pip install -r diykey/requirements-clip-openvino.txt  # DIYKEY_CLIP_MODEL (no torch)
# pip install -r diykey/requirements-lpr.txt    # DIYKEY_LPR
# pip install -r diykey/requirements-vlm.txt    # DIYKEY_VLM=transformers
# pip install -r diykey/requirements-openvino.txt  # DIYKEY_ACCEL=openvino (Intel GPU)
```

`onnxruntime` (RAM tags, verification) is a normal aarch64 wheel. `torch` + `open_clip_torch`
live in `requirements-clip.txt` because they are large and CPU CLIP is slow; leave Find
Anything off unless you want it on the board. On x86-64, `DIYKEY_CLIP_MODEL` runs the same model
through OpenVINO instead (CPU, or an Intel iGPU with `DIYKEY_CLIP_DEVICE=GPU`), without torch.

## PostgreSQL for AI results

Protect connects directly to the key's database and writes `ramDetections` and the session
search tables there. A RAM-only instance can skip this; Find Anything, alarms and tap-to-find
need it. Use the same role and database as the real key, then allow the console:

```bash
sudo -u postgres createuser --superuser unifi-protect
sudo -u postgres createdb -O unifi-protect unifi-protect
sudo -u postgres psql -c "ALTER ROLE \"unifi-protect\" PASSWORD 'unifi-protect';"
sudo -u postgres psql -d unifi-protect -c "CREATE EXTENSION IF NOT EXISTS pg_freespacemap;"
# /etc/postgresql/<major>/main/postgresql.conf: listen_addresses = '*'
# /etc/postgresql/<major>/main/pg_hba.conf:
#   hostssl unifi-protect unifi-protect <console-ip>/32 scram-sha-256
#   (as root, DIY-Key keeps a rule like this pointed at the adopted console on each ucp4
#   connect, and reloads; DIYKEY_PG_HBA_SYNC=0 leaves the file alone)
sudo systemctl restart postgresql
```

The console runs its own schema migration. The default password is the real device's default;
change it on both sides if the network is not isolated.

**Deep Analysis search (optional, x86-64 Debian/Ubuntu with PostgreSQL 17).** Protect returns
no session search results unless this database also has VectorChord-bm25, pg_tokenizer and
PL/Python, and diy-key runs the two text models (`DIYKEY_E5_MODEL`, `DIYKEY_RERANK_MODEL`,
[models.md](models.md#deep-analysis-search)). `docker/postgres-hybrid/Dockerfile` has the pinned
package versions and their sha256; on the host the same steps are:

```bash
sudo apt install ./postgresql-17-vchord-bm25_<version>-1_amd64.deb \
    ./postgresql-17-pg-tokenizer_<version>-1_amd64.deb postgresql-plpython3-17
docker/fetch-session-search.sh multilingual-e5-small /opt/diy-key-models/multilingual-e5-small
sudo install -D -m 644 /opt/diy-key-models/multilingual-e5-small/tokenizer.json \
    /usr/local/lib/e5-small/tokenizer.json   # Protect reads it from this path
# postgresql.conf:
#   shared_preload_libraries = 'vchord_bm25,pg_tokenizer'
#   search_path = '"$user", public, tokenizer_catalog, bm25_catalog'
sudo systemctl restart postgresql
```

Protect creates its search objects the next time the key connects. The reranker listens on
`127.0.0.1:8123`, which the database reaches because it runs on the same host. VectorChord-bm25
is AGPL-3.0 or ELv2 (used under the AGPL); the rest is Apache-2.0, MIT or the PostgreSQL licence.
The RK3588 board has no packages for these extensions.

## Configure an instance

Create the unit (identity is fixed at creation):

```bash
cd diykey
sudo "$HOME/diykey-venv/bin/python" core/instance_manager.py create main --parent-iface <board-nic> \
  --mac FCECDA000001 --device-id <device-id> --state-dir instances/main
```

The unit records the interpreter that runs `create`, so use the venv's python: plain
`sudo python3` writes `/usr/bin/python3` into `ExecStart` and the unit fails on the first
missing import.

Then put the AI settings in the per-instance env file the unit reads:

```bash
sudo tee /path/to/diy-key/diykey/instances/main/diykey.env >/dev/null <<'EOF'
# COCO ONNX detector (Ultralytics anchor-free export, e.g. pi-port's yolov9-s-320.onnx;
# scripts/model_export/ builds it).
DIYKEY_RAM_MODEL=/root/models/yolov9-s-320.onnx
# Find Anything (CLIP ViT-L/14 + the nl-search WebSocket). Optional, heavy.
# DIYKEY_CLIP=1
# Or the OpenVINO export of the same model (no torch); turns CLIP on by itself.
# DIYKEY_CLIP_MODEL=/root/models/clip-vit-l-14-openvino
# DIYKEY_CLIP_DEVICE=GPU   # Intel iGPU (needs Intel's GPU runtime); default CPU
# DIYKEY_NL_SEARCH=1
# DIYKEY_RAM_TAGS=/root/up/app/fixtures/ram_tags.csv
# DIYKEY_FW_DIR=/root/diy-key-firmware
# Features advertised to Protect are on by default, like the firmware. Set a key to 0/off to
# hide that capability; a missing model fails its task, not the device.
# DIYKEY_FACE=0          # hide face recognition
# DIYKEY_FACE_MODELS=/path/to/models
# DIYKEY_LPR=0           # hide licence plate recognition
# DIYKEY_LPR_OCR_MODEL=cct-s-v2-global-model  # or a local model folder: docs/models.md
# DIYKEY_FACE_ENHANCE=0  # hide face enhancement
# DIYKEY_FACE_ENHANCE_MODEL=/path/to/gfpgan_1.3.onnx
# DIYKEY_VLM=transformers  # AI summary on Linux (mlx is macOS only); needs pip install transformers
# DIYKEY_VLM_MODEL=/path/to/InternVL2.5-1B   # local checkpoint for transformers
# DIYKEY_VLM=openai       # or a VLM server with an OpenAI-compatible chat endpoint:
# DIYKEY_VLM_URL=http://127.0.0.1:8000/v3/chat/completions   # full URL (OVMS /v3, most others /v1)
# DIYKEY_VLM_MODEL=<model name the server expects>
# DIYKEY_DEEP_MODE=1      # Deep Understanding: describe sessions instead of tagging events (needs DIYKEY_VLM)
# DIYKEY_DESCRIBE_ATTRS=1 # and answer Protect's attribute questions with the VLM (any backend)
# DIYKEY_IDLE_UNLOAD_MIN=60  # free the VLM and face enhance after this many idle minutes
# DIYKEY_STT=openai       # speech to text via an OpenAI-compatible Whisper server; default off
# DIYKEY_STT_URL=http://127.0.0.1:8001/v3/audio/transcriptions   # full URL (OVMS /v3, most others /v1)
# DIYKEY_STT_MODEL=<model name the server expects>
# DIYKEY_STT_CAMERAS=<camera id>,<camera id>   # only these cameras; others refused before any fetch
# DIYKEY_STT_LANGUAGE=en  # unset = detected
# DIYKEY_ACCEL=openvino  # detector + RAM++ via OpenVINO; needs requirements-openvino.txt
# DIYKEY_OPENVINO_DEVICE=GPU  # Intel GPU (needs Intel's GPU runtime), or CPU
# DIYKEY_REID_MODEL=/root/models/osnet_ain_x1_0_msmt17.onnx  # person re-ID, onnxruntime CPU
# DIYKEY_REID_DEVICE=GPU  # re-ID on an Intel GPU via OpenVINO (pip install openvino), f32
# DIYKEY_E5_MODEL=/opt/diy-key-models/multilingual-e5-small     # Deep Analysis search (deep mode); DIYKEY_E5=1 alone does nothing
# DIYKEY_RERANK_MODEL=/opt/diy-key-models/ms-marco-MiniLM-L6-v2  # its reranker on 127.0.0.1:8123
# Package detection (off by default; docker.md, "Package detection"): adds package objects to
# events of the listed cameras only. export_owlv2.py builds the model.
# DIYKEY_PACKAGE_MODEL=/root/models/package/owlv2-package.onnx
# DIYKEY_PACKAGE_CAMERAS=<camera id>,<camera id>   # unset = no camera
# DIYKEY_PACKAGE_MIN=0.25   # detector score a parcel needs; +0.1 without RAM++
# DIYKEY_PACKAGE_FRAMES=2   # last key frames searched per event, a second or more each on the CPU
# DIYKEY_PACKAGE_DEVICE=CPU-OV  # OpenVINO CPU, or GPU; default onnxruntime CPU
# DIYKEY_TASK_WORKERS=1
# DIYKEY_TASK_QUEUE_MAX=200
EOF
sudo systemctl restart diy-key-instance-main
```

`EnvironmentFile` is `-`-prefixed, so a missing file does not stop the unit. Identity and
network stay in the unit (macvlan MAC, `--state-dir`); the env file is for the AI settings
only. The AI settings keys are in `scripts/diykey.env.example`; identity and network overrides
are in `core/config.py`.

**Firmware version.** At its first start a new instance asks Ubiquiti's firmware server for the
latest AI Key release and reports that version from then on (kept in `<state-dir>/fw_version.json`,
which Protect's firmware updates then move). If the server can't be reached it reports 2.2.8 and
tries again at the next start. To choose the version yourself, set `DIYKEY_FW_VERSION` (and
`DIYKEY_DISCOVERY_FW_VERSION` for discovery's long string) in the env file or `fw_version` in
`diykey.cfg` before the first start; `DIYKEY_FW_LOOKUP=0` skips the lookup for offline installs.

## Local web UI

The console runs with the instance on `127.0.0.1:8091` by default. Set
`DIYKEY_WEBUI_BIND=<address>` and `DIYKEY_WEBUI_ALLOW_REMOTE=1` in
`<state-dir>/diykey.env` to reach it from the LAN. It writes that same file; **Save and
restart** runs `systemctl restart` on the instance unit, and logs come from
`journalctl -u <unit>`. See [`webui.md`](webui.md) for the views, the access token and the
API.

## Verify

```bash
journalctl -u diy-key-instance-main -f
```

Expected once adopted: `WSS CONNECTED`, and with the detector configured, `RAM tagger: …` at
the first `recognizeKeyFrames` task followed by `event …: <description>` and
`POST …/recognize-anything -> 200`. With CLIP, `NL_PARSE … -> tags … embed 768` and
`nl-search connected to wss://<console>:7443/wss/nl-search/v1`.

## Known limits on this runtime

- **No NPU path for the new stages.** `stage5_faceid/` still uses `rknnlite`, but RAM tagging,
  CLIP and verification run on CPU via onnxruntime/torch. Feeding the detector through RKNN is
  not implemented.
- **One shared PostgreSQL.** The console's result database is the host cluster, so several
  instances on one board would share `:5432`; the macOS per-instance cluster is not used.
- **CLIP is untested on the board.** RAM tagging runs on the board's CPU; CLIP and Find Anything
  have not been tried there yet.
- `scripts/diykey_*.sh` remain the macOS service; the Linux path is systemd only.
