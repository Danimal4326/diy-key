<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# DIY-Key on Linux (Orange Pi 5 Plus / RK3588)

How to run the AI work on the deployed runtime: Debian/Ubuntu on an Orange Pi 5 Plus, one
systemd unit per instance, a system PostgreSQL with pgvector. For macOS see
[`macos.md`](macos.md).

## Quick start

Each key is a systemd unit on its own macvlan address on the console's LAN. Pick a free address
outside your router's DHCP pool first.

> [!NOTE]
> These steps haven't been run on 2.0 yet. If something differs, please open an issue.

```bash
sudo apt-get install -y python3-venv ffmpeg postgresql postgresql-<major>-pgvector
git clone https://github.com/hutchx86/diy-key && cd diy-key
python3 -m venv ~/diykey-venv && ~/diykey-venv/bin/pip install -c deploy/constraints.txt -e ".[lpr]"
sudo -u postgres psql < deploy/postgres/init.sql
```

Let the console reach PostgreSQL, then restart it (`sudo systemctl restart postgresql`):

```bash
# /etc/postgresql/<major>/main/postgresql.conf
listen_addresses = '*'
# /etc/postgresql/<major>/main/pg_hba.conf
hostssl unifi-protect unifi-protect 192.0.2.1/32 scram-sha-256    # your console's address
```

Create the key with its own address (it gets a fresh MAC and device ID), give it its settings,
then click **Adopt** on the `AI Key` device in Protect:

```bash
sudo "$HOME/diykey-venv/bin/python" diykey/core/instance_manager.py create main \
  --parent-iface eth0 --ip 192.0.2.18 --gateway 192.0.2.1 \
  --inference auto --inference-model /path/to/detector.onnx
sudo install -m 600 deploy/linux/diykey.env.example /var/lib/diy-key/main/diykey.env
sudoedit /var/lib/diy-key/main/diykey.env      # set DIYKEY_CONSOLE_HOST; delete the Identity lines
sudo systemctl restart diy-key-instance-main
journalctl -u diy-key-instance-main -f         # "WSS CONNECTED" once adopted
```

`--inference local` keeps the detector in the key. `auto` reuses a healthy
diy-inference daemon or installs one from `DIY_INFERENCE_INSTALLER` (or the
sibling checkout) using `--inference-model`. `remote=http://host:8090` uses an
existing daemon and `DIYKEY_MODELD_TOKEN` when set. The settings live in the
instance's separate `inference.env`, so copying `diykey.env.example` does not
overwrite them; `diykey.env` and the local console still override them.

Then switch the AI features on for your cameras in Protect: object indexing, face recognition,
licence plates, AI Summary, speech to text. [features.md](../reference/features.md) says where for each one.

Object tags need a detector model (`DIYKEY_RAM_MODEL`, see [Configure an instance](#configure-an-instance)).

## What runs where

| | macOS (`deploy/macos/service.sh`) | Linux (this doc) |
|---|---|---|
| Process supervision | shell wrapper, `~/.diy-key/<name>/` | systemd, `diykey/core/instance_manager.py` |
| Address | `ifconfig <if> alias` | macvlan child interface (or a real NIC) |
| State | `~/.diy-key/<name>/state/` | `/var/lib/diy-key/<name>/` |
| PostgreSQL | per-instance cluster in `pg/` | system cluster on `:5432` (role/db `unifi-protect`) |
| Rotated PG password | `DIYKEY_PG_SOCKET=<name>/pg` | automatic: psql as `postgres` over `/var/run/postgresql` |
| Settings file | `~/.diy-key/<name>/diykey.env` | `<state-dir>/diykey.env` (unit `EnvironmentFile`) |

The AI code itself is platform-neutral: the COCO detector runs through `onnxruntime`
(CPUExecutionProvider), and CLIP uses whichever of MPS/CUDA/CPU torch finds. Nothing in
`diykey/ai/` or `diykey/protocol/` is macOS-specific.

## Dependencies

```bash
sudo apt-get install -y python3-venv ffmpeg postgresql isc-dhcp-client
# Also install postgresql-server-dev-<major> and postgresql-<major>-pgvector for your
# release (Debian 13 is PG17, Ubuntu 24.04 is PG16). The DHCP client is only needed
# when create runs without --ip.

# From the repository root (Python 3.11 or newer):
python3 -m venv ~/diykey-venv
~/diykey-venv/bin/pip install -c deploy/constraints.txt -e ".[lpr]"
# Add the extras for the features you enable, e.g. ".[lpr,clip-openvino]":
#   clip           DIYKEY_CLIP=1 (torch + open_clip)
#   clip-openvino  DIYKEY_CLIP_MODEL (the OpenVINO export, no torch)
#   lpr            DIYKEY_LPR
#   vlm            DIYKEY_VLM=transformers
#   openvino       DIYKEY_ACCEL=openvino (Intel GPU)
#   (the Rockchip NPU needs a local rknn-toolkit-lite2 wheel, see Face recognition)
```

The install is editable: the venv runs the checkout in place, so a `git pull` needs no reinstall
unless `pyproject.toml` changed. `onnxruntime` (RAM tags) is a normal aarch64
wheel. `torch` + `open_clip_torch` are in the `clip` extra because they are large and CPU CLIP
is slow; leave Find Anything off unless you want it on the board. On x86-64,
`DIYKEY_CLIP_MODEL` runs the same model through OpenVINO instead (CPU, or an Intel iGPU with
`DIYKEY_CLIP_DEVICE=GPU`), without torch.

## Face recognition

The Docker image fetches the two face models; on a checkout, fetch them once from the repository
root:

```bash
mkdir -p diykey/models
z=https://github.com/opencv/opencv_zoo/raw/48b10fa505aeb51fbd127fc60a5c660040e823b7/models
curl -fsSL -o diykey/models/face_detection_yunet_2023mar.onnx \
  $z/face_detection_yunet/face_detection_yunet_2023mar.onnx
curl -fsSL -o diykey/models/face_recognition_sface_2021dec.onnx \
  $z/face_recognition_sface/face_recognition_sface_2021dec.onnx
```

This runs on the CPU, which is the default and the recommended setting on the board.

### Rockchip NPU (optional)

`DIYKEY_FACE_DEVICE=npu` moves face detection to the RK3588 NPU. Faces are still embedded on the
CPU.

> [!NOTE]
> In a 2026-11 test on 100 face crops from 83 to 493 px, the NPU detector (RetinaFace, 320 px
> input) did worse than the CPU one (YuNet): 80 faces against 91 at the thresholds in use, and
> 12 ms against 4.6 ms. The comparison has not been repeated on 2.0.

It needs three things:

- **The runtime.** Install the key first:
  `~/diykey-venv/bin/pip install -c deploy/constraints.txt -e ".[lpr]"`.
  Then install the Rockchip wheel matching your Python and `librknnrt` 2.3.2 from the board's
  vendor image or `rknn-toolkit2/rknn-toolkit-lite2/packages/`:
  `~/diykey-venv/bin/pip install ./rknn_toolkit_lite2-2.3.2-cp311-cp311-linux_aarch64.whl`.
  The wheel is not on PyPI, so it is not a pyproject extra; it needs Python 3.11 or 3.12 to
  match the wheel.
- **`librknnrt.so`** in `/usr/lib`, from the board's vendor image or
  [rknn-toolkit2](https://github.com/airockchip/rknn-toolkit2) 2.3.2.
- **The model**, `RetinaFace_mobile320.rknn` in the face model folder. Convert it on an x86-64
  Linux host with Python 3.10 and `rknn-toolkit2==2.3.2`:

  ```bash
  git clone https://github.com/airockchip/rknn_model_zoo
  cd rknn_model_zoo/examples/RetinaFace/model && sh download_model.sh
  cd ../python
  python convert.py ../model/RetinaFace_mobile320.onnx rk3588 i8 ../model/RetinaFace_mobile320.rknn
  ```

## PostgreSQL for AI results

Protect connects directly to the key's database and writes `ramDetections` and the session
search tables there. A RAM-only instance can skip this; Find Anything, alarms and tap-to-find
need it. `deploy/postgres/init.sql` creates the same role and database as the real key; then
allow the console:

```bash
sudo -u postgres psql < deploy/postgres/init.sql      # from the repository root
# /etc/postgresql/<major>/main/postgresql.conf: listen_addresses = '*'
# /etc/postgresql/<major>/main/pg_hba.conf:
#   hostssl unifi-protect unifi-protect <console-ip>/32 scram-sha-256
#   (as root, DIY-Key keeps a rule like this pointed at the adopted console on each ucp4
#   connect, and reloads; DIYKEY_PG_HBA_SYNC=0 leaves the file alone)
sudo systemctl restart postgresql
```

The console runs its own schema migration, which creates extensions (`vector` among them), so
the role is a superuser. The default password is the real device's default; Protect rotates it
later and DIY-Key applies the new one. SSL is on by default with Debian's snakeoil certificate,
which is enough: the console does not check it.

If your release has no pgvector package, build it from source before the key connects:

```bash
git clone --depth 1 https://github.com/pgvector/pgvector.git
cd pgvector && make && sudo make install
```

**Deep Analysis search (optional, x86-64 Debian/Ubuntu with PostgreSQL 17).** Protect returns
no session search results unless this database also has VectorChord-bm25, pg_tokenizer and
PL/Python, and diy-key runs the two text models (`DIYKEY_E5_MODEL`, `DIYKEY_RERANK_MODEL`,
[models.md](../reference/models.md#deep-analysis-search)). `deploy/postgres/postgres-hybrid/Dockerfile` has the pinned
package versions and their sha256; on the host the same steps are:

```bash
sudo apt install ./postgresql-17-vchord-bm25_<version>-1_amd64.deb \
    ./postgresql-17-pg-tokenizer_<version>-1_amd64.deb postgresql-plpython3-17
tools/fetch/fetch-session-search.sh multilingual-e5-small /opt/diy-key-models/multilingual-e5-small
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

## Try it by hand

Before making a unit, you can run the key in the foreground to watch it adopt. Review
`diykey/diykey.cfg` (identity, console host), then from the repository root:

```bash
sudo ~/diykey-venv/bin/python diykey/run_all.py --iface eth0 --hostname diy-key
```

It needs root for interface scoping (`SO_BINDTODEVICE`) and macvlan; the ports themselves are
unprivileged. Its state goes to `/var/lib/diy-key/default/`. Click **Adopt** in Protect and the
terminal shows the discovery probes, the `/api/adopt` POST, the WSS connect and the RPC
handshake. Each part can also be run alone, e.g. `python -m diykey.webui.server`.

## Configure an instance

Create the unit (identity is fixed at creation), from the repository root:

```bash
sudo "$HOME/diykey-venv/bin/python" diykey/core/instance_manager.py create main --parent-iface <board-nic> \
  --mac FCECDA000001 --device-id <device-id>
```

Without `--mac` and `--device-id` it makes a fresh identity. The unit records the interpreter
that runs `create`, so use the venv's python: plain `sudo python3` writes `/usr/bin/python3`
into `ExecStart` and the unit fails on the first missing import. `refresh` keeps the recorded
interpreter (`--python <path>` changes it). The same command manages the instances afterwards;
all of it needs `sudo`, because the registry and state folders are root's:

```bash
sudo "$HOME/diykey-venv/bin/python" diykey/core/instance_manager.py refresh main   # rewrite the unit, restart
sudo "$HOME/diykey-venv/bin/python" diykey/core/instance_manager.py destroy main   # --keep-state keeps the folder
sudo "$HOME/diykey-venv/bin/python" diykey/core/instance_manager.py list
```

To move a key Protect has already adopted onto a new unit, pass its old `--mac`, `--device-id`
and `--state-dir` (the folder with `adopt_state.json`, `server.crt` and `server.key`), so the
console sees the same certificate.

**State.** Each instance keeps its adoption state (token, certificate, firmware version) and its
`diykey.env` in `/var/lib/diy-key/<name>/`, readable by root only; the list of instances is
`/var/lib/diy-key/registry.json`. Older versions kept these in `diykey/instances/` inside the
checkout. After updating, run `refresh` once for each instance: it stops the instance, moves the
whole folder to its new place and rewrites the unit to name it. An instance that starts before
that moves its own folder and leaves a `MOVED.txt` in the old one that names the new folder,
plus links to `diykey.env`, `dhclient.conf` and `dhclient.leases`, so the old unit keeps its
settings and its DHCP setup; Protect sees the same key. The move switches over only once the
copy is complete, so a failure leaves the old folder as it was. If the new folder already holds
state, nothing is moved or merged: the key keeps using the old folder and logs a warning.
[upgrade-v2.md](upgrade-v2.md) has the details.

Then put the settings in the per-instance env file the unit reads. Start from the example, which
lists every setting with a short note:

```bash
sudo install -m 600 deploy/linux/diykey.env.example /var/lib/diy-key/main/diykey.env
sudoedit /var/lib/diy-key/main/diykey.env
sudo systemctl restart diy-key-instance-main
```

[settings.md](../reference/settings.md) has the same settings as a reference. On the board the usual ones are
`DIYKEY_RAM_MODEL` (the COCO ONNX detector, e.g. pi-port's `yolov9-s-320.onnx`, which
[`tools/model_export/`](../../tools/model_export/README.md) builds), `DIYKEY_RAM_TAGS` and
`DIYKEY_FW_DIR`. Linux has no mlx, so an AI Summary uses `DIYKEY_VLM=transformers` (the `vlm`
extra) or `DIYKEY_VLM=openai` with a VLM server.

`EnvironmentFile` is `-`-prefixed, so a missing file does not stop the unit. Identity and
network stay in the unit (macvlan MAC, device ID, `--state-dir`), so remove the example's
Identity lines from your copy.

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

- **No NPU path.** RAM tagging, CLIP and faces run on the CPU through
  onnxruntime/torch; nothing uses the RK3588 NPU yet.
- **One shared PostgreSQL.** The console's result database is the host cluster, so several
  instances on one board would share `:5432`; the macOS per-instance cluster is not used.
- **CLIP is untested on the board.** RAM tagging runs on the board's CPU; CLIP and Find Anything
  have not been tried there yet.
- `deploy/macos/` holds the macOS service; the Linux path is systemd only.

## Tests

No hardware needed; from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 ~/diykey-venv/bin/python -m unittest discover -s diykey/tests -t .
```
