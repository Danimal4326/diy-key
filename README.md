<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/banner-dark.svg">
  <img src="docs/images/banner-light.svg" width="860" alt="diy-key: a self-hosted AI Key">
</picture>

### Self-hosted AI for UniFi Protect, on a computer you already own.

<a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-blue" alt="License: AGPL-3.0-or-later"></a>
<img src="https://img.shields.io/badge/UniFi%20Protect-7.4.114-0559c9" alt="Works with UniFi Protect 7.4.114">
<a href="docs/docker.md"><img src="https://img.shields.io/badge/Docker-tested-2ea44f?logo=docker&logoColor=white" alt="Docker: tested"></a>
<a href="docs/linux.md"><img src="https://img.shields.io/badge/Linux-pending-dfb317?logo=linux&logoColor=white" alt="Linux with systemd: 2.0 test pending"></a>
<a href="docs/macos.md"><img src="https://img.shields.io/badge/macOS-pending-dfb317?logo=apple&logoColor=white" alt="macOS: 2.0 test pending"></a>

**diy-key is a self-hosted AI Key for UniFi Protect.** It turns a Linux PC, a mini PC, an
Orange Pi or a Mac into an AI Key that Protect adopts like the real thing and hands the AI work:
search your footage in plain words, recognise faces and licence plates, and get a sentence about
every event. The models run on your hardware, and your footage stays home.

<table>
<tr>
<td align="center" width="280">🏠<br><b>100% self-hosted</b><br>Every model runs on your hardware</td>
<td align="center" width="280">🔌<br><b>Seamless in Protect</b><br>Adopt it with one click</td>
<td align="center" width="280">☁️<br><b>Cloud only if you want it</b><br>Summaries self-hosted, cloud or off</td>
</tr>
</table>

[Quick start](#quick-start-with-docker) · [Features](docs/features.md) · [Web console](docs/webui.md) · [Models](docs/models.md) · [Settings](docs/settings.md)

</div>

> [!NOTE]
> Not affiliated with, endorsed by, or connected to Ubiquiti Inc. "UniFi", "UniFi Protect",
> "AI Key" and "AI Port" are trademarks of Ubiquiti Inc. No Ubiquiti firmware or binaries are
> distributed here. Built with AI assistance under human review. See [Legal](#legal).

## Why you'd want it

On many consoles, Protect's smartest features only switch on with an AI Key attached: Find
Anything, face and plate recognition, AI summaries, captions. diy-key is that AI Key, self-hosted
on hardware you have.

- 🏠 **Self-hosted.** Runs on the mini PC, home server or Mac you already have. Every model runs
  there, and your footage stays on your network.
- 🧠 **Your choice of models.** Swap the model behind any feature and run it on the CPU, GPU or
  NPU you have.
- ☁️ **Cloud only if you want it.** AI Summary and Deep Understanding can use Claude, ChatGPT or
  any OpenAI-compatible service, for the cameras you pick, instead of a summary model you host
  yourself. That takes the heaviest job off your machine, so a modest PC is enough. Or leave
  summaries off: tags, search, faces and plates work without either. Nothing is sent until you
  connect a service.
- 🖥️ **See what it's doing.** Its own web console shows every task, what isn't working and why,
  and changes settings with a click.
- 🔓 **Open source.** AGPL, and interoperability only: no firmware changes, no writes to the
  console's database, no Ubiquiti code.

## Seamless in Protect

```mermaid
flowchart LR
    cams["📷 Your cameras"] --> protect["UniFi Protect<br/>console"]
    protect -- "events, clips,<br/>Find Anything" --> key["🔑 diy-key<br/>on your PC or Mac"]
    key -- "tags, faces, plates,<br/>summaries, captions" --> protect
    protect --> app["📱 Protect app"]
    key -- "self-hosted,<br/>cloud or off" --> vlm["📝 AI Summary<br/>🧠 Deep Understanding"]
    classDef diy fill:#13233d,stroke:#38bdf8,stroke-width:2px,color:#f8fafc
    class key diy
```

Nothing new to learn for everyday use. Protect adopts diy-key like any UniFi device, with one
click on **Adopt**, and its results appear where Protect always puts them, wherever you use
Protect:

- Type **"white van at night"**, **"person with an umbrella"** or **"dog in the garden"** into
  Find Anything, or search with a photo.
- Open an event and its summary is already there, like *"A courier leaves a parcel by the front
  door and walks back to the van."*
- Tap a person in a recording to find them on your other cameras.
- Name a face once, and Protect knows who it is from then on.
- See the plate of the car that drove past, and captions of what was said at the door.

Nothing to set up between them: Protect sends the work as events happen, and the key sends the
results straight back.

## Your own AI Key console

Protect shows the results; the key's web console shows the machine behind them. Turn each
feature on or off, pick its model and the chip it runs on, watch tasks as they happen, and see
what needs attention. Guide: [docs/webui.md](docs/webui.md).

<p align="center">
<img src="docs/images/web-console-tour.gif" width="860" alt="A tour of the key's web console: the Overview, the Features page with a model menu and a feature moved to the GPU, and the Activity feed">
</p>

## What you get

| | Feature | What it does in Protect |
|---|---|---|
| 🏷️ | **Object tags** | Tags and a short description on every event: what is in it, colours, the scene |
| 🔎 | **Find Anything** | Search all your recordings in plain words, or with a picture |
| 🗂️ | **Deep Analysis search** | Find sessions by what happened in them, best match first |
| 🙂 | **Faces** | Finds faces and groups them by person; **Enhance** sharpens one when you ask |
| 🧍 | **Person re-ID** | Tap a person to find them on your other cameras |
| 🚗 | **Licence plates** | Reads plates, plus the vehicle's colour and type |
| 📦 | **Package detection** | Spots parcels left at the door |
| 📝 | **AI Summary** | A sentence about each event, from a model you host or, for the cameras you pick, from Claude, ChatGPT or any OpenAI-compatible service |
| 🧠 | **Deep Understanding** | Describes whole sessions, with labels like clothing colour, vehicle type or species |
| 🎙️ | **Speech to text** | Captions of what people say, on the cameras you list |
| ⏪ | **Retroactive processing** | Older recordings get tags too, once the key is adopted |

How to turn each one on, and its known issues: [docs/features.md](docs/features.md).

> [!WARNING]
> Not production software. It runs a device identity your console trusts, an HTTPS adoption
> endpoint and the AI work, and it needs its own PostgreSQL for Protect's search results. Use it
> only with hardware and a Protect console you own, on a network you control. See
> [Disclaimer](#disclaimer).

## Where it runs

| Runtime | Hardware | Guide |
|---|---|---|
| Docker | Linux x86-64, optionally with an Intel GPU or NPU | [docs/docker.md](docs/docker.md) |
| Linux with systemd | Orange Pi 5 Plus (RK3588) or any Linux host | [docs/linux.md](docs/linux.md) |
| macOS with launchd | Apple Silicon | [docs/macos.md](docs/macos.md) |

With every model loaded the key itself uses about 6.4 GB of RAM, 3.7 GB of it for RAM++ tags
(Docker with OpenVINO); features you leave off use none. A self-hosted summary model or speech
server runs separately and needs its own; summaries from a cloud service need none.

Works with UniFi Protect 7.4.114. Protect 7.3 is no longer supported: it needs Second Stage
Verification and feature flags that 7.4 removed, so run the `v1` branch for a 7.3 console.

Models, and how to get or export them: [docs/models.md](docs/models.md).

Upgrading from a version before 2.0 (files moved, settings renamed, state moved out of the
checkout): [docs/upgrade-v2.md](docs/upgrade-v2.md).

## Quick start with Docker

You need:

- a UniFi Protect console on 7.4.114 that you own;
- a Linux x86-64 host with Docker and Compose, **wired** to the console's LAN (the key's own
  address uses macvlan, which usually doesn't work over Wi-Fi);
- enough memory for the features you want (see [Where it runs](#where-it-runs)).

Protect finds an AI Key on its own LAN, so the key gets its own address there. Pick a free
address outside your router's DHCP pool first.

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
DIYKEY_MAC=FCECDA000001                   # unique on the LAN; keep it once adopted
DIYKEY_DEVICE_ID=                         # paste the uuidgen output
```

Start it, then click **Adopt** on the `AI Key` device in Protect:

```bash
docker compose up -d --build
docker compose logs -f diykey             # "WSS CONNECTED" once Protect has adopted it
```

Then switch the AI features on for your cameras in Protect: object indexing, face recognition,
licence plates, AI Summary, speech to text. [docs/features.md](docs/features.md) says where for
each one.

**Out of the box** the image does object tags, Find Anything, faces, licence plates, person re-ID
and retroactive processing. AI Summary, Deep Understanding, speech to text, Face Enhance, package
detection, Deep Analysis search and RAM++ tags each need a model or a server added first.

This host can't reach the key's address itself (a macvlan limit); the console and other machines
on the LAN can. The [Docker guide](docs/docker.md) covers the Intel GPU and NPU, AI Summary,
speech to text and the optional models.

Not using Docker? Quick starts for [Linux with systemd](docs/linux.md#quick-start) and
[macOS](docs/macos.md#quick-start).

## Configuration

Each runtime reads a `diykey.env`; its example under [`deploy/`](deploy/) lists every setting,
and [docs/settings.md](docs/settings.md) describes them. The identity defaults live in
`diykey/diykey.cfg`. A `DIYKEY_*` variable overrides the file, and a command-line flag
overrides both. The web console changes the common ones for you.

Once a console has adopted the key, keep its MAC and device ID, and don't regenerate
`server.crt`/`server.key` without removing the key from Protect first: Protect pins that
certificate's fingerprint, and a new MAC or device ID is a new AI Key to it.

## How it works

```
Protect console                          diy-key
      │  UDP/10001 discovery (multicast)      │
      ├──────────────────────────────────────►│  protocol/discovery.py
      │  HTTPS :8080 GET /api/info            │
      │  HTTPS :8080 POST /api/adopt ────────►│  protocol/adopt_http.py
      │                                       │    └─ adopt_state.json (0600)
      │  mTLS WSS :7442 "ucp4" ◄─────────────►│  protocol/ucp4/  (actions.py: Protect's RPCs)
      │    getInfo / metrics / AI tasks       │    └─ ai/handlers/  ──► results to :7444
      │  WSS :7443 nl-search ◄───────────────►│  protocol/ucp4/nl_search_socket.py
      │  PostgreSQL :5432 ◄───────────────────│  Protect's own schema + pgvector
```

Protect sees a device of class `aiprocessors`, type `UP-AI-KEY`, sysid `0xa5f0`. The key speaks
the vendor wire protocol only: UDP discovery, HTTPS adoption, the mTLS `ucp4` WebSocket, the
nl-search socket, AI task dispatch and result callbacks.

The key is an AI Key, not a camera: it never pulls video by itself. Protect sends work on
demand (a clip or image to tag, a picture to describe, audio to transcribe), the key fetches it
from the console and posts the result back. Search rows go into the key's own PostgreSQL, which
Protect queries. Identity is a persistent MAC and device ID plus a client certificate whose
fingerprint the console pins at adoption; the adoption token is used once.

## Orchestrator

A key can report to a diy-orchestrator and take its commands: [docs/orchestrator.md](docs/orchestrator.md).

## Development

```bash
python3 -m venv venv && venv/bin/pip install -e ".[lpr]"    # add clip, vlm, openvino, ... as needed
venv/bin/python -m unittest discover -s diykey/tests -t .
docker build -f deploy/docker/Dockerfile --target test .     # the same tests in the image
python3 tools/gen_env_examples.py                              # after changing a setting
```

<details>
<summary>Repository layout</summary>

```
diykey/                the key itself, one Python package
  run_all.py           starts and supervises every part (python -m diykey.<module>)
  core/                config, identity, state folders, the settings schema (env_schema.py,
                       env_reference.py) and what it means for each feature (features.py)
  protocol/            what Protect sees: discovery, adoption, ucp4, the nl-search socket
  ai/                  one module per AI job; ai/handlers/ turns Protect's tasks into results
  host/                the machine: system stats, PostgreSQL, activity log, runtime snapshot
  library/             the model library the web console manages, and its converter
  targets/             runtime knowledge: Docker, launchd, systemd, diykey.env, restarts
  orchestrator/        optional reporting to a diy-orchestrator
  webui/               the local web console (server.py, *_api.py; page code in js/)
  tests/               unit tests
deploy/                what you run or edit for one runtime: docker/, linux/, macos/, postgres/
tools/                 model export, model downloads, the settings docs generator
docs/                  guides; docs/spec.md describes the whole project
```

</details>

The project specification, with the rule for each directory: [docs/spec.md](docs/spec.md). The
web console's design rules: [docs/design.md](docs/design.md). Open work: [BACKLOG.md](BACKLOG.md).
How to propose a change and what a pull request needs: [CONTRIBUTING.md](CONTRIBUTING.md).

## Getting help

Questions, bugs and ideas: [open an issue](https://github.com/hutchx86/diy-key/issues). Before
you paste logs, remove your console's name, addresses and any event text (tags, summaries,
plates). A security problem goes privately instead, as [SECURITY.md](SECURITY.md) describes.

## Security

- Report a vulnerability privately: [SECURITY.md](SECURITY.md).
- The adopt token and TLS private key are written mode 0600 and are gitignored;
  keep the state directory out of version control and backups you share.
- Neither side checks the other's certificate against a CA, as with the real firmware.
  Protect pins the key's certificate fingerprint at adoption: the security is that pin and
  the device identity, not a trusted PKI.
- The emulator accepts the console's adoption POST without authentication, like
  the real device. Do not expose it to an untrusted network.
- Protect first connects to the key's PostgreSQL with the real device's default password,
  then rotates it with `changeUserPassword`, which the key applies to that role. Under Docker
  only the console's address may connect over TCP, with SSL, and the local superuser's
  password comes from a secret file.

## Credits

Shared infrastructure is derived from the sibling **pi-port** project (same author,
AGPL-3.0-or-later): config and state, the instance manager, discovery, adoption, ucp4 framing
and reconnect, run_all supervision and the test harness. The exact file list and third-party
attributions are in [`CREDITS.md`](CREDITS.md).

<a id="legal"></a>
<details>
<summary><strong>Legal</strong></summary>

This project is an independent interoperability experiment. It is not
affiliated with, endorsed by, sponsored by, or connected to Ubiquiti Inc.
"UniFi", "UniFi Protect", "AI Key" and "AI Port" are trademarks of Ubiquiti Inc.,
used here only to describe the hardware this project interoperates with.

No Ubiquiti firmware, binaries, model files or other proprietary code are
distributed in this repository. All trademarks remain the property of their respective owners.

This project was built with AI assistance under human review. Treat every claim
as something to verify on your own hardware.

</details>

<a id="disclaimer"></a>
<details>
<summary><strong>Disclaimer</strong></summary>

This is a proof of concept. It is not production software and comes with no
warranty of any kind, express or implied. It manipulates network interfaces,
DHCP leases, self-signed certificates and device identities; misconfiguration
can disrupt your network, your Protect console or the device it runs on. The
authors are not liable for any damage or loss arising from its use.

Use it only on hardware and consoles you own and control. Do not use it to
impersonate devices on networks you do not own. You are responsible for
complying with the laws and terms that apply to you.

</details>

## License

AGPL-3.0-or-later. See [`LICENSE`](LICENSE) and [`CREDITS.md`](CREDITS.md).
