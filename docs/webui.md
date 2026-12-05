<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Local web console

Each instance runs a management console. It shows the real runtime, edits
`diykey.env`, and applies settings on Linux, macOS and Docker.

## Views

- **Activity**: CPU, GPU, NPU, memory, storage and temperature; the adoption
  state; 24-hour counters; the recent task feed from `activity.jsonl`; queue
  counters from `runtime.json`; average time per stage.
- **Services**: the key core, PostgreSQL, the summary endpoint, the speech
  endpoint and the orchestrator. Restart and logs are offered only where the
  target can do them.
- **Modules**: 12 cards (Object tags, Find Anything, Person re-ID, Second Stage
  Verification, Faces, Face Enhance, Licence plates, Package detection, Session
  search, Reranker, AI Summary, Speech to text), each with its real switches,
  model paths, devices and thresholds.
- **Models**: the configured model and device per feature, the OpenAI-compatible
  summary and speech endpoints with a test button, the settings file location,
  and a restart button.
- **Settings**: key-level settings (`DIYKEY_IDLE_UNLOAD_MIN`,
  `DIYKEY_TASK_WORKERS`, queue limits, threads), the diy-orchestrator form and
  the access token.

No value on the page is invented. Empty counters mean no task has been recorded,
not zero traffic on Protect's side.

## Where settings go

| Target | File | How it is applied |
|---|---|---|
| Linux systemd | `<state-dir>/diykey.env` (the unit's `EnvironmentFile`) | `systemctl restart <unit>` |
| macOS launchd | `~/.diy-key/<instance>/diykey.env` | touches `~/.diy-key/<instance>/restart`; the wrapper reloads |
| Docker | `/config/diykey.env`, mounted from `docker/diykey.env` | recreate with `docker compose up -d` |
| Standalone | `<state-dir>/diykey.env` | restart the process |

The env writer preserves comments and keys it does not know, keeps one copy of
each key, writes mode `0600`, preserves the file's owner and keeps the newest
five `.bak-<timestamp>` copies.

`DIYKEY_ENV_FILE` overrides the path on every target. `--env-file` does the same
for a manual web UI start.

Settings are read at process start. Saving writes the file; **Save and restart**
also asks the supervisor. Docker cannot recreate itself without the Docker
socket, so it says to run `docker compose up -d`; that is deliberate.

Build-time choices (`DIYKEY_WITH_CLIP`, `DIYKEY_WITH_RAM_PLUS`,
`DIYKEY_WITH_FACE_ENHANCE`, `DIYKEY_WITH_PACKAGE`) are not editable here. They
are Docker build arguments and are documented in [`docker.md`](docker.md).

## Endpoints

The summary and speech fields accept any OpenAI-compatible server. The optional
API key is stored in `diykey.env` at mode `0600` and sent as a bearer token.
Anthropic is not supported: its request shape differs and it has no embeddings or
audio endpoint. Session search (e5) has no endpoint mode; it reads a local model
folder.

**Test** makes one HTTP request. A 401, 404 or 405 still counts as reachable; a
connection failure does not.

## Access

- `DIYKEY_WEBUI_PORT` sets the port (default 8091).
- `DIYKEY_WEBUI_BIND` sets the address (default `127.0.0.1`).
- `DIYKEY_WEBUI_ALLOW_REMOTE=1` is required for a non-loopback bind. There is no
  TLS; use a trusted network or an SSH tunnel.
- `DIYKEY_WEBUI_TOKEN`, or `<state-dir>/webui-token` (created `0600`), is needed
  to save settings, clear the orchestrator file, read logs and restart.
  Status is readable without it.
- `DIYKEY_WEBUI_HOSTS` lists extra `Host` names. IP literals and `localhost`
  always work; other names get 421 to block DNS rebinding.
- `DIYKEY_WEBUI=0` disables the console.

The page token is per process. After a restart, reload the page; a write on the
old page gets `page expired`.

## Cameras

Package detection and speech to text take Protect camera ids, not names:
`DIYKEY_PACKAGE_CAMERAS` and `DIYKEY_STT_CAMERAS`. They are comma-separated.
For packages, an empty list checks no camera. For speech, an empty list
transcribes every camera Protect sends.

## Limits

- There is no model upload, conversion or benchmark in the console. Convert with
  `scripts/model_export/` or `rknn_convert/` and set the resulting path.
- Logs need the access token because they can contain camera and person names.
- Docker logs are not read from inside the container; use
  `docker compose logs -f diykey`.
- Status and services are polled every five seconds; the feed is stored in a
  bounded 512 KiB file and trimmed to the newest 600 events.

## HTTP endpoints

The page uses these; they are also usable from a script with the same headers.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/status` | instance, metrics, modules, services, activity, orchestrator |
| GET | `/api/logs?name=core&lines=200` | log tail; needs `X-UI-Token` |
| POST | `/api/env` | `{"values": {...}, "restart": false}` |
| POST | `/api/restart` | ask the supervisor to restart |
| POST | `/api/test` | `{"kind": "vlm"|"stt"|"path"|"database", "value": ...}` |
| POST | `/api/activity/clear` | drop the local task feed |
| POST | `/api/config` | save the diy-orchestrator settings |
| POST | `/api/config/clear` | remove them |

Writes need `X-CSRF-Token` from the page's `<meta name="csrf">` and the access
token in `X-UI-Token`. A blank secret field keeps the stored value; JSON `null`
clears it.
