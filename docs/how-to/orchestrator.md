<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Orchestrator

A key can report to a diy-orchestrator and accept its commands. The reporter starts with the
key and idles until it is set up, either in the web console (System › Services › diy-orchestrator)
or with the settings below. `DIYKEY_ORCHESTRATOR=0` turns it off. The reporter and the web console
are optional parts: if either stops, the key keeps working.

## Setting it up

The web console writes `orchestrator.json` in the state folder (mode `0600`) and takes
precedence. Use `diykey.env` instead when the key is set up without the console; it is also the
fallback after the saved file is cleared.

| Setting | Needed | What it is |
|---|---|---|
| `DIYKEY_ORCHESTRATOR_ENDPOINT` | yes | Full report URL, `https://orchestrator.example/api/v1/report` |
| `DIYKEY_ORCHESTRATOR_KEY` | yes | Report key, `diyo_<id>_<secret>` |
| `DIYKEY_ORCHESTRATOR_CONTROL_KEY` | no | Control key: turns on commands |
| `DIYKEY_ORCHESTRATOR_INTERVAL` | no | Seconds between reports (1 to 86400), default 30 |
| `DIYKEY_ORCHESTRATOR_CA` | no | CA bundle for an orchestrator with its own certificate authority |
| `DIYKEY_ORCHESTRATOR_COMMANDS_ENDPOINT` | no | Commands URL, when it isn't the report URL with `/report` → `/commands` |
| `DIYKEY_ORCHESTRATOR_ALLOW_HTTP` | no | `1` allows plain HTTP to a public address; private addresses are allowed anyway |

The older `DIY_ORCHESTRATOR_*` names still work, and the key logs that they are old.

In the console, a blank key field keeps the saved key while the endpoint stays the same. A new
endpoint needs the keys again, so saved keys never go to a different server. Keys are never sent
back to the browser or written to the log, and the reporter picks up a change on its next cycle.

## What it reports

Every interval: CPU, GPU, memory, temperature and storage; whether the key is adopted and
connected, and to which console; the AI mode; the task queues and the models loaded. The key
core writes this to `runtime.json` in the state folder every 5 seconds, and a report says
when that is more than 30 seconds old.

## Commands

With a control key the key long-polls for commands with `?wait=` (25 seconds by default,
configurable with `DIYKEY_ORCHESTRATOR_COMMAND_WAIT` from 1 to 25):

- `host.reboot` reboots the host. The result is posted before the reboot starts.
- `settings.get` returns the key's settings, as the web console shows them.
- `settings.set` changes settings in `diykey.env`, optionally followed by a restart. It refuses
  the settings that decide where VLM/cloud API requests and audio go (`DIYKEY_VLM`,
  `DIYKEY_VLM_URL`, `DIYKEY_VLM_API_KEY`, `DIYKEY_STT`, `DIYKEY_STT_URL`,
  `DIYKEY_STT_API_KEY`, `DIYKEY_STT_CAMERAS`): those can only be changed at the key itself.
  Shared-inference URLs, tokens, modes and fallbacks are editable from the orchestrator Models
  editor (with HTTPS/private-HTTP and no-redirect enforcement).
- `settings.restart` restarts the key.
- `settings.set_interval` changes the saved report interval (1 to 86400 seconds).

Each command is done once. The key keeps the IDs of commands it has seen in
`orchestrator-commands.json` in the state folder, so a command delivered again after a restart or
reboot gets the same answer and isn't run twice. If that file can't be written, the command is
refused. The key never follows an HTTP redirect, so its keys only go to the configured address.
