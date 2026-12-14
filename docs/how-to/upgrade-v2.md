<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Upgrading to 2.0

Version 2.0 reorganises the repository and works with Protect 7.4 only. The key keeps its
identity, so Protect sees no change, but some files, commands and settings moved. What changed in
full: [CHANGELOG.md](../../CHANGELOG.md).

## Before you start

**Update the console to Protect 7.4 first.** Version 2.0 no longer answers Protect 7.3's Second
Stage Verification and no longer sends the flags 7.3 reads, so on 7.3 those features stop. For a
7.3 console, stay on the `v1-pre-refactor` branch.

`DIYKEY_VERIFY_OVERRIDE` is no longer read; remove it from `diykey.env` when convenient.

## Everyone

1. **Dependencies** come from `pyproject.toml` now; the `diykey/requirements*.txt` files are gone.
   In your virtual environment, from the repository root:

   ```bash
   venv/bin/pip install -c deploy/constraints.txt -e ".[lpr]"        # add clip, clip-openvino, vlm, openvino as you use them
   ```

2. **Orchestrator settings** are called `DIYKEY_ORCHESTRATOR_*` instead of `DIY_ORCHESTRATOR_*`.
   The old names still work and the key logs a reminder; rename them in `diykey.env` when
   convenient. Settings saved in the web console are not affected.

3. **The orchestrator can no longer change** the AI Summary and Speech to text backends,
   addresses, keys or speech-to-text cameras (`DIYKEY_VLM`, `DIYKEY_VLM_URL`,
   `DIYKEY_VLM_API_KEY`, `DIYKEY_STT`, `DIYKEY_STT_URL`, `DIYKEY_STT_API_KEY`,
   `DIYKEY_STT_CAMERAS`). Change those on the key's own web console.

Every setting is described in [settings.md](../reference/settings.md), and each runtime has an example
`diykey.env` under `deploy/`.

## Docker

The compose files moved from `docker/` to `deploy/docker/`. Your local files stay where they were
until you move them:

```bash
cd deploy/docker
for f in .env diykey.env pg_superuser.secret; do [ -e ../../docker/$f ] && mv ../../docker/$f .; done
for d in models models-lib pg-ssl; do [ -d ../../docker/$d ] && mv ../../docker/$d .; done
docker compose up -d --build
```

The database and the key's state are Docker volumes, which compose finds by the project name
`diy-key` whatever folder it runs from, so adoption and search results carry over. A missing
`.env` stops compose with an error; a missing `models/` doesn't, so check the models folder moved
before you start. Model downloads moved to `tools/fetch/` and still fill `deploy/docker/models/`.

## Already on an earlier 2.0 build

The repository layout is unchanged, so an existing 2.0 install keeps its state and adoption.

- **Linux and macOS:** update the checkout, run `venv/bin/pip install -c deploy/constraints.txt -e .`,
  then `instance_manager refresh <name>` for each instance. The unit keeps its interpreter and
  identity; the new `inference.env` is optional.
- **Docker:** the model converter moved into the inference container. A key-only
  `compose.yaml` still runs the key, but queued conversions wait. Set
  `COMPOSE_FILE=compose.all.yaml` in `.env` and run `docker compose up -d --build`, or start
  `compose.inference.yaml` as a separate project. The existing `diy-key_convert-jobs` volume and
  `models-lib` folder are reused. Do not remove the key's state or database volumes.
- **Protect 7.3:** stay on the `v1-pre-refactor` branch. The 7.4 line is not compatible with 7.3.

No re-adoption is needed when updating within 2.0.

## Linux with systemd

Instance state moves out of the checkout, from `diykey/instances/<name>/` to
`/var/lib/diy-key/<name>/`. Run these from the repository root with the venv's python, the one
your units already run:

1. Update the checkout, then rewrite each unit: `sudo venv/bin/python
   diykey/core/instance_manager.py refresh <name>`. It stops the instance, moves its folder,
   writes the unit with the new folder and starts it again. The unit keeps the interpreter it
   ran before; `--python <path>` picks another. The first run also moves the instance registry
   to `/var/lib/diy-key/registry.json`.
2. An instance that starts before you run `refresh` (a reboot, `systemctl restart`) moves its own
   folder on that start. Its unit still names the old folder, so the old folder keeps
   `MOVED.txt`, which names the new one, and links to the moved `diykey.env`, `dhclient.conf`
   and `dhclient.leases`, so the unit keeps its settings and its DHCP setup. Run `refresh`
   afterwards all the same.

Everything in the folder moves together, including a `diykey.env` of an instance Protect never
adopted. The move copies the folder first and switches over only once the copy is complete; if
anything fails, the key keeps using the old folder, unchanged, and says why in its log. `list`
never moves anything.

A key run by hand (`run_all.py` without `--state-dir`) moves `diykey/stage1_http/` the same way,
to `/var/lib/diy-key/default` when run as root, or `~/.diy-key/default/state` otherwise.

If the new folder already holds state, nothing is merged: the key keeps using the old folder and
says so in its log. Move one of them away to settle it. If `MOVED.txt` names a folder that is
gone or empty, the key uses the old folder and logs an error; restore the moved folder, or
delete `MOVED.txt` to start from what the old folder holds. PostgreSQL setup is the same; its
SQL is in `deploy/postgres/init.sql`.

## macOS with launchd

The service scripts moved from `scripts/` to `deploy/macos/` (`launchd.sh`, `service.sh`,
`paths.sh`, `pg_init.sh`). An installed service keeps working: the old `scripts/diykey_service.sh`
path forwards to the new one. To point launchd at the new path, reinstall once:

```bash
sudo DIYKEY_INSTANCE=main deploy/macos/launchd.sh install
```

Instance folders (`~/.diy-key/<instance>/`) don't move.

## Developers

- Code imports the package: `from diykey.ai import clip_embed`. The module map is in
  [spec.md](../reference/spec.md).
- Tests: `PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s diykey/tests -t .` from the repository root, or
  `docker build -f deploy/docker/Dockerfile --target test .`.
- Parts run as modules: `python -m diykey.webui.server`, `python -m diykey.protocol.ucp4.client`.
  `diykey/run_all.py` still runs by path and starts them that way. It no longer starts a gRPC
  stub; `--skip-grpc` is accepted and ignored.
- Log names are `diykey.<part>`: `DIYKEY_DEBUG_LOGGERS=diykey.ucp4` instead of `ucp4-client`.
- After adding or changing a setting, run `python3 tools/gen_env_examples.py`.
