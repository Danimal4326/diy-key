<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Contributing to DIY-Key

Thanks for helping. This page says how to propose a change and what a pull request needs before
it can be merged. The project's layout, import rules and conventions are in
[docs/reference/spec.md](docs/reference/spec.md); read sections 2 and 9 before your first change.

DIY-Key is an interoperability project. Every change must keep it that way: it speaks Protect's
wire protocol and never ships or modifies Ubiquiti code.

## Before you start

- **Bugs come first.** A fix for something broken is reviewed ahead of new features. Open an issue
  for it if you aren't sending the fix yourself.
- **Ask before a large or design change.** Open an issue first for a new feature, a change to
  what Protect sees (a new RPC reply, feature flag or result shape), a new dependency, or a change
  to the layout. Agreeing on the approach there saves a rewrite later.
- **Supported Protect version.** Changes target the Protect version on the README badge. Say in
  the pull request if you tested on another one.

## Pull requests

1. **One change per pull request.** Branch from the current `main`. A fix and an unrelated
   cleanup are two pull requests.
2. **One commit.** Fold review fixes into it (`git commit --amend` or an interactive rebase) and
   force-push the branch. The subject is a short sentence that says what changes, for example
   "Activity filters search the whole task file"; the body says why.
3. **Stack at most one level.** A pull request may build on one other open pull request; say
   which in the description. Don't build chains.
4. **Keep at most two open at a time.** Finish or close one before opening a third.
5. **Open it when it is done.** Tests pass, the docs are updated, and anything that changes what
   Protect sees has been tried against a real console (see below). Use a draft pull request for
   work in progress.
6. **Merging.** A maintainer merges with a merge commit and deletes the branch.

### What the description needs

- **What and why**: the problem, and what the change does about it.
- **How you tested it**: the unit tests, the runtime (Docker, Linux, macOS) and hardware, and
  for protocol or AI changes the Protect version and what you saw on the console.
- **Where each Protect fact comes from**: a Protect function or module name with its version, a
  firmware file, or a live capture. A guess is fine if it says it is one.
- **Evidence**: timings, benchmarks, accuracy numbers and redacted log lines belong here, not in
  the code or the docs.
- **What users must do**: renamed or new settings, a database change, a re-adoption. Add the same
  note to [CHANGELOG.md](CHANGELOG.md).

## The change itself

- **Tests.** Run them from the repository root before you push. CI runs the unit suite on every
  push and pull request; run the Docker target too when dependencies or the image change:

  ```bash
  venv/bin/python -m unittest discover -s diykey/tests -t .
  docker build -f deploy/docker/Dockerfile --target test .   # the same tests on the image's dependencies
  ```

  New logic that doesn't need a console gets tests. Tests use fakes and tiny generated models;
  they never need a network, a console or real model weights.
- **All three runtimes.** `main` must keep working on Docker, Linux (including the Orange Pi /
  RK3588) and macOS. If you can test only one, say which, and keep runtime-specific code in
  `diykey/targets/` and `deploy/`. If yours is the first test of a release on a runtime,
  change its README badge from pending to tested.
- **Layout and imports.** Absolute imports, and each package imports only the ones below it
  ([docs/reference/spec.md, Import rules](docs/reference/spec.md#import-rules)). Loggers are `diykey.<part>`.
- **Settings.** A new setting goes in `diykey/core/env_reference.py` (and `env_schema.py` when the
  web console edits it); then run `python3 tools/gen_env_examples.py`. A test fails until both
  are done. Never list settings by hand in the docs; link to [docs/reference/settings.md](docs/reference/settings.md).
- **Licence header.** Every new file starts with `SPDX-License-Identifier: AGPL-3.0-or-later` in
  its comment syntax.
- **Comments say why, briefly.** Keep a comment only if someone would likely break the code
  without it, if the code depends on behaviour you can't see here (Protect, a library, hardware),
  or if a value looks like a mistake without it. No history ("used to", "now"), no dates,
  timings, log dumps or section banners. The pull request carries the story.
- **Docs are user guides.** They say what a feature does, how to turn it on, which settings
  matter and what to plan for (download size, disk, memory). Findings and measurements go in the
  pull request.
- **Writing.** Plain, direct sentences in sentence case.

## What must never be committed

- **Vendor material**: firmware, extracted packages, Protect's `service.js` or UI bundle,
  `ram_tags.csv`, model weights. Reference them by path or setting.
- **Lab details**: real IP addresses (use `192.0.2.x`), host names, console names, MAC addresses,
  serials, device IDs or personal paths. This applies to code, tests, docs, commit messages and
  pull request text.
- **Secrets**: the adopt token, `server.key`, database passwords, API keys, web console tokens.
- **Footage from your cameras**: no snapshots, thumbnails, clips, faces, plates, AI Summary text or
  event descriptions in the repository, an issue or a pull request. The key's own log contains
  the console's name, event IDs, and each event's tags and AI Summary text; redact it before
  pasting.

Report a security problem privately, as [SECURITY.md](SECURITY.md) describes, not in a public
issue.

## AI-assisted contributions

Welcome, under the same rules. You are the author: read and understand every line, run the tests
yourself, and check that the Protect facts it states have a source. Project context for coding
agents is in [CLAUDE.md](CLAUDE.md) and [AGENTS.md](AGENTS.md).

## Licence

DIY-Key is licensed under AGPL-3.0-or-later. By contributing you agree that your contribution is
licensed under the same terms. Code adapted from another project must have a compatible licence
and an entry in [CREDITS.md](CREDITS.md).
