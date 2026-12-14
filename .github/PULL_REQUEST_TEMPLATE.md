<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- What a pull request needs: CONTRIBUTING.md. -->

## What and why

## How it was tested

<!-- Runtime (Docker, Linux, macOS), hardware, and for protocol or AI changes the Protect version and what you saw on the console. -->

## Where the Protect facts come from

<!-- A Protect function or module with its version, a firmware file, or a live capture. -->

## What users must do

<!-- New or renamed settings, a database change, a re-adoption. "Nothing" is fine. -->

## Checklist

- [ ] One change, one commit, branched from the current `main`
- [ ] Tests pass: `PYTHONDONTWRITEBYTECODE=1 venv/bin/python -m unittest discover -s diykey/tests -t .`
- [ ] Docs and `CHANGELOG.md` updated where users see a change
- [ ] No vendor material, lab details, secrets or camera footage
