<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Security policy

This is a proof of concept that presents a synthetic device identity on a
network. Do not run it on hardware or networks you do not control.

## Reporting a vulnerability

Report it privately, not in a public issue: on the repository's **Security** tab, choose
**Report a vulnerability**. Include the affected version or commit, the smallest reproduction
you can, and whether the issue also affects a real AI Key. Leave out your console's name,
addresses and any camera footage or event text.

Fixes go into `main`. The `v1` branch, kept for Protect 7.3, doesn't get them.

## What to keep in mind

The adopt token and TLS private key are written mode 0600 and must stay out of
version control. The emulator accepts the console's adoption POST without
authentication, matching the real device, so never expose port 8080 to an
untrusted network.
