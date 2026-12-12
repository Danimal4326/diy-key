#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Moved to deploy/macos/launchd.sh; this path keeps old instructions working.
exec "$(dirname "$0")/../deploy/macos/launchd.sh" "$@"
