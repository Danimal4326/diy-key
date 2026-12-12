#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Moved to deploy/macos/service.sh. Launchd plists installed before the move still run this
# path; deploy/macos/launchd.sh install writes the new one.
exec "$(dirname "$0")/../deploy/macos/service.sh" "$@"
