#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Download the AI Summary model for compose.vlm.yaml (OpenVINO's int4 export of
# Qwen3-VL-2B-Instruct, Apache-2.0, 1.7 GB) at a pinned revision and check every file against
# vlm/Qwen3-VL-2B-Instruct-int4-ov.sha256. Files that already match are not downloaded again.
#
#   ./fetch-vlm.sh [folder]     # default deploy/docker/models/Qwen3-VL-2B-Instruct-int4-ov, as DIYKEY_VLM_DIR
set -eu

repo=OpenVINO/Qwen3-VL-2B-Instruct-int4-ov
rev=f7fb2837b4729a3d322bf33eb285872511d6cd08
here=$(cd "$(dirname "$0")" && pwd)
sums=$here/vlm/Qwen3-VL-2B-Instruct-int4-ov.sha256
dest=${1:-$here/../../deploy/docker/models/Qwen3-VL-2B-Instruct-int4-ov}

mkdir -p "$dest"
cd "$dest"
while read -r sum name; do
    if [ -f "$name" ] && echo "$sum  $name" | sha256sum -c --status; then
        continue
    fi
    echo "fetching $name"
    curl -fL --progress-bar --retry 3 -o "$name.part" "https://huggingface.co/$repo/resolve/$rev/$name"
    mv "$name.part" "$name"
done < "$sums"
sha256sum -c --quiet "$sums"
# The server runs as its own user (uid 5000), whatever the umask was.
chmod -R a+rX .
echo "ok: $repo@$rev in $dest"
