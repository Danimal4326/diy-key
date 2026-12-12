#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Download a speech-to-text model for compose.stt.yaml (OpenVINO's fp16 export of Whisper) at a
# pinned revision and check every file against stt/<model>.sha256. Files that already match are
# not downloaded again.
#
#   ./fetch-stt.sh [model] [folder]
#
#   whisper-large-v3-turbo-fp16-ov  default, MIT, 1.6 GB: the Intel GPU (./stt)
#   whisper-base-fp16-ov            Apache-2.0, 150 MB: the CPU (./stt-cpu)
#
# folder defaults to deploy/docker/models/<model>, as DIYKEY_STT_DIR.
set -eu

model=${1:-whisper-large-v3-turbo-fp16-ov}
case $model in
    whisper-large-v3-turbo-fp16-ov) rev=0250c28d68c7c10d6b5cb39707e876c0c66ab6f8 ;;
    whisper-base-fp16-ov) rev=84fbe975a79a8c996fd32c036558f29e2db6670f ;;
    *) echo "unknown model $model (whisper-large-v3-turbo-fp16-ov or whisper-base-fp16-ov)" >&2
       exit 2 ;;
esac
repo=OpenVINO/$model
here=$(cd "$(dirname "$0")" && pwd)
sums=$here/stt/$model.sha256
dest=${2:-$here/../../deploy/docker/models/$model}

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
