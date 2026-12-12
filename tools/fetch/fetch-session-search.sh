#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Download the text models Deep Analysis session search needs (compose.session-search.yaml, or
# a manual install) at pinned revisions, and check every file against
# session-search/<model>.sha256. Files that already match are not downloaded again.
#
#   ./fetch-session-search.sh                  both models below
#   ./fetch-session-search.sh model [folder]   one of them
#
#   multilingual-e5-small   MIT, 490 MB: query and description vectors
#   ms-marco-MiniLM-L6-v2   Apache-2.0, 92 MB: the reranker (English)
#
# folder defaults to deploy/docker/models/<model>, the folder compose.yaml mounts at /models.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
if [ $# -eq 0 ]; then
    "$0" multilingual-e5-small
    exec "$0" ms-marco-MiniLM-L6-v2
fi

model=$1
case $model in
    multilingual-e5-small) repo=intfloat/$model rev=614241f622f53c4eeff9890bdc4f31cfecc418b3 ;;
    ms-marco-MiniLM-L6-v2) repo=cross-encoder/$model rev=233902d25c440f23af6f7d6e94d2946bac0bee0a ;;
    *) echo "unknown model $model (multilingual-e5-small or ms-marco-MiniLM-L6-v2)" >&2
       exit 2 ;;
esac
sums=$here/session-search/$model.sha256
dest=${2:-$here/../../deploy/docker/models/$model}
# macOS has shasum, not sha256sum; both read the same check file.
if command -v sha256sum >/dev/null 2>&1; then check="sha256sum -c"; else check="shasum -a 256 -c"; fi

mkdir -p "$dest"
cd "$dest"
while read -r sum name; do
    if [ -f "$name" ] && echo "$sum  $name" | $check --status 2>/dev/null; then
        continue
    fi
    echo "fetching $name"
    mkdir -p "$(dirname "$name")"
    curl -fL --progress-bar --retry 3 -o "$name.part" "https://huggingface.co/$repo/resolve/$rev/$name"
    mv "$name.part" "$name"
done < "$sums"
$check --quiet "$sums"
chmod -R a+rX .
echo "ok: $repo@$rev in $dest"
