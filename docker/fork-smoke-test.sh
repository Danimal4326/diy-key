#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Fork-only: check an image built from docker/Dockerfile imports its modules and has its models.
#   docker/fork-smoke-test.sh <image> [cpu|openvino]
set -eu
image=$1
accel=${2:-cpu}
docker run --rm --entrypoint sh "$image" -c '
set -e
cd stage3_wss
python -c "import ucp4_client, vlm_describe, clip_embed, reid_model, ram_tagger, face_recog, lpr; print(\"imports ok\")"
ls ../models
test -n "$(ls ../models)"
'
if [ "$accel" = openvino ]; then
    docker run --rm --entrypoint python "$image" -c "import openvino; print('openvino', openvino.__version__)"
fi
echo "smoke test passed: $image ($accel)"
