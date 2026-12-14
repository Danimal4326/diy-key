#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Fork-only: check a built DIY-Key image can import its parts and carries its built-in models.
# Usage: deploy/docker/fork-smoke-test.sh <image> [cpu|openvino]
set -eu
image=$1
accel=${2:-cpu}
docker run --rm --entrypoint sh "$image" -c '
set -e
cd /opt/diy-key
python -c "import diykey.protocol.ucp4.client, diykey.ai.vlm_describe, diykey.ai.clip_embed, diykey.ai.reid_model, diykey.ai.ram_tagger, diykey.ai.face_recog, diykey.ai.lpr, diykey.webui.server; print(\"imports ok\")"
ls diykey/models
test -n "$(ls diykey/models)"
test -e diykey/models/reid/osnet_ain_x1_0_msmt17.onnx
test -d diykey/models/clip
'
if [ "$accel" = openvino ]; then
    docker run --rm --entrypoint python "$image" -c "import openvino; print('openvino', openvino.__version__)"
fi
echo "smoke test passed: $image ($accel)"
