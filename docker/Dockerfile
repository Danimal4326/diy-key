# SPDX-License-Identifier: AGPL-3.0-or-later
#
# DIY-Key for a Linux x86-64 host, CPU only, built from this checkout.
#
# What is in the image and why:
#   - diykey/ and the base + LPR requirements (fast-alpr). No torch: Find Anything (CLIP) and
#     the AI summary (VLM) are not part of this image; see docs/docker.md.
#   - The YuNet/SFace face models from the OpenCV zoo (MIT / Apache-2.0), pinned to a commit and
#     checked by sha256, in diykey/models/ (face_recog.py's default folder).
#   - fast-alpr's default plate detector and OCR models, fetched at build time so the first
#     plate task does not download them and a recreated container needs no network for them.
#   - psql + an OS user "postgres": when Protect rotates the database password
#     (changeUserPassword), ucp4_client.py runs `runuser -u postgres -- psql -h
#     /var/run/postgresql` as root. That socket is shared with the PostgreSQL sidecar in
#     compose.yaml (confirmed live: the rotation is applied there).
#   - ffmpeg for clip_fetch.py's frame grabs.
# The COCO detector, RAM++ and Protect's ram_tags.csv are not in the image: mount them and
# point DIYKEY_RAM_* at them. Neither model is published as ONNX (you export them; RAM++ is
# ~1.85 GB), and ram_tags.csv is Ubiquiti's, copied from your own console.
#
# Build from the repository root:  docker build -f docker/Dockerfile -t diy-key .
FROM python:3.11-slim-bookworm

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       ca-certificates curl ffmpeg postgresql-client openssl iproute2 util-linux \
       libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    # Same uid as the postgres user in the PostgreSQL image, so the shared socket directory
    # reads the same on both sides.
    && useradd --system --uid 999 --no-create-home --shell /usr/sbin/nologin postgres

WORKDIR /opt/diy-key/diykey

COPY diykey/requirements.txt diykey/requirements-lpr.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-lpr.txt

# Plate models: the same ALPR() defaults lpr.py loads, cached under /root/.cache.
RUN python -c "from fast_alpr import ALPR; ALPR(detector_providers=['CPUExecutionProvider'], ocr_providers=['CPUExecutionProvider'])"

ARG OPENCV_ZOO_REF=48b10fa505aeb51fbd127fc60a5c660040e823b7
RUN mkdir -p models \
    && z="https://github.com/opencv/opencv_zoo/raw/${OPENCV_ZOO_REF}/models" \
    && curl -fsSL -o models/face_detection_yunet_2023mar.onnx \
       "$z/face_detection_yunet/face_detection_yunet_2023mar.onnx" \
    && curl -fsSL -o models/face_recognition_sface_2021dec.onnx \
       "$z/face_recognition_sface/face_recognition_sface_2021dec.onnx" \
    && printf '%s  %s\n' \
       8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 models/face_detection_yunet_2023mar.onnx \
       0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79 models/face_recognition_sface_2021dec.onnx \
       | sha256sum -c -

COPY diykey/ ./

# Adoption state (token, TLS keypair the console pins): keep this volume across upgrades.
VOLUME ["/state"]

# run_all.py takes identity from DIYKEY_* (core/config.py ENV_OVERRIDES): DIYKEY_MAC,
# DIYKEY_DEVICE_ID, DIYKEY_GUID, DIYKEY_CONSOLE_HOST. The listeners bind eth0's own IP.
# It needs root (SO_BINDTODEVICE); the gRPC stage is a stub no console dials, so it is off.
ENV DIYKEY_IFACE=eth0 \
    PYTHONUNBUFFERED=1
CMD ["python", "run_all.py", "--state-dir", "/state", "--skip-grpc"]
