# SPDX-License-Identifier: AGPL-3.0-or-later
#
# DIY-Key for a Linux x86-64 host, CPU only. Build from the repository root:
#   docker build -f docker/Dockerfile -t diy-key .
#
# Protect's ram_tags.csv is Ubiquiti's, so it is never in the image: mount it under /models and
# set DIYKEY_RAM_TAGS (see docs/docker.md).

FROM python:3.11-bookworm AS models
ARG WITH_RAM_PLUS=0
COPY scripts/model_export/requirements.txt /export/
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.15.0 torchvision==0.29.2 \
    && pip install --no-cache-dir -r /export/requirements.txt
COPY scripts/model_export/ /export/
RUN python /export/export_yolov9.py /work /out
RUN if [ "$WITH_RAM_PLUS" = 1 ]; then \
        python /export/export_ram_plus.py /work /out/ram_plus; \
    fi

FROM python:3.11-slim-bookworm

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       ca-certificates curl ffmpeg postgresql-client openssl iproute2 util-linux \
       libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    # The PostgreSQL image's uid: diy-key applies Protect's password rotation over their socket.
    && useradd --system --uid 999 --no-create-home --shell /usr/sbin/nologin postgres

WORKDIR /opt/diy-key/diykey

COPY diykey/requirements.txt diykey/requirements-lpr.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-lpr.txt

# Plate models fetched at build time, so plate tasks never download them.
RUN python -c "from fast_alpr import ALPR; ALPR(detector_providers=['CPUExecutionProvider'], ocr_providers=['CPUExecutionProvider'])"

# Face models: OpenCV zoo, MIT / Apache-2.0.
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
COPY --from=models /out/ models/

# Adoption state (token, TLS keypair the console pins): keep this volume across upgrades.
VOLUME ["/state"]

# Root binds to eth0 (SO_BINDTODEVICE); gRPC is off because no console dials it.
ENV DIYKEY_IFACE=eth0 \
    PYTHONUNBUFFERED=1
CMD ["python", "run_all.py", "--state-dir", "/state", "--skip-grpc"]
