# SPDX-License-Identifier: AGPL-3.0-or-later
"""Download the face models diy-key loads from DIYKEY_FACE_MODELS.

YuNet (MIT) and SFace (Apache-2.0) are the CPU pair, taken from the same pinned
opencv_zoo commit as the Docker build and checked by sha256. RetinaFace is the
Rockchip model-zoo ONNX; when the converter runs with DIYKEY_RKNN_TARGET, run_job.py
turns it into RetinaFace_mobile320.rknn beside the other two for the NPU path.

No torch is needed: this exporter only downloads the published files.

  python export_face.py <work-dir> <out-dir>

Writes face_detection_yunet_2023mar.onnx, face_recognition_sface_2021dec.onnx and
RetinaFace_mobile320.onnx. The work directory is unused.
"""
import argparse
import os

from _common import fetch

OPENCV_ZOO_REF = "48b10fa505aeb51fbd127fc60a5c660040e823b7"
OPENCV_ZOO = f"https://github.com/opencv/opencv_zoo/raw/{OPENCV_ZOO_REF}/models"
YUNET_FILE = "face_detection_yunet_2023mar.onnx"
SFACE_FILE = "face_recognition_sface_2021dec.onnx"
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
SFACE_SHA256 = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
RETINAFACE_FILE = "RetinaFace_mobile320.onnx"
RETINAFACE_URL = ("https://ftrg.zbox.filez.com/v2/delivery/data/"
                  "95f00b0fc900458ba134f8b180b3f7a1/examples/RetinaFace/"
                  "RetinaFace_mobile320.onnx")
RETINAFACE_SHA256 = "1061ac88e7c833cf058c3e8eb50367dc5e3daadcc14967b5dede8ac4409b86fa"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("work_dir", help="unused; kept for the exporter interface")
    ap.add_argument("out_dir")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    fetch(f"{OPENCV_ZOO}/face_detection_yunet/{YUNET_FILE}",
          os.path.join(args.out_dir, YUNET_FILE), YUNET_SHA256)
    fetch(f"{OPENCV_ZOO}/face_recognition_sface/{SFACE_FILE}",
          os.path.join(args.out_dir, SFACE_FILE), SFACE_SHA256)
    fetch(RETINAFACE_URL, os.path.join(args.out_dir, RETINAFACE_FILE),
          RETINAFACE_SHA256)
    print("wrote", ", ".join((YUNET_FILE, SFACE_FILE, RETINAFACE_FILE)))


if __name__ == "__main__":
    main()
