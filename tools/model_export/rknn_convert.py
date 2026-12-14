# SPDX-License-Identifier: AGPL-3.0-or-later
"""Convert an exported COCO detector to an int8 RKNN model for the Rockchip NPU.

Called by run_job.py after a successful export when DIYKEY_RKNN_TARGET is set. RKNN Toolkit2
2.3.2 has an arm64 wheel, so this runs on the board itself.

Only the detector is converted. Three things shape the recipe:

- The exporters end the graph in one Concat of boxes (pixels, up to the input size) and class
  scores (0..1). int8 gives a tensor one scale, which would round every score away, so the
  model is cut before that Concat and RamTagger joins the two outputs again (Rockchip's model
  zoo cuts its YOLO exports for the same reason).
- The NPU takes NHWC uint8; the config divides by 255.
- A converted model can build cleanly and still answer with zeros. The converter records what
  the ONNX model finds in one calibration image in `<model>.rknn.check.npz`, and the key
  refuses an RKNN model that does not find the same things on its own NPU.

  python rknn_convert.py <model-folder> coco-detector rk3588 [--algorithm normal]
"""
import ast
import json
import os

import numpy as np

# Calibration images: the COCO subset of Rockchip's model zoo, pinned by commit and sha256.
CALIB_URL = ("https://raw.githubusercontent.com/airockchip/rknn_model_zoo/"
             "bad6c7334531becaf90a561988519b7bec34d0ab/datasets/COCO/subset/")
CALIB = (
    ("000000005001.jpg",
     "99600c56dc25c72dc1cc1d1f2b09aa33b97142560b54d034fa83a38fcf3c5b0f"),
    ("000000038829.jpg",
     "73f5b0fe070aaec65bbb7263d16d3d717a75304333fe939dcf086bd85d6ff2f9"),
    ("000000052891.jpg",
     "e55b86a1cda874117ba1bd855e38dbc9b5427b840c362d72330019676ec47a44"),
    ("000000075612.jpg",
     "ad55b7fe3105db47f033892e97ffe87a92c3545ae303f129d4bd59c5f211148a"),
    ("000000098261.jpg",
     "6d73f5967db3ef19680f17791dd7252e1acf189ddb0cf6590ed211f8da123475"),
    ("000000181542.jpg",
     "c0fdc24e1516a871e5dd195ff34a0da7b2227ef6486492545fb2548743ba4bf5"),
    ("000000215245.jpg",
     "8f26d81db7cb960105b0dbfdd5e2846a4aace8d2fb352b0698f00afb3fe6ebb4"),
    ("000000277005.jpg",
     "3cfea124dbcca946c927f9fefe4314b1a41ff8374adb316bdd969aca100b3d85"),
    ("000000288685.jpg",
     "cd33f1aae3ea110b6de7b35f2225bce018cf30248a78652955678d67b4c19a21"),
    ("000000301421.jpg",
     "a68205cde5ae859ac50c6cb563a0a3e5f7d780f28625afddeb8db153c7dcbb71"),
    ("000000334371.jpg",
     "92974746d650d1562788bde333d087df29ca666662b5b35855cac1f9e62f21b8"),
    ("000000348481.jpg",
     "7b4434ecb88a7379cd6d8327692ce2a1255100ef66bebd602b680e00b5a4206a"),
    ("000000373353.jpg",
     "bc8f393230d375ddce63522d13740ccac6419e646560c97695a12ea3cee0e6fa"),
    ("000000397681.jpg",
     "2d0a0055517147f3a0be7a13ab375f2ad3d41194f8a9d33fb510ca058c5e4662"),
    ("000000414673.jpg",
     "6eda0abfc23d8612800893b44c5a1fe8a4ceb0c43cfc86a3c0deac9a0681c53e"),
    ("000000419312.jpg",
     "7b953b528b2ae9fdc1c768710a8581c397ea552651ceeab6b59d2603f3223417"),
    ("000000465822.jpg",
     "f90159f0241e3358ef8eed729247385f2e682eb48e803ddad9134f41b9d558f3"),
    ("000000475732.jpg",
     "9f2c46374153ac27594475e3b42be01838eb35295068108a89134ad6c73532e7"),
    ("000000559707.jpg",
     "50ae104992c88d5356fa5087bd62c51904134cb6ffa507e4c503024c75efe403"),
    ("000000574315.jpg",
     "b4f4f99c9f1231ed99efa94744f4ae8ef9657ff69ce14a8d0ca60c7f5974dc13"),
)

# How int8 ranges are calibrated. Measured on an RK3588 over the calibration images, detections
# matching ONNX: YOLOv9-s 320 (the exporter's model) 139 of 156 with kl_divergence, 115 with
# normal; YOLOv8n 640 188 of 209 with normal, 155 with kl_divergence. mmse is too slow there.
ALGORITHM = "kl_divergence"

# RetinaFace, the face detector on the Rockchip NPU. The model zoo publishes the ONNX and a
# one-image calibration set; the conversion settings are its Python convert.py.
FACE_ONNX = "RetinaFace_mobile320.onnx"
FACE_CALIB_URL = ("https://raw.githubusercontent.com/airockchip/rknn_model_zoo/"
                  "bad6c7334531becaf90a561988519b7bec34d0ab/examples/RetinaFace/model/test.jpg")
FACE_CALIB_SHA256 = "25efa6be22e9a7e87a2e8b2020f88ac1cbd38a06b49b2cb379e2bba9fca2b6fc"


def calibration_images(folder):
    from _common import fetch
    os.makedirs(folder, exist_ok=True)
    return [fetch(CALIB_URL + name, os.path.join(folder, name), digest)
            for name, digest in CALIB]


def letterbox(path, size):
    """The uint8 RGB square RamTagger feeds the detector."""
    import cv2
    img = cv2.imread(path)
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = round(h * scale), round(w * scale)
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def expected_detections(out, conf=0.5):
    """[[class, cx, cy, w, h]] from the ONNX model's [1, 4 + classes, N] output."""
    import cv2
    rows = out[0].T
    cls = rows[:, 4:].argmax(1)
    best = rows[np.arange(len(cls)), 4 + cls]
    keep = best >= conf
    boxes, best, cls = rows[keep, :4], best[keep], cls[keep]
    rects = [[float(cx - w / 2), float(cy - h / 2), float(w), float(h)]
             for cx, cy, w, h in boxes]
    idx = cv2.dnn.NMSBoxes(rects, best.tolist(), conf, 0.5) if rects else []
    return [[float(cls[i]), *map(float, boxes[i])] for i in np.array(idx).flatten()]


def split_outputs(model):
    """The two tensors the graph's final Concat joins: boxes, then class scores."""
    out = model.graph.output[0].name
    node = next((n for n in model.graph.node if out in n.output), None)
    if node is None or node.op_type != "Concat" or len(node.input) != 2:
        raise RuntimeError("the detector does not end in a Concat of boxes and class scores")
    return list(node.input)


def _opset19(path):
    """A temporary opset-19 copy for Toolkit2 2.3.2, which refuses opset 20."""
    import onnx
    model = onnx.load(path)
    if all(o.version <= 19 for o in model.opset_import):
        return path, None
    try:
        model = onnx.version_converter.convert_version(model, 19)
    except Exception as e:  # noqa: BLE001 - report the original exporter and model
        raise RuntimeError(f"cannot lower {os.path.basename(path)} to opset 19: {e}")
    tmp = path + ".rknn19.onnx"
    onnx.save(model, tmp)
    return tmp, tmp


def convert_detector(path, target, calib_dir, algorithm=ALGORITHM):
    """Write <model>.rknn, .rknn.json and .rknn.check.npz beside path; return the three."""
    import onnx
    import onnxruntime as ort
    from rknn.api import RKNN

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    try:
        size = int(inp.shape[2])
    except (IndexError, TypeError, ValueError):
        raise RuntimeError(f"{os.path.basename(path)} has no static square input")
    raw = sess.get_modelmeta().custom_metadata_map.get("names")
    names = ast.literal_eval(raw) if raw else {}

    images = calibration_images(calib_dir)
    # The reference image is the one the ONNX model finds most in.
    reference, expected = None, []
    for image in images:
        rgb = letterbox(image, size)
        x = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255
        found = expected_detections(sess.run(None, {inp.name: x})[0])
        if len(found) > len(expected):
            reference, expected = rgb, found
    if not expected:
        raise RuntimeError(f"{os.path.basename(path)} finds nothing in the calibration images")

    out = os.path.splitext(path)[0] + ".rknn"
    source, temporary = _opset19(path)
    dataset = os.path.join(calib_dir, "dataset.txt")
    with open(dataset, "w", encoding="utf-8") as f:
        f.writelines(os.path.abspath(i) + "\n" for i in images)
    rk = RKNN(verbose=False)
    try:
        rk.config(target_platform=target, mean_values=[[0, 0, 0]],
                  std_values=[[255, 255, 255]], quantized_algorithm=algorithm)
        model = onnx.load(source)
        if rk.load_onnx(model=source, inputs=[model.graph.input[0].name],
                        input_size_list=[[1, 3, size, size]],
                        outputs=split_outputs(model)) != 0:
            raise RuntimeError(f"load_onnx failed for {path}")
        if rk.build(do_quantization=True, dataset=dataset) != 0:
            raise RuntimeError(f"build failed for {path}")
        if rk.export_rknn(out) != 0:
            raise RuntimeError(f"export_rknn failed for {path}")
    finally:
        rk.release()
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    with open(out + ".json", "w", encoding="utf-8") as f:
        json.dump({"input_size": size, "names": names, "source": os.path.basename(path),
                   "target": target}, f, indent=1, sort_keys=True)
        f.write("\n")
    np.savez_compressed(out + ".check.npz", image=reference,
                        expected=np.array(expected, np.float32))
    return [out, out + ".json", out + ".check.npz"]


def convert_face(path, target, calib_dir=None):
    """Convert RetinaFace_mobile320.onnx with the model zoo's quantization recipe."""
    import tempfile
    from _common import fetch

    if calib_dir:
        return _convert_face(path, target, calib_dir, fetch)
    with tempfile.TemporaryDirectory() as tmp:
        return _convert_face(path, target, tmp, fetch)


def _convert_face(path, target, calib_dir, fetch):
    os.makedirs(calib_dir, exist_ok=True)
    image = fetch(FACE_CALIB_URL, os.path.join(calib_dir, "RetinaFace-test.jpg"),
                  FACE_CALIB_SHA256)
    dataset = os.path.join(calib_dir, "RetinaFace-dataset.txt")
    with open(dataset, "w", encoding="utf-8") as f:
        f.write(image + "\n")
    out = os.path.splitext(path)[0] + ".rknn"
    from rknn.api import RKNN
    rk = RKNN(verbose=False)
    try:
        if rk.config(mean_values=[[104, 117, 123]], std_values=[[1, 1, 1]],
                     target_platform=target) != 0:
            raise RuntimeError(f"config failed for {path}")
        if rk.load_onnx(model=path) != 0:
            raise RuntimeError(f"load_onnx failed for {path}")
        if rk.build(do_quantization=True, dataset=dataset) != 0:
            raise RuntimeError(f"build failed for {path}")
        if rk.export_rknn(out) != 0:
            raise RuntimeError(f"export_rknn failed for {path}")
    finally:
        rk.release()
    return [out]


def convert_folder(folder, kind, target, calib_dir=None, algorithm=ALGORITHM):
    """Convert the folder's detector or face model; return the files written."""
    if kind == "face-pair":
        path = os.path.join(folder, FACE_ONNX)
        if not os.path.isfile(path):
            return []
        return convert_face(path, target, calib_dir)
    if kind != "coco-detector":
        return []
    onnx_path = next((os.path.join(folder, n) for n in sorted(os.listdir(folder))
                      if n.endswith(".onnx") and not n.endswith(".rknn19.onnx")), "")
    if not onnx_path:
        return []
    if calib_dir:
        return convert_detector(onnx_path, target, calib_dir, algorithm)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        return convert_detector(onnx_path, target, tmp, algorithm)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Convert one exported model folder to RKNN.")
    ap.add_argument("folder")
    ap.add_argument("kind")
    ap.add_argument("target")
    ap.add_argument("--calib-dir", help="where the calibration images are kept")
    ap.add_argument("--algorithm", choices=("kl_divergence", "normal", "mmse"),
                    default=ALGORITHM, help="int8 calibration method (normal suits YOLOv8n)")
    args = ap.parse_args(argv)
    for path in convert_folder(args.folder, args.kind, args.target, args.calib_dir,
                               args.algorithm):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
