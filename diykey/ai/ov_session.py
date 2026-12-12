# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional OpenVINO sessions for ram_tagger's detector and RAM++ (DIYKEY_ACCEL=openvino).

The openvino package is used directly because onnxruntime-openvino lags the onnxruntime release
diy-key pins.
"""
import logging
import os
import threading

log = logging.getLogger("diykey.ov")
# Set by ucp4_client to <state dir>/openvino-cache; None compiles without a cache.
CACHE_DIR = None


def npu_config():
    """The NPU runs f16 only: an f32 hint makes the compile fail. RAM++ takes over a minute to
    compile for it, hence the cache."""
    return {"CACHE_DIR": CACHE_DIR} if CACHE_DIR else {}


def execution_devices(compiled):
    """EXECUTION_DEVICES as a list: the NPU plugin gives a plain string."""
    used = compiled.get_property("EXECUTION_DEVICES")
    return [used] if isinstance(used, str) else list(used)


def session(path, providers):
    if (os.environ.get("DIYKEY_ACCEL") or "").strip().lower() == "openvino":
        device = (os.environ.get("DIYKEY_OPENVINO_DEVICE") or "GPU").strip().upper()
        try:
            s = OpenVinoSession(path, device)
        except Exception as e:  # noqa: BLE001 -- onnxruntime can still run the model
            log.warning("OpenVINO %s unavailable for %s (%r); using onnxruntime", device, path, e)
        else:
            log.info("OpenVINO: %s on %s", path, s.description)
            return s
    import onnxruntime as ort
    return ort.InferenceSession(path, providers=providers)


class _Input:
    def __init__(self, name, shape):
        self.name, self.shape = name, shape


class _ModelMeta:
    def __init__(self, custom_metadata_map):
        self.custom_metadata_map = custom_metadata_map


class OpenVinoSession:
    """The part of onnxruntime.InferenceSession that ram_tagger calls, over a compiled model."""

    def __init__(self, path, device):
        import openvino as ov
        core = ov.Core()
        kind = device.split(".")[0]
        if kind in ("CPU", "GPU", "NPU") and \
                not any(d.split(".")[0] == kind for d in core.available_devices):
            raise RuntimeError(f"no {device} device in {core.available_devices}")
        model = core.read_model(path)
        # ram_tagger feeds one image; a fixed batch keeps the GPU on a static-shape kernel.
        for port in model.inputs:
            ps = port.get_partial_shape()
            if not ps.is_static and ps.rank.is_static and ps[0].is_dynamic:
                model.reshape({port.get_any_name():
                               [1] + [d.get_length() if d.is_static else -1 for d in list(ps)[1:]]})
        # OpenVINO's ONNX reader keeps metadata_props under rt_info "framework".
        fw = model.get_rt_info()["framework"] if model.has_rt_info(["framework"]) else {}
        self._meta = _ModelMeta({k: v.astype(str) for k, v in fw.items()})
        config = {}
        if kind == "GPU":
            # LOW lets a shared iGPU run the NVR detector first: its detections create the events.
            supported = core.get_property(device, "SUPPORTED_PROPERTIES")
            config = {k: "LOW" for k in ("GPU_QUEUE_PRIORITY", "GPU_QUEUE_THROTTLE")
                      if k in supported}
        elif kind == "NPU":
            config = npu_config()
        self._model = core.compile_model(model, device, config)
        self._inputs = [_Input(p.get_any_name(), [d.get_length() if d.is_static else None
                                                  for d in p.get_partial_shape()])
                        for p in self._model.inputs]
        self._providers = [f"OpenVINO:{device}"]
        # An InferRequest is not safe to share, and detect() runs on several task threads.
        self._local = threading.local()
        used = execution_devices(self._model)
        precision = self._model.get_property("INFERENCE_PRECISION_HINT")
        # A model loaded from CACHE_DIR can report the hint as a str, a fresh compile as a Type.
        precision = precision if isinstance(precision, str) else precision.to_string()
        self.description = "%s (%s, %s%s)" % (
            ",".join(used), core.get_property(used[0], "FULL_DEVICE_NAME"),
            precision, "".join(f", {k}={v}" for k, v in config.items() if k != "CACHE_DIR"))

    def get_inputs(self):
        return self._inputs

    def get_providers(self):
        return self._providers

    def get_modelmeta(self):
        return self._meta

    def run(self, output_names, feed):
        req = getattr(self._local, "request", None)
        if req is None:
            req = self._local.request = self._model.create_infer_request()
        res = req.infer(feed)
        ports = self._model.outputs if output_names is None \
            else [self._model.output(n) for n in output_names]
        return [res[p] for p in ports]
