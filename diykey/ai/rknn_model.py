# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small RKNNLite wrapper shared by the Rockchip NPU model backends.

The runtime is Linux/RK3588 only and is imported lazily, so an x86 or macOS
install can import the modules and report the missing runtime cleanly. RKNNLite
is not safe to call from several threads, so one lock covers load and inference.
"""
import os
import threading

import numpy as np


def available():
    import importlib.util
    return importlib.util.find_spec("rknnlite") is not None


def model_for(path):
    """The .rknn file that belongs to an ONNX path, or the path itself."""
    path = os.path.expanduser(str(path or ""))
    return path if path.lower().endswith(".rknn") else os.path.splitext(path)[0] + ".rknn"


def sidecar(path):
    return path + ".json"


def read_sidecar(path):
    import json
    try:
        with open(sidecar(path), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


class RknnModel:
    """One loaded model. infer() returns the raw RKNN output list."""

    def __init__(self, path):
        from rknnlite.api import RKNNLite
        self.path = path
        self._lock = threading.Lock()
        self._rknn = RKNNLite()
        if self._rknn.load_rknn(path) != 0:
            raise RuntimeError(f"failed to load RKNN model: {path}")
        if self._rknn.init_runtime() != 0:
            raise RuntimeError("failed to init RKNN runtime")

    def infer(self, inputs):
        with self._lock:
            outputs = self._rknn.inference(inputs=list(inputs))
        if outputs is None:
            raise RuntimeError("RKNN inference failed")
        return [np.asarray(out) for out in outputs]

    def close(self):
        rknn, self._rknn = getattr(self, "_rknn", None), None
        if rknn is not None:
            rknn.release()

    def __del__(self):
        # A dropped session (the detector moved to a daemon) frees its NPU context.
        try:
            self.close()
        except Exception:  # noqa: BLE001 -- nothing to do about it here
            pass
