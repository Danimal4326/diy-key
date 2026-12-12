# SPDX-License-Identifier: AGPL-3.0-or-later
"""Transformer text models from a folder: one ONNX file and its Hugging Face tokenizer.json.

Shared by e5_embed (the session-search text encoder) and rerank_server (the cross-encoder
behind Protect's rerank()). Both ship from their publishers as exactly this pair, so no export
step and no torch are needed: `tokenizers` reproduces the publisher's tokenization, and
onnxruntime runs the model on the CPU. A device of CPU-OV or GPU runs it on OpenVINO instead,
falling back to onnxruntime when that fails, as reid_model does.
"""
import glob
import logging
import os
import threading

import numpy as np

log = logging.getLogger("diykey.textmodel")

TOKENIZER = "tokenizer.json"


def find_files(path):
    """(model.onnx, tokenizer.json) in a model folder: the .onnx at the top or under onnx/,
    exactly one of it. ValueError names what is missing."""
    path = os.path.expanduser(path or "")
    if not os.path.isdir(path):
        raise ValueError(f"{path!r} is not a folder")
    onnx = sorted(glob.glob(os.path.join(path, "*.onnx"))) or \
        sorted(glob.glob(os.path.join(path, "onnx", "*.onnx")))
    tok = os.path.join(path, TOKENIZER)
    if len(onnx) != 1 or not os.path.isfile(tok):
        raise ValueError(f"{path}: needs one .onnx and {TOKENIZER} "
                         f"(found {len(onnx)} .onnx, tokenizer {os.path.isfile(tok)})")
    return onnx[0], tok


def files_stamp(path):
    """The model and tokenizer files find_files looks at, each with its mtime and size, so a
    failed load can be retried once they appear or change. Never raises."""
    path = os.path.expanduser(path or "")
    names = (glob.glob(os.path.join(path, "*.onnx"))
             + glob.glob(os.path.join(path, "onnx", "*.onnx"))
             + [os.path.join(path, TOKENIZER)])
    stamp = []
    for name in sorted(names):
        try:
            st = os.stat(name)
        except OSError:
            continue
        stamp.append((name, st.st_mtime_ns, st.st_size))
    return tuple(stamp)


def mean_pool(hidden, mask):
    """Average of the token vectors the attention mask keeps, one row per input: the pooling
    the e5 models were trained with."""
    m = mask.astype(np.float32)[..., None]
    return (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)


def unit_rows(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(n, 1e-12, None)


class TextModel:
    """A tokenizer and a compiled model; run(texts or pairs) gives the model's first output."""

    def __init__(self, path, device="", threads=None, max_length=512, pairs=False):
        from tokenizers import Tokenizer
        from diykey.core import config
        onnx, tok = find_files(path)
        self.tokenizer = Tokenizer.from_file(tok)
        # A (query, document) pair is cut on the document side, so the query always survives.
        self.tokenizer.enable_truncation(max_length=max_length,
                                         strategy="only_second" if pairs else "longest_first")
        self.tokenizer.enable_padding()
        self.threads = threads or config.torch_threads()
        self.path = onnx
        self._lock = threading.Lock()
        device = (device or "").strip().upper()
        if device in ("", "CPU"):
            self._run, self.description = self._ort(onnx)
        else:
            try:
                self._run, self.description = self._openvino(
                    onnx, "CPU" if device == "CPU-OV" else device)
            except Exception as e:  # noqa: BLE001 -- onnxruntime runs the same file
                log.warning("%s: OpenVINO %s unavailable (%r); using onnxruntime",
                            os.path.basename(path), device, e)
                self._run, self.description = self._ort(onnx)

    def _ort(self, onnx):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        session = ort.InferenceSession(onnx, opts, providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in session.get_inputs()]
        return (lambda feed: session.run(None, feed)[0]), f"onnxruntime CPU, {self.threads} threads"

    def _openvino(self, onnx, device):
        import openvino as ov
        core = ov.Core()
        model = core.read_model(onnx)
        # f32: the scores feed Protect's fixed thresholds, and f16 would move them.
        config = {"INFERENCE_PRECISION_HINT": "f32"}
        if device == "CPU":
            config["INFERENCE_NUM_THREADS"] = self.threads
        elif device.startswith("GPU"):
            # LOW lets a shared iGPU run the NVR detector first: its detections create the events.
            config.update(GPU_QUEUE_PRIORITY="LOW", GPU_QUEUE_THROTTLE="LOW")
        compiled = core.compile_model(model, device, config)
        self.inputs = [p.get_any_name() for p in compiled.inputs]
        request = compiled.create_infer_request()
        return (lambda feed: request.infer(feed)[0].copy()), f"OpenVINO {device} f32"

    def encode(self, items):
        """Every input a BERT-style model may take, for a batch of strings or pairs."""
        enc = self.tokenizer.encode_batch(list(items))
        return {"input_ids": np.asarray([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.asarray([e.attention_mask for e in enc], dtype=np.int64),
                "token_type_ids": np.asarray([e.type_ids for e in enc], dtype=np.int64)}

    def run(self, items):
        """(first output, attention mask) for a batch."""
        values = self.encode(items)
        feed = {name: values[name] for name in self.inputs}
        with self._lock:
            out = self._run(feed)
        return np.asarray(out, dtype=np.float32), values["attention_mask"]
