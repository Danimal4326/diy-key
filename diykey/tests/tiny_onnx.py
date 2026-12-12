# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tiny ONNX files for tests, written as raw protobuf because the image has onnxruntime but not
the onnx package. Each output is a ConstantOfShape of zeros, so onnxruntime opens the file
without any weights; the declared shapes are what the model checks compare.
"""

FLOAT, UINT8, INT64 = 1, 2, 7


def _varint(n):
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _int(field, n):
    return _varint(field << 3) + _varint(n)


def _bytes(field, payload):
    return _varint(field << 3 | 2) + _varint(len(payload)) + payload


def _str(field, text):
    return _bytes(field, text.encode())


def _value_info(name, elem, shape):
    dims = b"".join(_bytes(1, _int(1, d) if isinstance(d, int) else _str(2, str(d)))
                    for d in shape)
    tensor = _int(1, elem) + _bytes(2, dims)
    return _str(1, name) + _bytes(2, _bytes(1, tensor))


def model(inputs, outputs, metadata=None):
    """ONNX bytes. inputs: [(name, shape)] or [(name, shape, elem)]; outputs: [(name, shape)],
    float. A symbolic dim (a str) is 1 in the constant behind it."""
    nodes, inits, graph_in, graph_out = b"", b"", b"", b""
    for spec in inputs:
        name, shape = spec[0], spec[1]
        elem = spec[2] if len(spec) > 2 else FLOAT
        graph_in += _bytes(11, _value_info(name, elem, shape))
    for i, (name, shape) in enumerate(outputs):
        concrete = [d if isinstance(d, int) else 1 for d in shape]
        shape_name = f"shape_{i}"
        tensor = (_int(1, len(concrete))
                  + _int(2, INT64)
                  + _bytes(7, b"".join(_varint(d) for d in concrete))
                  + _str(8, shape_name))
        inits += _bytes(5, tensor)
        node = _str(1, shape_name) + _str(2, name) + _str(3, f"node_{i}") + \
            _str(4, "ConstantOfShape")
        nodes += _bytes(1, node)
        graph_out += _bytes(12, _value_info(name, FLOAT, shape))
    graph = nodes + _str(2, "tiny") + inits + graph_in + graph_out
    out = _int(1, 8) + _str(2, "diykey-test") + _bytes(7, graph) + \
        _bytes(8, _str(1, "") + _int(2, 17))
    for key, value in (metadata or {}).items():
        out += _bytes(14, _str(1, key) + _str(2, value))
    return out


def write(path, inputs, outputs, metadata=None):
    with open(path, "wb") as f:
        f.write(model(inputs, outputs, metadata))
    return path
