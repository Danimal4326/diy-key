# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""ucp4 record framing (protocol/ucp4/wire.py)."""
import json
import os
import struct
import unittest


from diykey.protocol.ucp4 import wire

# The service environment must not leak into tests; each test sets what it needs.
for _key in [k for k in os.environ if k.startswith("DIYKEY_")]:
    os.environ.pop(_key, None)


class TestPackRecord(unittest.TestCase):
    def test_header_shape(self):
        rec = wire.pack_record(3, {"a": 1})
        rtype, rec_format, compressed, reserved, length = struct.unpack(">BBBBI", rec[:8])
        self.assertEqual((rtype, rec_format, compressed, reserved), (3, 1, 0, 0))
        self.assertEqual(length, len(rec) - 8)
        self.assertEqual(json.loads(rec[8:]), {"a": 1})

    def test_u32_length_survives_large_payload(self):
        payload = {"blob": "x" * 70000}
        rec = wire.pack_record(2, payload)
        self.assertEqual(struct.unpack(">I", rec[4:8])[0], len(rec) - 8)
        self.assertEqual(wire.unpack_all_records(rec)[0][2], payload)

    def test_raw_body_format(self):
        blob = bytes(range(256)) * 400
        rec = wire.pack_record(2, blob)
        rtype, rec_format, _c, _r, length = struct.unpack(">BBBBI", rec[:8])
        self.assertEqual((rtype, rec_format, length), (2, 3, len(blob)))
        self.assertEqual(rec[8:], blob)
        self.assertEqual(wire.unpack_all_records(rec)[0][2], {"_raw_bytes": blob})

    def test_pack_message_head_then_body(self):
        data = wire.pack_message({"h": 1}, {"b": 2})
        recs = wire.unpack_all_records(data)
        self.assertEqual([r[0] for r in recs], [1, 2])
        self.assertEqual([r[2] for r in recs], [{"h": 1}, {"b": 2}])


class TestUnpack(unittest.TestCase):
    def test_multiple_and_trailing(self):
        data = (wire.pack_record(1, {"x": "y"})
                + wire.pack_record(2, {"n": 42})
                + b"\x01\x02\x03")
        recs = wire.unpack_all_records(data)
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[1][2], {"n": 42})

    def test_non_json_payload_is_raw(self):
        body = b"not json"
        data = struct.pack(">BBBBI", 7, 1, 0, 0, len(body)) + body
        self.assertEqual(wire.unpack_all_records(data), [(7, 1, {"_raw": "not json"})])

    def test_empty(self):
        self.assertEqual(wire.unpack_all_records(b""), [])


if __name__ == "__main__":
    unittest.main()
