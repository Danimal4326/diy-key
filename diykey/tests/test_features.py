# SPDX-License-Identifier: AGPL-3.0-or-later
"""Device detection for the hardware choices: vendor matching and the Rockchip NPU."""
import tempfile
import unittest
from pathlib import Path

from diykey.core import features


class DeviceNodesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.sysroot = self.root / "sys"

    def node(self, name="renderD128"):
        path = self.root / name
        path.touch()
        return str(path)

    def test_unknown_vendor_is_not_intel_when_sysfs_is_present(self):
        (self.sysroot / "class" / "drm" / "renderD128" / "device").mkdir(parents=True)
        self.assertEqual(
            features._device_nodes(str(self.root / "renderD*"), "drm", "0x8086",
                                   sysfs_root=str(self.sysroot)),
            [])

    def test_unknown_vendor_counts_when_sysfs_is_absent(self):
        node = self.node()
        self.assertEqual(
            features._device_nodes(str(self.root / "renderD*"), "drm", "0x8086",
                                   sysfs_root=str(self.sysroot)),
            [node])

    def test_intel_vendor_counts(self):
        vendor = self.sysroot / "class" / "drm" / "renderD128" / "device" / "vendor"
        vendor.parent.mkdir(parents=True)
        vendor.write_text("0x8086\n")
        node = self.node()
        self.assertEqual(
            features._device_nodes(str(self.root / "renderD*"), "drm", "0x8086",
                                   sysfs_root=str(self.sysroot)),
            [node])

    def test_non_intel_vendor_is_ignored(self):
        vendor = self.sysroot / "class" / "drm" / "renderD128" / "device" / "vendor"
        vendor.parent.mkdir(parents=True)
        vendor.write_text("0x1d17\n")
        self.assertEqual(
            features._device_nodes(str(self.root / "renderD*"), "drm", "0x8086",
                                   sysfs_root=str(self.sysroot)),
            [])

    def test_rockchip_npu_compatible_node(self):
        compatible = (self.sysroot / "class" / "drm" / "renderD129" / "device" / "of_node" /
                      "compatible")
        compatible.parent.mkdir(parents=True)
        compatible.write_text("rockchip,rk3588-rknpu\n")
        self.assertTrue(features._rockchip_npu(str(self.sysroot)))

    def test_rockchip_display_is_not_an_npu(self):
        compatible = (self.sysroot / "class" / "drm" / "renderD128" / "device" / "of_node" /
                      "compatible")
        compatible.parent.mkdir(parents=True)
        compatible.write_text("rockchip,display-subsystem\n")
        self.assertFalse(features._rockchip_npu(str(self.sysroot)))

    def test_rknpu_debug_node_is_detected(self):
        load = self.sysroot / "kernel" / "debug" / "rknpu" / "load"
        load.parent.mkdir(parents=True)
        load.write_text("NPU load:  Core0: 0%\n")
        self.assertTrue(features._rockchip_npu(str(self.sysroot)))


if __name__ == "__main__":
    unittest.main()
