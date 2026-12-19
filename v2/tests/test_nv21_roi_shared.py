from pathlib import Path
import sys
import unittest
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from nv21_roi_shared import Nv21RoiWriter


class Nv21SharedTests(unittest.TestCase):
    def test_direct_shared_conversion_matches_full_frame_then_crop(self):
        rng = np.random.default_rng(20261121)
        for width, height, roi in [(64, 48, [4, 2, 40, 30]), (1920, 1080, [400, 460, 1300, 260])]:
            writer = Nv21RoiWriter([width, height], roi)
            target = np.empty((roi[3], roi[2], 3), np.uint8)
            address = target.ctypes.data
            for _ in range(3):
                raw = rng.integers(0, 256, (height*3//2, width), dtype=np.uint8)
                expected = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_NV21)[roi[1]:roi[1]+roi[3], roi[0]:roi[0]+roi[2]]
                writer.write(raw, target)
                np.testing.assert_array_equal(target, expected)
                self.assertEqual(target.ctypes.data, address)

    def test_rejects_unaligned_or_changed_modes(self):
        for roi in [[1, 2, 40, 30], [4, 2, 41, 30], [40, 2, 40, 30]]:
            with self.assertRaises(ValueError):
                Nv21RoiWriter([64, 48], roi)
        writer = Nv21RoiWriter([64, 48], [4, 2, 40, 30])
        with self.assertRaises(ValueError):
            writer.write(np.zeros((72, 63), np.uint8), np.zeros((30, 40, 3), np.uint8))
