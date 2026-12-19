from pathlib import Path
import sys
import unittest
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from reusable_yolo_input import ReusableYoloInput, copy_owned_heads
from yolo26_head_decode import HEAD_FLOATS, head_views


def reference(frame):
    h, w = frame.shape[:2]
    scale = 320/max(w, h)
    rw, rh = round(w*scale), round(h*scale)
    px, py = (320-rw)//2, (320-rh)//2
    tile = np.full((320, 320, 3), 114, np.uint8)
    tile[py:py+rh, px:px+rw] = cv2.resize(frame, (rw, rh))
    return cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)


class ReusableInputTests(unittest.TestCase):
    def test_matches_legacy_letterbox_and_keeps_output_allocation(self):
        rng = np.random.default_rng(20261121)
        for w, h in [(1300, 260), (260, 1300), (321, 239), (17, 9), (320, 320)]:
            reusable = ReusableYoloInput(w, h)
            address = reusable.rgb.ctypes.data
            for _ in range(3):
                frame = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                for view in [frame, frame[:, ::-1]]:
                    actual = reusable.prepare(view)
                    self.assertEqual(actual.ctypes.data, address)
                    np.testing.assert_array_equal(actual, reference(view))

    def test_rejects_input_mode_changes(self):
        reusable = ReusableYoloInput(100, 80)
        for frame in [np.zeros((80, 100, 3), np.float32), np.zeros((80, 101, 3), np.uint8)]:
            with self.assertRaises(ValueError):
                reusable.prepare(frame)

    def test_sdk_views_copied_before_tensor_reuse(self):
        flat = np.arange(HEAD_FLOATS, dtype=np.float32)
        outputs = {}
        for stride, (b, c) in zip((8, 16, 32), head_views(flat)):
            side = 320//stride
            outputs['bbox_s'+str(stride)] = b.reshape(1, side, side, 4)
            outputs['cls_s'+str(stride)] = c.reshape(1, side, side, 1)
        target = np.empty_like(flat)
        calls = []
        def converter(tensor, copy):
            calls.append(copy)
            return tensor
        copy_owned_heads(outputs, head_views(target), converter)
        np.testing.assert_array_equal(target, flat)
        flat[:] = -1
        self.assertTrue((target >= 0).all())
        self.assertEqual(calls, [False]*6)
        outputs['cls_s8'] = outputs['cls_s8'].astype(np.float64)
        with self.assertRaises(ValueError):
            copy_owned_heads(outputs, head_views(target), converter)
