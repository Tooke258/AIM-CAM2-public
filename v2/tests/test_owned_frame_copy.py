from pathlib import Path
import sys
import gc
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from owned_frame_copy import OwnedFrameCopy


class OwnedCopyTests(unittest.TestCase):
    def test_retains_source_storage_and_updates_only_owned_target_slot(self):
        expected = np.arange(8*10*3, dtype=np.uint8).reshape(8, 10, 3)
        frames = [expected.copy(), expected[:, ::-1].copy()]
        targets = np.full((2, 8, 10, 3), 63, np.uint8)
        copier = OwnedFrameCopy(frames, targets)
        del frames
        gc.collect()
        copier.copy(0, 1)
        np.testing.assert_array_equal(targets[1], expected)
        self.assertTrue((targets[0] == 63).all())
        copier.copy(1, 0)
        np.testing.assert_array_equal(targets[0], expected[:, ::-1])
        np.testing.assert_array_equal(targets[1], expected)

    def test_rejects_layout_changes_and_out_of_bounds_indices(self):
        target = np.empty((2, 8, 10, 3), np.uint8)
        for source in [target[0, :, ::-1], np.empty((8, 9, 3), np.uint8), target[0].astype(np.float32)]:
            with self.assertRaises(ValueError):
                OwnedFrameCopy([source], target)
        copier = OwnedFrameCopy([target[0].copy()], target)
        for index, slot in [(-1, 0), (1, 0), (0, -1), (0, 2)]:
            with self.assertRaises(IndexError):
                copier.copy(index, slot)
