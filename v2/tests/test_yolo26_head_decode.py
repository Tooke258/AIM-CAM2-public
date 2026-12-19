from pathlib import Path
import importlib.util
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from yolo26_head_decode import HEAD_FLOATS, head_views, decode_heads


class HeadDecodeTests(unittest.TestCase):
    def test_matches_existing_sdk_decoder_arithmetic(self):
        # Exercise the unchanged decoder with fake SDK input; no PC NPU required.
        path = Path(__file__).resolve().parents[1]/'tools/maixcam2_yolo_raw.py'
        spec = importlib.util.spec_from_file_location('reference_raw_yolo_for_test', path)
        reference = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'maix': SimpleNamespace(image=None, nn=None, tensor=None)}):
            spec.loader.exec_module(reference)
        rng = np.random.default_rng(20261121)
        flat = rng.normal(size=HEAD_FLOATS).astype(np.float32)
        heads = head_views(flat)
        for b, c in heads:
            b[:] = rng.uniform(-.2, 4, b.shape)
            c[:] = rng.uniform(-8, 6, c.shape)
        detector = reference.RawYOLO26.__new__(reference.RawYOLO26)
        detector.net = SimpleNamespace(forward_image=lambda *a, **k: {})
        detector.checked_shapes = False
        detector.head = lambda outputs, stride: heads[(8, 16, 32).index(stride)]
        img = SimpleNamespace(width=lambda: 320, height=lambda: 320)
        for integer in (False, True):
            detector.integer_boxes = integer
            for confidence in (.2, .35, .9):
                expected = detector.detect(img, conf_th=confidence)
                actual = decode_heads(heads, conf_th=confidence, integer_boxes=integer)
                self.assertEqual([vars(o) for o in expected], [vars(o) for o in actual])

    def test_head_views_borrow_one_slot_without_overlap(self):
        flat = np.zeros(HEAD_FLOATS, np.float32)
        for index, (b, c) in enumerate(head_views(flat)):
            b[:] = index*2+1
            c[:] = index*2+2
        values, counts = np.unique(flat, return_counts=True)
        np.testing.assert_array_equal(values, [1, 2, 3, 4, 5, 6])
        np.testing.assert_array_equal(counts, [6400, 1600, 1600, 400, 400, 100])
        for bad in [flat.astype(np.float64), flat[:-1]]:
            with self.assertRaises(ValueError):
                head_views(bad)

