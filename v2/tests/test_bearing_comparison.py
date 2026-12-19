import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from compare_bearing_models import compare, models, separation


class Comparison(unittest.TestCase):
    def test_separation_has_known_angle_and_zero(self):
        self.assertAlmostEqual(separation([1., 0., 0.], [0., 0., 1.]), 90.)
        self.assertEqual(separation([0., 0., 1.], [0., 0., 1.]), 0.)

    def test_frozen_pixels_timestamps_and_missing_stay_separate(self):
        configs = [json.loads((ROOT / 'configs' / name).read_text()) for name in
            ['cam2-bearing-hfov86p7-1080p-assumed.json', 'cam2-bearing-brown4-candidate-20261119.json']]
        rows = [dict(frame=i, time_s=i*.04, pts=i*600, time_base=[1, 15000], center=center, reason='test')
                for i, center in enumerate([[400.5, 550.25], None, [1500., 530.]])]
        output = compare(rows, models(*configs))
        for old, new in zip(rows, output):
            for key in old:
                self.assertEqual(new[key], old[key])
            self.assertFalse(new['angle_calibrated_valid'])
        self.assertIsNone(output[1]['ray_separation_deg'])
        self.assertFalse(output[1]['models']['candidate']['estimate_available'])
        self.assertIsNotNone(output[2]['ray_separation_deg'])


if __name__ == '__main__':
    unittest.main()
