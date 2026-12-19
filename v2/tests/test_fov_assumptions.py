import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from make_sphere_fixtures import focal_from_fov,trajectory


class FovTests(unittest.TestCase):
    def test_diagonal_is_not_horizontal(self):
        f=focal_from_fov(60,'diagonal')
        self.assertAlmostEqual(f,866.0254037844387)
        self.assertAlmostEqual(math.degrees(2*math.atan(1000/(2*f))),60)
        self.assertAlmostEqual(math.degrees(2*math.atan(800/(2*f))),49.58256179428978)
        self.assertAlmostEqual(math.degrees(2*math.atan(600/(2*f))),38.21321070173819)
        self.assertAlmostEqual(focal_from_fov(60,'horizontal'),692.820323027551)

    def test_invalid_fov(self):
        for degrees,axis in [(0,'diagonal'),(180,'diagonal'),(60,'unknown')]:
            with self.assertRaises(ValueError):focal_from_fov(degrees,axis)

    def test_soak_loop_is_continuous(self):
        for t in [0,.1,.8,1.9]:
            a,c=trajectory('soak_periodic',t);b,d=trajectory('soak_periodic',t+2)
            for k in a:self.assertAlmostEqual(a[k],b[k])
            self.assertLess(float(sum((c-d)**2)),1e-20)


if __name__=='__main__':unittest.main()
