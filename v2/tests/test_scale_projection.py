import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from make_scale_fixtures import BALL_DIAMETER,CAMERA_HEIGHT,CX,CY,FX,project


class ProjectionTest(unittest.TestCase):
    def test_height_is_optical_depth_not_image_vertical(self):
        a,b=project('rapid_height',0),project('rapid_height',1)
        self.assertEqual(a['x'],CX);self.assertEqual(b['x'],CX)
        self.assertEqual(a['y'],CY);self.assertEqual(b['y'],CY)
        self.assertNotEqual(a['radius'],b['radius'])
        for s in [a,b]:
            self.assertAlmostEqual(s['depth_z_m']+s['world_y_m'],CAMERA_HEIGHT)
            self.assertAlmostEqual(FX*BALL_DIAMETER/(2*s['radius']),s['depth_z_m'])
            self.assertAlmostEqual(s['world_vy_m_s'],-s['depth_rate_m_s'])

    def test_projection_derivatives_against_finite_difference(self):
        h=1e-4
        for name in ['gentle_height','rapid_height','height_and_lateral']:
            for t in [.2,1.1,2.6,4.2]:
                a,b,c=project(name,t-h),project(name,t),project(name,t+h)
                for value,velocity,acceleration in [('x','vx','ax'),('radius','radius_rate','radius_accel')]:
                    self.assertAlmostEqual((c[value]-a[value])/(2*h),b[velocity],delta=1e-4)
                    self.assertAlmostEqual((c[value]-2*b[value]+a[value])/h**2,b[acceleration],delta=1e-3)


if __name__=='__main__':unittest.main()
