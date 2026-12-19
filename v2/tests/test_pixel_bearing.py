"""Angle definitions, distortion inversion and uncalibrated-output guards."""
import copy
import json
import math
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from pixel_bearing import PixelBearing, fov_assumption


def config():
    c=json.loads((ROOT/'configs/cam2-white-10mm-spatial-pending.json').read_text())
    c['camera'].update(matrix=[[1000.,0.,960.],[0.,1000.,540.],[0.,0.,1.]],distortion=[0.]*5)
    return c


class Bearings(unittest.TestCase):
    def test_principal_ray(self):
        r=PixelBearing(config()).estimate([960.,540.])
        self.assertTrue(r['estimate_available']);self.assertFalse(r['angle_calibrated_valid'])
        self.assertEqual(r['alpha_x_deg'],0.);self.assertEqual(r['alpha_offaxis_deg'],0.)

    def test_signed_and_total_angles(self):
        r=PixelBearing(config()).estimate([1460.,790.])
        self.assertAlmostEqual(r['alpha_x_deg'],math.degrees(math.atan(.5)),places=10)
        self.assertAlmostEqual(r['beta_y_deg'],math.degrees(math.atan(.25)),places=10)
        self.assertAlmostEqual(r['alpha_offaxis_deg'],math.degrees(math.atan(math.hypot(.5,.25))),places=10)
        self.assertGreater(r['alpha_offaxis_deg'],r['alpha_x_deg'])

    def test_left_sign_and_positive_offaxis(self):
        r=PixelBearing(config()).estimate([460.,540.])
        self.assertLess(r['alpha_x_deg'],0)
        self.assertAlmostEqual(r['alpha_offaxis_deg'],-r['alpha_x_deg'],places=10)

    def test_vertical_offset_does_not_change_horizontal_angle(self):
        a=PixelBearing(config()).estimate([960.,740.])
        self.assertEqual(a['alpha_x_deg'],0.)
        self.assertGreater(a['alpha_offaxis_deg'],0.)

    def test_calibrated_distortion_roundtrip(self):
        c=config();c['camera']['distortion']=[-.18,.02,.001,-.002,0.]
        pixel,_=cv2.projectPoints(np.array([[[.3,.12,1.]]]),np.zeros(3),np.zeros(3),np.array(c['camera']['matrix']),np.array(c['camera']['distortion']))
        r=PixelBearing(c).estimate(pixel.reshape(2))
        self.assertAlmostEqual(r['alpha_x_deg'],math.degrees(math.atan(.3)),places=9)

    def test_angles_do_not_need_installation_distance(self):
        c=config();c['qualification']['intrinsics_calibrated']=True;c['qualification']['center_projection_qualified']=True
        self.assertIsNone(c['rail']['pivot_camera_m'])
        self.assertTrue(PixelBearing(c).estimate([1000.,540.])['angle_calibrated_valid'])

    def test_synthetic_flag_blocks_measured_angle(self):
        c=config();c['synthetic_only']=True;c['qualification']={k:True for k in c['qualification']}
        self.assertFalse(PixelBearing(c).estimate([960.,540.])['angle_calibrated_valid'])

    def test_missing_center_and_intrinsics(self):
        solver=PixelBearing(config());solver.estimate([960.,540.])
        self.assertIsNone(solver.estimate(None)['alpha_x_deg'])
        c=config();c['camera']['matrix']=None
        self.assertEqual(PixelBearing(c).estimate([960.,540.])['reason'],'missing_camera_model')

    def test_invalid_pixel(self):
        for p in [[float('nan'),540.],[-1.,540.],[1920.,540.]]:
            self.assertFalse(PixelBearing(config()).estimate(p)['estimate_available'])

    def test_fov_conversion_and_false_calibration(self):
        c=fov_assumption(config(),90.)
        self.assertAlmostEqual(c['camera']['matrix'][0][0],960.)
        self.assertEqual(c['camera']['matrix'][0][0],c['camera']['matrix'][1][1])
        self.assertFalse(c['qualification']['intrinsics_calibrated'])
        self.assertEqual(c['camera']['distortion'],[0.]*5)
        for fov in [0.,180.,float('nan')]:
            with self.assertRaises(ValueError):fov_assumption(config(),fov)


if __name__=='__main__':unittest.main(verbosity=2)
