"""Known image geometry and independent scale reject a stable small pseudo-ring."""
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from scale_guided_boundary import make_provisional_model,refine_scale_guided
from test_support_boundary import fixture


def scale_model():
    return dict(normalized_diameter_median=[.9,.9],normalized_diameter_intervals=[[.88,.92],[.88,.92]],center_x_coverage=[80.,260.],real_scale_reference_qualified=False)


def frame():return dict(valid=True,top=dict(coefficients=[0.,80.]),bottom=dict(coefficients=[0.,180.]),x_coverage=[0,320])


class Guided(unittest.TestCase):
    def test_true_outer_boundary_with_strong_offcenter_internal_reflection(self):
        yy,xx=np.mgrid[:260,:320];truth=np.array([158.3,129.7]);outer=np.hypot(xx-truth[0],yy-truth[1]);inner=np.hypot(xx-truth[0]-4,yy-truth[1]+3)
        alpha=np.clip(45.5-outer,0,1);reflection=np.clip(36.5-inner,0,1)
        image=cv2.GaussianBlur((220*(1-alpha)+(145-120*reflection)*alpha).astype(np.float32),(0,0),.8).astype(np.uint8)
        fit,debug=refine_scale_guided(image,truth+[3.,-2.],frame(),scale_model())
        self.assertIsNotNone(fit,debug['reason']);self.assertLess(np.linalg.norm(np.asarray(fit['center'])-truth),.8)
        self.assertGreater(fit['candidates'][0]['support_ring_radius'],43.);self.assertFalse(fit['measurement_valid'])

    def test_stable_wrong_size_cannot_supply_a_measurement(self):
        image,truth=fixture(a=36.,b=36.,shadow=False)
        fit,debug=refine_scale_guided(image,truth,frame(),scale_model());self.assertIsNone(fit)

    def test_missing_width_is_not_silently_bypassed(self):
        image,truth=fixture(a=45.,b=45.,shadow=False)
        fit,debug=refine_scale_guided(image,truth,dict(valid=False),scale_model());self.assertIsNone(fit);self.assertEqual(debug['reason'],'trough_width_unavailable')

    def test_smaller_image_scale_requires_explicit_adaptation(self):
        image,truth=fixture(a=27.,b=27.,shadow=False)
        narrow=dict(valid=True,top=dict(coefficients=[0.,100.]),bottom=dict(coefficients=[0.,160.]),x_coverage=[0,320])
        fit,debug=refine_scale_guided(image,truth,narrow,scale_model())
        self.assertIsNone(fit);self.assertEqual(debug['reason'],'unsupported_scale_for_refiner')
        fit,debug=refine_scale_guided(image,truth,narrow,scale_model(),adaptive_radius=True)
        self.assertIsNotNone(fit,debug['reason'])
        self.assertLess(np.linalg.norm(np.asarray(fit['center'])-truth),.8)
        self.assertFalse(fit['measurement_valid'])
        wrong,_=fixture(a=21.,b=21.,shadow=False)
        fit,debug=refine_scale_guided(wrong,truth,narrow,scale_model(),adaptive_radius=True)
        self.assertIsNone(fit)

    def test_evaluation_roles_cannot_build_model(self):
        bad=dict(calibration_candidates=[dict(role='evaluation_review')]*3)
        with self.assertRaises(ValueError):make_provisional_model(bad)


if __name__=='__main__':unittest.main()
