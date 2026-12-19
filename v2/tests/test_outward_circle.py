from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from refine_support_circle import refine_support_circle
from refine_support_ellipse import refine_support_ellipse
from scale_guided_boundary import refine_scale_guided
from test_support_boundary import fixture
from test_scale_guided_boundary import frame, scale_model


class Outward(unittest.TestCase):
    def test_opposite_polarity_ring_is_not_circle_support(self):
        image, truth = fixture(a=45., b=45., shadow=False, glints=False)
        bright = 255-image
        old, _ = refine_support_circle(bright, truth, support_ring_radius=45., angular_policy='balanced')
        signed, _ = refine_support_circle(bright, truth, support_ring_radius=45., angular_policy='balanced', gradient_policy='outward')
        self.assertIsNotNone(old)
        self.assertIsNone(signed)

    def test_dark_circle_still_has_subpixel_center(self):
        image, truth = fixture(a=45., b=45., shadow=False)
        fit, debug = refine_scale_guided(image, truth+[2., -1.], frame(), scale_model(), circle_gradient='outward')
        self.assertIsNotNone(fit, debug['reason'])
        self.assertLess(np.linalg.norm(np.asarray(fit['center'])-truth), .8)
        self.assertFalse(fit['measurement_valid'])

    def test_missing_and_wrong_scale_do_not_become_observations(self):
        for image in [np.full((260, 320), 220, np.uint8), fixture(a=36., b=36., shadow=False)[0]]:
            fit, _ = refine_scale_guided(image, [158.3, 129.7], frame(), scale_model(), circle_gradient='outward')
            self.assertIsNone(fit)

    def test_continuation_does_not_run_discarded_contour_search(self):
        image, truth = fixture()
        initial = dict(center=truth.tolist(), diameters=[90., 82.], angle_deg=np.degrees(.2))
        with patch('refine_support_ellipse.cv2.Canny', side_effect=AssertionError('unused contour search')), \
             patch('refine_support_ellipse.cv2.findContours', side_effect=AssertionError('unused contour search')):
            fit, reason = refine_support_ellipse(image, truth, initial_ellipse=initial, continuation_only=True)
        self.assertIsNotNone(fit, reason)
        self.assertLess(np.linalg.norm(np.asarray(fit['center'])-truth), .8)

    def test_unknown_gradient_policy_is_rejected(self):
        image, truth = fixture()
        with self.assertRaises(ValueError):
            refine_scale_guided(image, truth, frame(), scale_model(), circle_gradient='typo')

    def test_fixed_seed_grid_does_not_quantize_or_freeze_fitted_motion(self):
        image,truth=fixture(a=45.,b=45.,shadow=False)
        centers=[]
        for shift in [0.,.2,.4,.6,.8,1.]:
            moved=cv2.warpAffine(image,np.array([[1.,0.,shift],[0.,1.,0.]]),(320,260),borderValue=220)
            fit,debug=refine_scale_guided(moved,truth+[shift,0.],frame(),scale_model(),seed_policy='image_lattice')
            self.assertIsNotNone(fit,debug['reason']);centers.append(fit['center'])
            self.assertLess(np.linalg.norm(np.asarray(fit['center'])-truth-[shift,0.]),.8)
        self.assertGreater(centers[-1][0]-centers[0][0],.8)
        self.assertTrue(any(abs(c[0]/4-round(c[0]/4))>.01 for c in centers))

    def test_lattice_wrong_scale_and_empty_image_remain_missing(self):
        for image in [np.full((260,320),220,np.uint8),fixture(a=36.,b=36.,shadow=False)[0]]:
            fit,_=refine_scale_guided(image,[158.3,129.7],frame(),scale_model(),seed_policy='image_lattice')
            self.assertIsNone(fit)

    def test_unknown_seed_policy_is_rejected(self):
        image,truth=fixture()
        with self.assertRaises(ValueError):refine_scale_guided(image,truth,frame(),scale_model(),seed_policy='typo')


if __name__ == '__main__':
    unittest.main()
