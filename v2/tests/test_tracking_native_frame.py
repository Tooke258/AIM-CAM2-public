import os
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from tracking_cpu_native import NativeTrackingFrame
from scale_guided_boundary import refine_scale_guided
from test_support_boundary import fixture
from test_scale_guided_boundary import frame,scale_model


@unittest.skipUnless(os.environ.get('AIM_TRACKING_CPU_LIBRARY'),'Explicit native build not provided')
class Frame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native=NativeTrackingFrame(os.environ['AIM_TRACKING_CPU_LIBRARY'],
            os.environ.get('AIM_TRACKING_CPU_DLL_DIRS','').split(os.pathsep) if os.environ.get('AIM_TRACKING_CPU_DLL_DIRS') else [])

    def test_known_circle_and_empty_frame(self):
        image,truth=fixture(a=45.,b=45.,shadow=False)
        old,_=refine_scale_guided(image,truth,frame(),scale_model())
        result,diagnostic=self.native(image,truth,frame(),scale_model())
        self.assertLess(np.linalg.norm(np.asarray(old['center'])-result['center']),.01)
        self.assertFalse(result['measurement_valid']);self.assertEqual(diagnostic['native_circle_attempts'],25)
        missing,diagnostic=self.native(np.full_like(image,220),truth,frame(),scale_model())
        self.assertIsNone(missing);self.assertEqual(diagnostic['native_ellipse_attempts'],25)

    def test_ellipse_branch_retains_all_gates(self):
        image,truth=fixture(a=47.,b=43.,shadow=False)
        model=scale_model();model['normalized_diameter_intervals']=[[.84,.88],[.92,.96]]
        old,diag=refine_scale_guided(image,truth,frame(),model)
        result,newdiag=self.native(image,truth,frame(),model)
        self.assertEqual(diag['reason'],newdiag['reason'])
        self.assertIsNotNone(old);self.assertEqual(old['geometry_family'],'ellipse')
        self.assertIsNotNone(result);self.assertEqual(result['geometry_family'],'ellipse')
        self.assertLess(np.linalg.norm(np.asarray(old['center'])-result['center']),.1)

    def test_wrong_radius_and_unsupported_coverage_rejected(self):
        image,truth=fixture(a=36.,b=36.,shadow=False)
        result,_=self.native(image,truth,frame(),scale_model());self.assertIsNone(result)
        image,truth=fixture(a=45.,b=45.,shadow=False)
        ref=frame();ref['x_support_intervals']=[[0,50],[270,320]]
        result,diag=self.native(image,truth,ref,scale_model())
        self.assertIsNone(result);self.assertEqual(diag['reason'],'trough_width_unavailable')

    def test_scale_adaptation_is_explicit(self):
        image,truth=fixture(a=27.,b=27.,shadow=False)
        ref=dict(valid=True,top=dict(coefficients=[0.,100.]),bottom=dict(coefficients=[0.,160.]),x_coverage=[0,320])
        result,diag=self.native(image,truth,ref,scale_model());self.assertIsNone(result)
        self.assertEqual(diag['reason'],'unsupported_scale_for_refiner')
        result,diag=self.native(image,truth,ref,scale_model(),adaptive_radius=True)
        self.assertIsNotNone(result,diag['reason']);self.assertLess(np.linalg.norm(np.asarray(result['center'])-truth),.8)

    def test_lattice_and_signed_policies_use_current_pixels(self):
        image,truth=fixture(a=45.,b=45.,shadow=False)
        first,_=self.native(image,truth,frame(),scale_model(),seed_policy='image_lattice',circle_gradient='outward')
        self.assertIsNotNone(first)
        moved=cv2.warpAffine(image,np.array([[1.,0.,1.],[0.,1.,0.]]),(320,260),borderValue=220)
        second,_=self.native(moved,truth+[1,0],frame(),scale_model(),seed_policy='image_lattice',circle_gradient='outward')
        self.assertIsNotNone(second);self.assertGreater(second['center'][0]-first['center'][0],.8)

    def test_invalid_reference_and_models_fail_explicitly(self):
        image,truth=fixture()
        result,diag=self.native(image,truth,dict(valid=False),scale_model())
        self.assertIsNone(result);self.assertEqual(diag['reason'],'trough_width_unavailable')
        bad=scale_model();bad['normalized_diameter_median']=[float('nan'),.9]
        with self.assertRaises(ValueError):self.native(image,truth,frame(),bad)
        with self.assertRaises(ValueError):self.native(image,truth,frame(),scale_model(),seed_policy='typo')
        huge=scale_model();huge['normalized_diameter_intervals']=[[1e300,1e300],[1e300,1e300]]
        with self.assertRaises(RuntimeError):self.native(image,truth,frame(),huge,adaptive_radius=True)


if __name__=='__main__':unittest.main()
