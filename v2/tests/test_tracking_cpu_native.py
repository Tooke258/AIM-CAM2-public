import os
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from tracking_cpu_native import NativeTrackingCircle
from refine_support_circle import refine_support_circle
from scale_guided_boundary import refine_scale_guided
from test_support_boundary import fixture
from test_scale_guided_boundary import frame,scale_model


@unittest.skipUnless(os.environ.get('AIM_TRACKING_CPU_LIBRARY'),'Explicit native build not provided')
class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native=NativeTrackingCircle(os.environ['AIM_TRACKING_CPU_LIBRARY'],
            os.environ.get('AIM_TRACKING_CPU_DLL_DIRS','').split(os.pathsep) if os.environ.get('AIM_TRACKING_CPU_DLL_DIRS') else [])

    def test_supported_circle_preserves_center_and_policy(self):
        image,truth=fixture(a=45.,b=45.,shadow=False)
        for policy in ['sectors','balanced']:
            old,reason=refine_support_circle(image,truth,support_ring_radius=45.,angular_policy=policy)
            new,new_reason=self.native(image,truth,support_ring_radius=45.,angular_policy=policy)
            self.assertEqual(reason,new_reason)
            tolerance=1e-5 if cv2.__version__.split('.')[0]=='5' else .05
            self.assertLess(np.linalg.norm(np.asarray(old['center'])-new['center']),tolerance)
            self.assertLess(np.linalg.norm(np.asarray(new['center'])-truth),.8)
            self.assertEqual(new['radius_status'],'unresolved')

    def test_hough_initialization_is_supported(self):
        image,truth=fixture(a=45.,b=45.,shadow=False)
        result,reason=self.native(image,truth)
        self.assertIsNotNone(result,reason)
        self.assertLess(np.linalg.norm(np.asarray(result['center'])-truth),.8)

    def test_gray_input_is_readonly_and_row_stride_is_preserved(self):
        image,truth=fixture(a=45.,b=45.,shadow=False)
        padded=np.full((260,360),220,np.uint8);padded[:,:320]=image
        roi=padded[:,:320];before=padded.copy();roi.flags.writeable=False
        old,_=self.native(image,truth,support_ring_radius=45.)
        result,_=self.native(roi,truth,support_ring_radius=45.)
        np.testing.assert_allclose(old['center'],result['center'],atol=1e-10)
        np.testing.assert_array_equal(before,padded)

    def test_missing_frame_never_reuses_a_previous_center(self):
        image,truth=fixture(a=45.,b=45.)
        self.native(image,truth,support_ring_radius=45.)
        result,_=self.native(np.full_like(image,220),truth,support_ring_radius=45.)
        self.assertIsNone(result)

    def test_signed_mode_rejects_opposite_polarity(self):
        image,truth=fixture(a=45.,b=45.,shadow=False,glints=False)
        result,_=self.native(255-image,truth,support_ring_radius=45.,angular_policy='balanced',gradient_policy='outward')
        self.assertIsNone(result)

    def test_scale_guided_positive_and_wrong_radius(self):
        for radius,expected in [(45.,True),(36.,False)]:
            image,truth=fixture(a=radius,b=radius,shadow=False)
            result,_=refine_scale_guided(image,truth,frame(),scale_model(),circle_refiner=self.native)
            self.assertEqual(result is not None,expected)
            if result:self.assertFalse(result['measurement_valid'])

    def test_invalid_arguments_raise_instead_of_silent_python_fallback(self):
        image,truth=fixture()
        for options in [dict(angles=64),dict(support_ring_radius=float('nan')),dict(gradient_policy='typo')]:
            with self.assertRaises(ValueError):self.native(image,truth,**options)
        with self.assertRaises(ValueError):self.native(image.astype(np.float32),truth)
        with self.assertRaises(ValueError):self.native(image,[1e300,130.])

    def test_optional_strength_gate_preserves_legacy_default_and_rejects_blank(self):
        folders=os.environ.get('AIM_TRACKING_CPU_DLL_DIRS','').split(os.pathsep)
        if not hasattr(self.native.lib,'aim_tracking_circle_strength'):
            with self.assertRaises(RuntimeError):NativeTrackingCircle(os.environ['AIM_TRACKING_CPU_LIBRARY'],folders,minimum_strength=28)
            return
        explicit=NativeTrackingCircle(os.environ['AIM_TRACKING_CPU_LIBRARY'],folders,minimum_strength=28)
        loose=NativeTrackingCircle(os.environ['AIM_TRACKING_CPU_LIBRARY'],folders,minimum_strength=18)
        gray,truth=fixture(a=45.,b=45.,shadow=False)
        legacy,reason=self.native(gray,truth,support_ring_radius=45.,angular_policy='balanced')
        altered,other=explicit(gray,truth,support_ring_radius=45.,angular_policy='balanced')
        self.assertEqual(reason,other);self.assertEqual(legacy['center'],altered['center']);self.assertEqual(legacy['candidates'],altered['candidates'])
        empty,_=loose(np.full_like(gray,220),truth,support_ring_radius=45.,angular_policy='balanced');self.assertIsNone(empty)
        for strength in [0,float('nan'),-1]:
            with self.assertRaises(ValueError):NativeTrackingCircle(os.environ['AIM_TRACKING_CPU_LIBRARY'],folders,minimum_strength=strength)

    def test_optional_sampling_profiles_preserve_default_and_reject_negatives(self):
        folders=os.environ.get('AIM_TRACKING_CPU_DLL_DIRS','').split(os.pathsep)
        if not hasattr(self.native.lib,'aim_tracking_circle_profile'):
            with self.assertRaises(RuntimeError):NativeTrackingCircle(os.environ['AIM_TRACKING_CPU_LIBRARY'],folders,sampling_profile=(1,1,6))
            return
        image,truth=fixture(a=45.,b=45.,shadow=False)
        explicit=NativeTrackingCircle(os.environ['AIM_TRACKING_CPU_LIBRARY'],folders,sampling_profile=(1,1,6))
        legacy,reason=self.native(image,truth,support_ring_radius=45.,angular_policy='balanced')
        equivalent,other=explicit(image,truth,support_ring_radius=45.,angular_policy='balanced')
        self.assertEqual(reason,other);self.assertEqual(legacy['center'],equivalent['center']);self.assertEqual(legacy['candidates'],equivalent['candidates'])
        for options in [(2,1,4),(2,2,3),(4,2,3)]:
            backend=NativeTrackingCircle(os.environ['AIM_TRACKING_CPU_LIBRARY'],folders,sampling_profile=options)
            fitted,_=backend(image,truth,support_ring_radius=45.,angular_policy='balanced');self.assertIsNotNone(fitted)
            self.assertLess(np.linalg.norm(np.asarray(fitted['center'])-truth),.8)
            missing,_=backend(np.full_like(image,220),truth,support_ring_radius=45.,angular_policy='balanced');self.assertIsNone(missing)
            bright,_=backend(255-image,truth,support_ring_radius=45.,angular_policy='balanced',gradient_policy='outward');self.assertIsNone(bright)
        if hasattr(self.native.lib,'aim_tracking_circle_profile_v2'):
            fixed=NativeTrackingCircle(os.environ['AIM_TRACKING_CPU_LIBRARY'],folders,coordinate_sampling='fixed32')
            fit,_=fixed(image,truth,support_ring_radius=45.,angular_policy='balanced');self.assertIsNotNone(fit)
            self.assertLess(np.linalg.norm(np.asarray(fit['center'])-truth),.8)
            missing,_=fixed(np.full_like(image,220),truth,support_ring_radius=45.,angular_policy='balanced');self.assertIsNone(missing)
        for options in [(3,1,4),(2,3,3),(2,1,0),(2.,1,4)]:
            with self.assertRaises(ValueError):NativeTrackingCircle(os.environ['AIM_TRACKING_CPU_LIBRARY'],folders,sampling_profile=options)


if __name__=='__main__':unittest.main()
