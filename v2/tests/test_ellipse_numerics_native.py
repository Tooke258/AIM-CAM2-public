import os
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from ellipse_numerics_native import NativeEllipseNumerics
from refine_support_ellipse import refine_support_ellipse,ellipse_residual
from test_support_boundary import fixture


@unittest.skipUnless(os.environ.get('AIM_ELLIPSE_NUMERICS_LIBRARY'),'Explicit numerical build not provided')
class NativeNumericsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.native=NativeEllipseNumerics(os.environ['AIM_ELLIPSE_NUMERICS_LIBRARY'])

    def test_residuals_near_geometric_thresholds_and_rotated_axes(self):
        rng=np.random.default_rng(137);points=rng.uniform(-60,60,(1000,2))
        for state in [[0.,0.,35.,44.,.7],[4.,-3.,42.,42.,1.1]]:
            state=np.array(state);np.testing.assert_allclose(self.native.residual(points,state),ellipse_residual(points,state),rtol=0,atol=2e-12)
        theta=np.arange(32)*(2*np.pi/32)
        for gate in [1.25,1.5]:
            for offset in [-1e-8,1e-8]:
                points=(42+gate+offset)*np.c_[np.cos(theta),np.sin(theta)];state=np.array([0.,0.,42.,42.,0.])
                np.testing.assert_array_equal(self.native.residual(points,state)<=gate,ellipse_residual(points,state)<=gate)

    def test_current_image_continuation_preserves_acceptance_and_center(self):
        for a,b in [(35.,40.),(40.,40.),(44.,36.)]:
            gray,truth=fixture(a=a,b=b,shadow=False)
            initial=dict(center=truth.tolist(),diameters=[2*a,2*b],angle_deg=0.)
            kwargs=dict(radius_range=(30,50),initial_ellipse=initial,continuation_only=True)
            old,reason=refine_support_ellipse(gray,truth,**kwargs);new,new_reason=refine_support_ellipse(gray,truth,numerics=self.native,**kwargs)
            self.assertEqual(reason,new_reason);self.assertEqual(old is None,new is None)
            if old:self.assertLess(np.linalg.norm(np.asarray(old['center'])-new['center']),1e-5)
        gray[:]=200
        old,reason=refine_support_ellipse(gray,truth,**kwargs);new,new_reason=refine_support_ellipse(gray,truth,numerics=self.native,**kwargs)
        self.assertIsNone(old);self.assertIsNone(new);self.assertEqual(reason,new_reason)

    def test_invalid_residual_shape_and_nonpositive_axes_are_rejected(self):
        with self.assertRaises(ValueError):self.native.residual(np.ones((3,3)),np.ones(5))
        with self.assertRaises(ValueError):self.native.residual(np.ones((3,2)),[0.,0.,0.,1.,0.])


if __name__=='__main__':unittest.main()
