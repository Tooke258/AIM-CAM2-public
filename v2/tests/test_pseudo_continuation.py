from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from pseudo_boundary_continuation import PseudoBoundaryContinuation
from test_profile_boundary_continuation import image
from test_scale_guided_boundary import frame


class PseudoContinuationTests(unittest.TestCase):
    envelope=dict(normalized_diameter_intervals=[[.68,.72],[.68,.72]],radius_range_px=[30,45])

    def tracker(self,method):
        t=PseudoBoundaryContinuation(method)
        fit=dict(center=[158.3,129.7],ellipse=dict(center=[158.3,129.7],diameters=[70.,70.],angle_deg=0.),geometry_family='internal_reflection')
        t.remember(0.,image(radius=35),fit,dict(center=[158.,130.]),frame())
        return t

    def test_both_methods_need_current_pixels_and_correct_coarse_motion_bias(self):
        for method in ['gradient','profile']:
            tracker=self.tracker(method)
            fit,detail=tracker.recover(.033,image((161.3,127.7),radius=35),dict(center=[162.,128.]),frame(),self.envelope)
            self.assertIsNotNone(fit,(method,detail))
            self.assertLess(np.linalg.norm(np.asarray(fit['center'])-[161.3,127.7]),.6)
            self.assertEqual(fit['geometry_family'],'internal_reflection');self.assertFalse(fit['prediction_used'])
            missing,_=tracker.recover(.066,np.full((260,320),220,np.uint8),dict(center=[162.,128.]),frame(),self.envelope)
            self.assertIsNone(missing)

    def test_fast_outputs_do_not_extend_anchor_age_and_missing_scale_rejects(self):
        for method in ['gradient','profile']:
            tracker=self.tracker(method)
            fit,_=tracker.recover(.1,image(radius=35),dict(center=[158.,130.]),frame(),self.envelope);self.assertIsNotNone(fit)
            fit,detail=tracker.recover(.201,image(radius=35),dict(center=[158.,130.]),frame(),self.envelope)
            self.assertIsNone(fit);self.assertEqual(detail['reason'],'no_recent_pseudo_anchor')
            fit,_=tracker.recover(.1,image(radius=35),dict(center=[158.,130.]),dict(valid=False),self.envelope);self.assertIsNone(fit)

    def test_outer_boundary_cannot_initialize_pseudo_identity(self):
        with self.assertRaises(ValueError):PseudoBoundaryContinuation().remember(0.,image(),dict(geometry_family='circle'),{},frame())


if __name__=='__main__':unittest.main()
