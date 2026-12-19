from pathlib import Path
import sys
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from profile_boundary_continuation import ProfileBoundaryContinuation
from test_scale_guided_boundary import frame,scale_model


def image(center=(158.3,129.7),radius=45.,blur=.8):
    yy,xx=np.mgrid[:260,:320];r=np.hypot(xx-center[0],yy-center[1])
    alpha=np.clip(radius+.5-r,0,1)
    return cv2.GaussianBlur((220-150*alpha).astype(np.float32),(0,0),blur).astype(np.uint8)


class ProfileContinuationTests(unittest.TestCase):
    def tracker(self):
        tracker=ProfileBoundaryContinuation();fit=dict(center=[158.3,129.7],ellipse=dict(center=[158.3,129.7],diameters=[90.,90.],angle_deg=0.))
        tracker.remember(0.,image(),fit,dict(center=[158.,130.]),frame());return tracker

    def test_current_profile_corrects_a_biased_coarse_displacement(self):
        fit,detail=self.tracker().recover(.033,image((161.3,127.7)),dict(center=[162.,128.]),frame(),scale_model())
        self.assertIsNotNone(fit,detail)
        self.assertLess(np.linalg.norm(np.asarray(fit['center'])-[161.3,127.7]),.4)
        self.assertFalse(fit['prediction_used']);self.assertFalse(fit['measurement_valid'])

    def test_blurred_current_edge_still_requires_a_unique_profile_match(self):
        fit,detail=self.tracker().recover(.033,image((161.3,127.7),blur=1.8),dict(center=[162.,128.]),frame(),scale_model())
        self.assertIsNotNone(fit,detail)
        self.assertLess(np.linalg.norm(np.asarray(fit['center'])-[161.3,127.7]),.6)

    def test_disappearance_polarity_reversal_and_wrong_radius_are_rejected(self):
        for current in [np.full((260,320),220,np.uint8),255-image(),image(radius=36.)]:
            fit,_=self.tracker().recover(.033,current,dict(center=[158.,130.]),frame(),scale_model())
            self.assertIsNone(fit)

    def test_stale_template_and_missing_scale_cannot_be_a_measurement(self):
        fit,detail=self.tracker().recover(.201,image(),dict(center=[158.,130.]),frame(),scale_model())
        self.assertIsNone(fit);self.assertEqual(detail['reason'],'no_recent_profile_template')
        fit,detail=self.tracker().recover(.033,image(),dict(center=[158.,130.]),dict(valid=False),scale_model())
        self.assertIsNone(fit);self.assertEqual(detail['reason'],'trough_width_unavailable')

    def test_recovery_does_not_refresh_the_trusted_template(self):
        tracker=self.tracker();fit,_=tracker.recover(.1,image(),dict(center=[158.,130.]),frame(),scale_model())
        self.assertIsNotNone(fit)
        fit,_=tracker.recover(.201,image(),dict(center=[158.,130.]),frame(),scale_model())
        self.assertIsNone(fit)


if __name__=='__main__':unittest.main()
