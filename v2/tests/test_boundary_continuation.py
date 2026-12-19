from pathlib import Path
import sys
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from boundary_continuation import BoundaryContinuation
from test_scale_guided_boundary import frame,scale_model


def image(center=(158.3,129.7),radius=45.):
    yy,xx=np.mgrid[:260,:320]
    alpha=np.clip(radius+.5-np.hypot(xx-center[0],yy-center[1]),0,1)
    return cv2.GaussianBlur((220-160*alpha).astype(np.float32),(0,0),.8).astype(np.uint8)


class ContinuationTests(unittest.TestCase):
    def tracker(self):
        tracker=BoundaryContinuation()
        fit=dict(center=[158.3,129.7],ellipse=dict(center=[158.3,129.7],diameters=[90.,90.],angle_deg=0.))
        tracker.remember(0.,fit,dict(center=[158.,130.]),frame())
        return tracker

    def test_translation_needs_current_image_edges(self):
        fit,detail=self.tracker().recover(image((161.3,127.7)),.033,dict(center=[161.,128.]),frame(),scale_model())
        self.assertIsNotNone(fit,detail)
        self.assertLess(np.linalg.norm(np.asarray(fit['center'])-[161.3,127.7]),.8)
        self.assertFalse(fit['prediction_used']);self.assertFalse(fit['measurement_valid'])

    def test_prior_shape_cannot_create_an_observation_in_empty_image(self):
        fit,_=self.tracker().recover(np.full((260,320),220,np.uint8),.033,dict(center=[158.,130.]),frame(),scale_model())
        self.assertIsNone(fit)

    def test_wrong_sized_internal_ring_is_not_recovered(self):
        fit,_=self.tracker().recover(image(radius=36),.033,dict(center=[158.,130.]),frame(),scale_model())
        self.assertIsNone(fit)

    def test_stale_shape_and_missing_independent_reference_are_rejected(self):
        fit,detail=self.tracker().recover(image(),.201,dict(center=[158.,130.]),frame(),scale_model())
        self.assertIsNone(fit);self.assertEqual(detail['reason'],'no_recent_supported_shape')
        fit,detail=self.tracker().recover(image(),.033,dict(center=[158.,130.]),dict(valid=False),scale_model())
        self.assertIsNone(fit);self.assertEqual(detail['reason'],'trough_width_unavailable')


if __name__=='__main__':unittest.main()
