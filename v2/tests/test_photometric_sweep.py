"""Safety properties of the offline capture/hold experiment, no hardware."""
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from direct_white_glint import DirectGlintConfig, detect_white_plane
from glint_priority_tracker import GlintPriorityConfig, GlintPriorityTracker
from sweep_glint_photometry import LocalPhotometricHold


class PhotometricHoldTests(unittest.TestCase):
    def setUp(self):
        self.corridor=[0,0,200,80]
        def detector(white,rect,config):
            x0,y0,x1,y1=rect
            return detect_white_plane(white[y0:y1,x0:x1],config,(x0,y0))
        self.hold=LocalPhotometricHold(detector,self.corridor,4.)
        self.strict=DirectGlintConfig(maximum_area=256,minimum_mean_excess=7.)
        self.tracker=GlintPriorityTracker(self.corridor,self.strict,GlintPriorityConfig(),detector=self.hold)
        self.hold.tracker=self.tracker

    def image(self,weak=False,empty=False):
        a=np.full((80,200),80,np.uint8)
        if not empty:
            cv2.circle(a,(100,40),3,244 if weak else 255,-1)
            a[40,100]=255
        return a

    def step(self,f,pts,**kwargs):
        self.hold.read_ns=pts
        return self.tracker.step(self.image(**kwargs),f,pts)

    def locked(self):
        for f in range(3):self.step(f,f*33_333_333)
        self.assertTrue(self.tracker.locked)

    def test_weak_component_cannot_cold_acquire(self):
        self.assertIsNone(self.step(0,0,weak=True)['raw_glint_center'])

    def test_recent_lock_can_use_current_weak_component(self):
        self.locked()
        r=self.step(3,100_000_000,weak=True)
        self.assertEqual(r['stage'],'LOCAL')
        self.assertEqual(r['raw_glint_center'],[100.,40.])
        self.assertFalse(r['prediction_used'])

    def test_recent_lock_does_not_relax_corridor(self):
        self.locked();self.hold.read_ns=100_000_000
        r=self.hold(self.image(weak=True),self.corridor,self.strict)
        self.assertIsNone(r['center'])

    def test_expired_lock_cannot_use_weak_component(self):
        self.locked()
        self.assertIsNone(self.step(3,400_000_000,weak=True)['raw_glint_center'])

    def test_missing_image_never_emits_history_as_measurement(self):
        self.locked()
        self.assertIsNone(self.step(3,100_000_000,empty=True)['raw_glint_center'])


if __name__=='__main__':unittest.main()
