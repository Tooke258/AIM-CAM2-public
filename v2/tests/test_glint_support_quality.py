from pathlib import Path
import sys,unittest
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from white_glint import GlintConfig,detect_white_glint
from glint_support_quality import glint_support_quality

class SupportQualityTests(unittest.TestCase):
    def test_interior_core_is_unchanged_and_has_no_boundary_warning(self):
        im=np.full((120,120,3),70,np.uint8);cv2.circle(im,(60,60),4,(255,255,255),-1);c=dict(box=[20,20,100,100]);cfg=GlintConfig(threshold=240,minimum_peak=245,close_kernel=1)
        r=detect_white_glint(im,c,cfg);before=list(r['center']);q=glint_support_quality(im,c,r,cfg)
        self.assertTrue(q['available']);self.assertEqual(q['warnings'],[]);self.assertEqual(r['center'],before)
    def test_boundary_cut_core_gets_warning_without_invented_correction(self):
        im=np.full((120,120,3),70,np.uint8);cv2.circle(im,(93,60),8,(255,255,255),-1);c=dict(box=[20,20,100,100]);cfg=GlintConfig(threshold=240,minimum_peak=245,close_kernel=1)
        r=detect_white_glint(im,c,cfg);self.assertIsNotNone(r['center']);q=glint_support_quality(im,c,r,cfg)
        self.assertIn('support_boundary_contact',q['warnings']);self.assertGreater(q['support_boundary_pixels'],0)
    def test_no_observation_has_no_quality_measurement(self):
        cfg=GlintConfig();im=np.zeros((80,80,3),np.uint8);r=detect_white_glint(im,None,cfg)
        self.assertFalse(glint_support_quality(im,None,r,cfg)['available'])
    def test_oversized_domain_is_reported_when_small_secondary_is_selected(self):
        im=np.full((120,120,3),70,np.uint8);cv2.circle(im,(54,60),18,(255,255,255),-1);cv2.circle(im,(88,60),2,(255,255,255),-1)
        c=dict(box=[20,20,100,100]);cfg=GlintConfig(threshold=240,minimum_peak=245,close_kernel=1);r=detect_white_glint(im,c,cfg)
        self.assertIsNotNone(r['center']);q=glint_support_quality(im,c,r,cfg);self.assertIn('oversized_bright_component_in_roi',q['warnings'])

if __name__=='__main__':unittest.main()
