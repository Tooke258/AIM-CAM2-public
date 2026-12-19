from pathlib import Path
import sys,unittest
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from white_glint import detect_white_glint,GlintConfig
from white_glint_mapping import fit,predict

class WhiteGlintTests(unittest.TestCase):
    def test_current_achromatic_spot_ignores_large_blue_reflection_and_white_background(self):
        im=np.full((160,220,3),245,np.uint8);cv2.circle(im,(110,80),38,(70,70,70),-1)
        cv2.ellipse(im,(95,80),(8,21),0,0,360,(250,210,155),-1);cv2.circle(im,(114,74),4,(253,252,251),-1)
        before=im.copy();coarse=dict(box=[72,42,148,118]);r=detect_white_glint(im,coarse)
        self.assertEqual(r['reason'],'current_white_glint');self.assertLess(np.linalg.norm(np.asarray(r['center'])-[114,74]),.1)
        np.testing.assert_array_equal(im,before);self.assertFalse(r['measurement_valid'])
        self.assertIsNone(detect_white_glint(np.full_like(im,70),coarse)['center'])

    def test_competing_white_components_remain_ambiguous(self):
        im=np.full((160,220,3),70,np.uint8)
        for p in [(103,75),(118,75)]:cv2.circle(im,p,3,(253,253,253),-1)
        r=detect_white_glint(im,dict(box=[72,42,148,118]));self.assertIsNone(r['center']);self.assertEqual(r['reason'],'ambiguous_white_components')

    def test_no_box_invalid_box_and_low_signal_never_reuse_a_center(self):
        im=np.full((160,220,3),70,np.uint8)
        for c in [None,dict(box=[1,2,3]),dict(box=[1,2,float('nan'),4]),dict(box=[20,20,10,30])]:self.assertIsNone(detect_white_glint(im,c)['center'])
        with self.assertRaises(ValueError):GlintConfig(threshold=240,minimum_peak=240)
        with self.assertRaises(ValueError):detect_white_glint(im[:,:,0],None)

    def test_mapping_has_separate_observable_input_and_rejects_unidentifiable_design(self):
        xy=np.array([[-.3,.02],[0.,.01],[.3,.0],[.5,-.01]])
        target=xy+np.array([.01,-.02])+.1*xy
        m=fit('radial_gain',xy,target)
        np.testing.assert_allclose(predict(m,xy[2]),target[2],atol=1e-12)
        with self.assertRaises(ValueError):fit('linear_x',np.ones((4,2)),np.ones((4,2)))
        with self.assertRaises(ValueError):predict(m,[float('nan'),0])

if __name__=='__main__':unittest.main()
