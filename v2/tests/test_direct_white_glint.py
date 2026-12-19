from pathlib import Path
import sys,unittest
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from direct_white_glint import DirectGlintConfig,detect_direct_glint


class DirectWhiteGlintTests(unittest.TestCase):
    def image(self):return np.full((100,300,3),70,np.uint8)
    def test_rectangular_ends_and_subpixel_weighted_center(self):
        for x in [4,295]:
            im=self.image();im[40:43,x:x+2]=255;im[40:43,x+2]=250
            result=detect_direct_glint(im)
            np.testing.assert_allclose(result['center'],[x+(16+22)/43,41],atol=1e-10)
            self.assertFalse(result['ball_identity_qualified'])
            self.assertFalse(result['measurement_valid'])
            self.assertFalse(result['prediction_used'])
    def test_two_equal_lights_remain_explicitly_ambiguous(self):
        im=self.image()
        for x in [80,160]:cv2.circle(im,(x,50),3,(255,255,255),-1)
        r=detect_direct_glint(im)
        self.assertIsNone(r['center']);self.assertEqual(r['reason'],'ambiguous_direct_white_components')
        self.assertEqual(len(r['candidates']),2)
    def test_foreign_dominant_light_is_not_implicitly_a_ball(self):
        im=self.image();cv2.circle(im,(100,50),4,(255,255,255),-1)
        r=detect_direct_glint(im)
        self.assertIsNotNone(r['center']);self.assertFalse(r['ball_identity_qualified'])
    def test_blank_noise_colored_patch_giant_white_region_and_border(self):
        for mode in range(5):
            im=self.image()
            if mode==1:im[50,100]=255
            if mode==2:im[40:50,100:110]=(255,255,0)
            if mode==3:im[10:90,30:250]=255
            if mode==4:im[40:50,0:5]=255
            self.assertIsNone(detect_direct_glint(im)['center'],mode)
    def test_roi_offset_and_image_are_preserved(self):
        im=self.image();cv2.circle(im,(180,50),3,(255,255,255),-1);before=im.copy()
        r=detect_direct_glint(im,[150,20,210,80])
        self.assertEqual(r['center'],[180.,50.]);np.testing.assert_array_equal(im,before)
        self.assertIsNone(detect_direct_glint(im,[20,20,100,80])['center'])
    def test_elongation_can_reject_a_visible_blurred_highlight(self):
        im=self.image();im[50,80:120]=255
        self.assertIsNone(detect_direct_glint(im)['center'])
        self.assertIsNotNone(detect_direct_glint(im,config=DirectGlintConfig(maximum_axis_ratio=30))['center'])
    def test_invalid_bounds_and_config(self):
        for rect in [[-1,0,300,100],[0,0,301,100],[0,0,0,100],[0.,0,300,100]]:
            with self.assertRaises(ValueError):detect_direct_glint(self.image(),rect)
        with self.assertRaises(ValueError):DirectGlintConfig(minimum_area=4,maximum_area=3)

if __name__=='__main__':unittest.main()
