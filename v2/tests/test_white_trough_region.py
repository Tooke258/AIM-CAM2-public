from pathlib import Path
import sys,unittest
import numpy as np,cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from white_trough_region import detect_region,inside_region,macro_dark_roi

class WhiteRegionTests(unittest.TestCase):
    def test_center_horizontal_trough_excludes_tall_keyboard_and_touching_ruler(self):
        im=np.full((1080,1920,3),40,np.uint8);im[450:620,400:1650]=220;im[:,0:250]=230;im[200:900,1640:1730]=225
        cv2.circle(im,(1400,530),40,(50,50,50),-1);r=detect_region(im)
        self.assertTrue(r['valid']);self.assertTrue(inside_region([1400,530],r));self.assertFalse(inside_region([130,770],r))
    def test_large_zoomed_trough_remains_visible_with_dark_ball(self):
        im=np.full((1080,1920,3),40,np.uint8);im[280:1000,:]=220;cv2.ellipse(im,(1040,630),(250,190),0,0,360,(60,60,60),-1)
        r=detect_region(im);self.assertTrue(r['valid']);self.assertTrue(inside_region([1040,630],r))
        d=macro_dark_roi(im,r);self.assertIsNotNone(d);self.assertEqual(d['setting'],'diagnostic_macro_dark_roi');self.assertIsNone(d['confidence'])
    def test_missing_white_region_is_explicit(self):
        r=detect_region(np.zeros((1080,1920,3),np.uint8));self.assertFalse(r['valid']);self.assertFalse(inside_region([960,540],r))

if __name__=='__main__':unittest.main()
