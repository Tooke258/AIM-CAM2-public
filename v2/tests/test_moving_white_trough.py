from pathlib import Path
import sys,unittest
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from moving_white_trough import detect_moving_white_region
from white_trough_region import inside_region

class MovingTroughTests(unittest.TestCase):
    def test_off_center_rotated_and_smaller_trough_encloses_dark_ball(self):
        for center,size,angle in [((400,180),(500,60),15),((1300,800),(800,90),-17)]:
            im=np.full((1080,1920,3),70,np.uint8);box=cv2.boxPoints((center,size,angle)).round().astype(np.int32);cv2.fillConvexPoly(im,box,(230,230,230));cv2.circle(im,center,18,(30,30,30),-1)
            r=detect_moving_white_region(im);self.assertTrue(r['valid']);self.assertTrue(inside_region(center,r));self.assertFalse(inside_region([1800,50],r))
    def test_two_similar_white_troughs_remain_ambiguous(self):
        im=np.full((1080,1920,3),60,np.uint8);im[200:260,250:1000]=230;im[600:660,700:1450]=230
        r=detect_moving_white_region(im);self.assertFalse(r['valid']);self.assertEqual(r['reason'],'ambiguous_moving_white_troughs')
    def test_no_trough_is_explicit(self):
        self.assertFalse(detect_moving_white_region(np.zeros((1080,1920,3),np.uint8))['valid'])
    def test_colored_bright_table_edge_does_not_beat_white_trough(self):
        im=np.full((1080,1920,3),60,np.uint8);im[600:680,100:1800]=[165,200,230];im[200:260,450:1100]=235
        r=detect_moving_white_region(im);self.assertTrue(r['valid']);self.assertTrue(inside_region([700,230],r));self.assertFalse(inside_region([700,640],r))
    def test_hollow_white_frame_is_not_treated_as_filled_strip(self):
        im=np.full((1080,1920,3),60,np.uint8);cv2.rectangle(im,(100,500),(1800,800),(230,230,230),4)
        self.assertFalse(detect_moving_white_region(im)['valid'])

if __name__=='__main__':unittest.main()
