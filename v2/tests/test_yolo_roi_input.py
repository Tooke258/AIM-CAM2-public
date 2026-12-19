from pathlib import Path
import sys,unittest
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from yolo_roi_input import make_tile,restore_box

class ROIInputTests(unittest.TestCase):
    def test_crop_center_restores_to_full_frame_not_tile_coordinates(self):
        im=np.zeros((1080,1920,3),np.uint8);im[440:700,400:1700]=[10,20,30]
        tile,t=make_tile(im,[400,440,1300,260]);self.assertEqual(t['pad'],[0,128])
        np.testing.assert_array_equal(tile[160,160],[10,20,30]);np.testing.assert_array_equal(tile[0,0],[114]*3)
        np.testing.assert_allclose(restore_box([144,144,176,176],t),[985,505,1115,635])
    def test_matches_previous_nominal_scale_and_padding_for_full_and_band(self):
        rng=np.random.default_rng(4);im=rng.integers(0,256,(1080,1920,3),dtype=np.uint8)
        for x,y,w,h in [(0,0,1920,1080),(0,200,1920,880)]:
            s=320/max(w,h);rw,rh=round(w*s),round(h*s);px,py=(320-rw)//2,(320-rh)//2
            old=np.full((320,320,3),114,np.uint8);old[py:py+rh,px:px+rw]=cv2.resize(im[y:y+h,x:x+w],(rw,rh))
            tile,t=make_tile(im,[x,y,w,h]);np.testing.assert_array_equal(tile,old)
            b=np.array([10,110,60,160],float);expected=b.copy();expected[[0,2]]=(b[[0,2]]-px)/s+x;expected[[1,3]]=(b[[1,3]]-py)/s+y
            np.testing.assert_array_equal(restore_box(b,t),expected)
    def test_invalid_capture_window_is_rejected(self):
        im=np.zeros((100,100,3),np.uint8)
        for roi in [(-1,0,20,20),(0,0,0,20),(90,0,20,20)]:
            with self.assertRaises(ValueError):make_tile(im,roi)

if __name__=='__main__':unittest.main()
