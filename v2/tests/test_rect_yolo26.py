from pathlib import Path
import sys,unittest
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from rect_yolo26 import RectInput,decode,validate_hw
from reusable_yolo_input import ReusableYoloInput
from yolo26_head_decode import decode_heads

class RectYoloTests(unittest.TestCase):
    def test_square_matches_existing_pixels_and_decode(self):
        rng=np.random.default_rng(258);bgr=rng.integers(0,256,(100,1300,3),dtype=np.uint8)
        np.testing.assert_array_equal(RectInput(1300,100,320,320).prepare(bgr),ReusableYoloInput(1300,100).prepare(bgr))
        heads=[]
        for stride in (8,16,32):
            side=320//stride;b=np.ones((side,side,4),np.float32);c=np.full((side,side),-20.,np.float32)
            if stride==8:c[10,10]=2.
            heads.append((b,c))
        a=decode(heads,320,320);b=decode_heads(heads)
        self.assertEqual(a[0]['box'],[b[0].x,b[0].y,b[0].x+b[0].w,b[0].y+b[0].h]);self.assertEqual(a[0]['confidence'],b[0].score)
    def test_rect_geometry_preserves_aspect_and_roundtrip(self):
        r=RectInput(1300,100,640,64)
        self.assertEqual((r.rw,r.rh,r.px,r.py),(640,49,0,7))
        x,y=700.,50.;p=[x*r.rw/1300+r.px,y*r.rh/100+r.py]*2
        np.testing.assert_allclose(r.restore(p,(100,200)),[800,250,800,250])
    def test_rect_heads_clip_to_correct_width_height(self):
        heads=[]
        for stride in (8,16,32):
            b=np.full((64//stride,640//stride,4),4.,np.float32);c=np.full(b.shape[:2],-20.,np.float32)
            if stride==32:c[-1,-1]=2.
            heads.append((b,c))
        box=decode(heads,64,640)[0]['box']
        self.assertLessEqual(box[2],640);self.assertLessEqual(box[3],64)
    def test_invalid_shapes_rejected(self):
        for hw in ((100,1300),(0,320),(64,321)):
            with self.assertRaises(ValueError):validate_hw(*hw)

if __name__=='__main__':unittest.main()
