"""Exactness checks; native tests require an explicitly supplied PC library."""
from pathlib import Path
import os,sys,unittest
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from direct_white_glint import detect_direct_glint,detect_white_plane,DirectGlintConfig
from direct_glint_nv21 import Nv21DirectGlint
from nv21_front_native import Nv21Front

class WhitePlaneTests(unittest.TestCase):
    def test_same_candidates_and_offsets(self):
        rng=np.random.default_rng(20261203)
        for _ in range(30):
            image=rng.integers(0,256,(65,101,3),dtype=np.uint8)
            cv2.circle(image,(40,30),4,(252,255,254),-1)
            image[10:12,15:19]=255
            cfg=DirectGlintConfig(threshold=220,minimum_peak=245)
            a=detect_direct_glint(image,[7,3,94,61],cfg)
            b=detect_white_plane(image[3:61,7:94].min(axis=2),cfg,(7,3))
            self.assertEqual(a,b)
    def test_reject_invalid_plane_shapes(self):
        for image in [np.zeros((0,3),np.uint8),np.zeros((3,3,3),np.uint8),np.zeros((3,3),float)]:
            with self.assertRaises(ValueError):detect_white_plane(image)
    def test_explicit_native_mode_never_silently_falls_back(self):
        with self.assertRaises(RuntimeError):Nv21DirectGlint(object(),white_native=True)

@unittest.skipUnless(os.environ.get('AIM_NV21_FRONT_LIBRARY'),'explicit native library required')
class NativeWhiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.front=Nv21Front(os.environ['AIM_NV21_FRONT_LIBRARY'],512,512)
    def test_all_16777216_yuv_triples_match_bgr_min(self):
        raw=np.empty((768,512),np.uint8)
        raw[:512]=np.tile(np.arange(256,dtype=np.uint8),2)
        raw[512:,0::2]=np.arange(256,dtype=np.uint8)[:,None]
        for u in range(256):
            raw[512:,1::2]=u
            np.testing.assert_array_equal(self.front.white_crop(raw,0,0,512,512),self.front.crop(raw,0,0,512,512).min(axis=2))
    def test_odd_crop_coordinates_and_owned_results(self):
        rng=np.random.default_rng(20261203)
        raw=rng.integers(0,256,(768,512),dtype=np.uint8);before=raw.copy()
        for r in [(1,3,97,49),(501,505,11,7),(0,0,512,512)]:
            white=self.front.white_crop(raw,*r);saved=white.copy()
            np.testing.assert_array_equal(white,self.front.crop(raw,*r).min(axis=2))
            self.front.white_crop(raw,0,0,4,4)
            np.testing.assert_array_equal(white,saved)
        np.testing.assert_array_equal(raw,before)
        with self.assertRaises(ValueError):self.front.white_crop(raw,510,0,3,4)
    def test_adapter_preserves_all_candidate_fields(self):
        rng=np.random.default_rng(29);raw=rng.integers(0,256,(768,512),dtype=np.uint8)
        raw[20:25,30:35]=255;raw[512:]=128
        cfg=DirectGlintConfig()
        a=Nv21DirectGlint(self.front);b=Nv21DirectGlint(self.front,white_native=True)
        for rect in [[0,0,512,512],[11,13,108,62]]:
            self.assertEqual(a(raw,rect,cfg),b(raw,rect,cfg))
    def test_c_api_padded_strides_and_no_overwrite(self):
        rng=np.random.default_rng(31)
        raw=np.full((768,520),17,np.uint8);raw[:,:512]=rng.integers(0,256,(768,512),dtype=np.uint8)
        expected=self.front.white_crop(raw[:,:512].copy(),1,3,97,49)
        out=np.full((49,107),91,np.uint8);before=raw.copy()
        fn=self.front.lib.aim_nv21_white_crop
        self.assertEqual(fn(raw.ctypes.data,512,512,520,1,3,97,49,out.ctypes.data,107),0)
        np.testing.assert_array_equal(out[:,:97],expected)
        self.assertTrue(np.all(out[:,97:]==91));np.testing.assert_array_equal(raw,before)
        for width,height,stride,x,y,w,h,os in [(511,512,520,1,3,97,49,107),(512,512,511,1,3,97,49,107),(512,512,520,1,3,97,49,96),(512,512,520,510,3,97,49,107)]:
            self.assertEqual(fn(raw.ctypes.data,width,height,stride,x,y,w,h,out.ctypes.data,os),-1)

if __name__=='__main__':unittest.main()
