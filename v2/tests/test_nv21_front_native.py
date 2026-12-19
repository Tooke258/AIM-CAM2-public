from pathlib import Path
import gc
import os,sys,unittest
from types import SimpleNamespace
from unittest.mock import patch
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from nv21_front_native import Nv21Front,Nv21Glint
from white_glint_native import NativeWhiteGlint
from white_glint import CONFIGS
from borrowed_nv21 import BorrowedNv21


class BorrowedNv21Tests(unittest.TestCase):
    def test_owner_keeps_full_nv21_allocation_alive(self):
        raw=np.arange(24*32,dtype=np.uint8).reshape(24,32)
        class Owner:
            def __init__(self, data):self.data=data
            def width(self):return 32
            def height(self):return 16
            def data_size(self):return self.data.nbytes
        owner=Owner(raw.copy())
        view=BorrowedNv21(owner,lambda obj,**kw:obj.data[:16].reshape(16,32,1))
        del owner;gc.collect()
        np.testing.assert_array_equal(view.raw,raw)
        bad=SimpleNamespace(width=lambda:32,height=lambda:16,data_size=lambda:10)
        with self.assertRaises(ValueError):BorrowedNv21(bad,lambda *a,**k:None)


@unittest.skipUnless(os.environ.get('AIM_NV21_FRONT_LIBRARY'),'explicit native frontend required')
class Nv21FrontTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.front=Nv21Front(os.environ['AIM_NV21_FRONT_LIBRARY'])
    def test_fused_tile_and_local_crop_are_byte_identical(self):
        rng=np.random.default_rng(20261121)
        for _ in range(12):
            raw=rng.integers(0,256,(390,1300),dtype=np.uint8)
            bgr=cv2.cvtColor(raw,cv2.COLOR_YUV2BGR_NV21)
            expected=np.full((320,320,3),114,np.uint8)
            expected[128:192]=cv2.cvtColor(cv2.resize(bgr,(320,64)),cv2.COLOR_BGR2RGB)
            np.testing.assert_array_equal(self.front.prepare(raw),expected)
            for x,y,w,h in [(0,0,1300,260),(1,3,83,71),(1201,201,97,59)]:
                np.testing.assert_array_equal(self.front.crop(raw,x,y,w,h),bgr[y:y+h,x:x+w])
    @unittest.skipUnless(os.environ.get('AIM_GLINT_LIBRARY'),'native glint required')
    def test_roi_glint_matches_full_bgr_reference(self):
        dirs=os.environ.get('AIM_TRACKING_CPU_DLL_DIRS','').split(';') if os.name=='nt' else []
        with NativeWhiteGlint(os.environ['AIM_GLINT_LIBRARY'],dirs) as native:
            adapter=Nv21Glint(self.front,native)
            rng=np.random.default_rng(20261122)
            for i in range(24):
                raw=rng.integers(0,256,(390,1300),dtype=np.uint8)
                bgr=cv2.cvtColor(raw,cv2.COLOR_YUV2BGR_NV21)
                x=float(rng.uniform(-10,1240));y=float(rng.uniform(-10,220))
                coarse=dict(box=[x,y,x+80.2,y+70.3]);config=list(CONFIGS.values())[i%6]
                a=native(bgr,coarse,config);b=adapter(raw,coarse,config)
                self.assertEqual(set(a),set(b));self.assertEqual(a['reason'],b['reason']);self.assertEqual(len(a['candidates']),len(b['candidates']))
                for ca,cb in zip(a['candidates'],b['candidates']):
                    for k in ca:np.testing.assert_allclose(ca[k],cb[k],atol=1e-8,rtol=1e-10)
    def test_mode_and_crop_bounds_are_checked(self):
        raw=np.zeros((390,1300),np.uint8)
        with self.assertRaises(ValueError):self.front.prepare(raw[:,::-1])
        with self.assertRaises(ValueError):self.front.crop(raw,1290,0,20,10)

    def test_wide_tile_matches_opencv_and_keeps_padding_and_input(self):
        front=Nv21Front(os.environ['AIM_NV21_FRONT_LIBRARY'],1920,260)
        self.assertEqual(front.backend,'native_1920x260')
        rng=np.random.default_rng(20261201)
        # Reuse one output across changing inputs to catch stale rows/padding.
        samples=[np.full((390,1920),v,np.uint8) for v in (0,16,128,235,255)]
        samples += [rng.integers(0,256,(390,1920),dtype=np.uint8) for _ in range(12)]
        for raw in samples:
            original=raw.copy()
            bgr=cv2.cvtColor(raw,cv2.COLOR_YUV2BGR_NV21)
            expected=np.full((320,320,3),114,np.uint8)
            expected[138:181]=cv2.cvtColor(cv2.resize(bgr,(320,43)),cv2.COLOR_BGR2RGB)
            np.testing.assert_array_equal(front.prepare(raw),expected)
            np.testing.assert_array_equal(raw,original)

    def test_wide_c_api_strides_and_bounds(self):
        front=Nv21Front(os.environ['AIM_NV21_FRONT_LIBRARY'],1920,260)
        rng=np.random.default_rng(56)
        raw=rng.integers(0,256,(390,1936),dtype=np.uint8)
        output=np.full((320,977),73,np.uint8)
        original=raw.copy()
        call=front.tile
        self.assertEqual(call(raw.ctypes.data,1920,260,1936,output.ctypes.data,977),0)
        bgr=cv2.cvtColor(np.ascontiguousarray(raw[:,:1920]),cv2.COLOR_YUV2BGR_NV21)
        expected=cv2.cvtColor(cv2.resize(bgr,(320,43)),cv2.COLOR_BGR2RGB)
        np.testing.assert_array_equal(output[138:181,:960].reshape(43,320,3),expected)
        self.assertTrue(np.all(output[:138]==73) and np.all(output[181:]==73) and np.all(output[:,960:]==73))
        np.testing.assert_array_equal(raw,original)
        saved=output.copy()
        for w,h,s,o in [(1918,260,1936,977),(1920,258,1936,977),(1920,260,1919,977),(1920,260,1936,959)]:
            self.assertEqual(call(raw.ctypes.data,w,h,s,output.ctypes.data,o),-1)
        self.assertEqual(call(None,1920,260,1936,output.ctypes.data,977),-1)
        self.assertEqual(call(raw.ctypes.data,1920,260,1936,None,977),-1)
        np.testing.assert_array_equal(output,saved)

    def test_legacy_library_and_other_sizes_keep_generic_fallback(self):
        real=self.front.lib
        legacy=SimpleNamespace(aim_nv21_front_abi=real.aim_nv21_front_abi,
            aim_nv21_tile=real.aim_nv21_tile,aim_nv21_bgr_crop=real.aim_nv21_bgr_crop)
        with patch('nv21_front_native.ct.CDLL',return_value=legacy):
            old=Nv21Front(os.environ['AIM_NV21_FRONT_LIBRARY'],1920,260)
        generic=Nv21Front(os.environ['AIM_NV21_FRONT_LIBRARY'],1280,260)
        rng=np.random.default_rng(12)
        for front in (old,generic):
            self.assertEqual(front.backend,'opencv_variable_roi')
            raw=rng.integers(0,256,(390,front.width),dtype=np.uint8)
            bgr=cv2.cvtColor(raw,cv2.COLOR_YUV2BGR_NV21)
            expected=front.reference.prepare(bgr).copy()
            np.testing.assert_array_equal(front.prepare(raw),expected)
