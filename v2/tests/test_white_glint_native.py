from pathlib import Path
import os,sys,unittest
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from white_glint import detect_white_glint,CONFIGS
from white_glint_native import NativeWhiteGlint

@unittest.skipUnless(os.environ.get('AIM_GLINT_LIBRARY'),'explicit glint library required')
class NativeGlintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.native=NativeWhiteGlint(os.environ['AIM_GLINT_LIBRARY'],os.environ.get('AIM_TRACKING_CPU_DLL_DIRS','').split(';') if os.name=='nt' else [])
    @classmethod
    def tearDownClass(cls):cls.native.close()
    def compare(self,im,box,config):
        before=im.copy();a=detect_white_glint(im,box,config);b=self.native(im,box,config);self.assertEqual(set(a),set(b));self.assertEqual(a['reason'],b['reason']);self.assertEqual(len(a['candidates']),len(b['candidates']))
        for x,y in zip(a['candidates'],b['candidates']):
            self.assertEqual(set(x),set(y))
            for k in x:np.testing.assert_allclose(x[k],y[k],atol=1e-8,rtol=1e-10)
        if a['center'] is None:self.assertIsNone(b['center'])
        else:np.testing.assert_allclose(a['center'],b['center'],atol=1e-9,rtol=0)
        if 'peak' in a:self.assertEqual(a['peak'],b['peak'])
        np.testing.assert_array_equal(im,before)
    def test_masks_competitors_closing_and_context_reuse(self):
        im=np.full((160,220,3),245,np.uint8);cv2.circle(im,(110,80),38,(70,70,70),-1);cv2.circle(im,(114,74),4,(253,252,251),-1)
        for _ in range(3):
            for config in CONFIGS.values():self.compare(im,dict(box=[72,42,148,118]),config)
        for config in CONFIGS.values():
            duo=np.full_like(im,70)
            for point in [(103,75),(118,75)]:cv2.circle(duo,point,3,(253,253,253),-1)
            self.compare(duo,dict(box=[72,42,148,118]),config)
    def test_randomized_clipping_saturation_noise_and_subpixel_boxes(self):
        rng=np.random.default_rng(20261121)
        for i in range(180):
            im=rng.integers(40,200,(120,180,3),dtype=np.uint8)
            for _ in range(i%7):
                x,y=rng.integers([0,0],[180,120]);radius=int(rng.integers(1,23));value=int(rng.integers(220,256));cv2.circle(im,(int(x),int(y)),radius,(value,value,value),-1)
            box=np.array([20.3,12.7,140.6,108.2])+rng.uniform(-12,12,4);self.compare(im,dict(box=box.tolist()),list(CONFIGS.values())[i%6])
    def test_strided_and_reversed_channel_input(self):
        im=np.full((160,400,3),70,np.uint8);cv2.circle(im,(210,80),7,(255,252,250),-1)
        for v in [im[:,::2],im[:,::-1],im[:,:,::-1]]:self.compare(v,dict(box=[60,40,150,120]),CONFIGS['white240_k1'])
    def test_empty_invalid_and_low_peak_have_no_stale_candidates(self):
        im=np.full((120,180,3),70,np.uint8)
        for box in [None,dict(box=[2,3,1,5]),dict(box=[float('nan'),0,1,2]),dict(box=[200,20,240,60]),dict(box=[20,20,100,100])]:self.compare(im,box,CONFIGS['white240_k1'])
        with self.assertRaises(ValueError):self.native(im[:,:,0],None)
    def test_shared_wrapper_serializes_result_ownership(self):
        im=np.full((120,180,3),70,np.uint8);cv2.circle(im,(60,60),5,(255,255,255),-1)
        def run(i):return self.native(im,dict(box=[20,20,100,100]),CONFIGS['white240_k1'])['center']
        with ThreadPoolExecutor(max_workers=2) as ex:
            for point in ex.map(run,range(60)):np.testing.assert_allclose(point,[60,60],atol=1e-9)
    def test_address_marshalling_matches_legacy_pointer_arguments(self):
        legacy=NativeWhiteGlint(os.environ['AIM_GLINT_LIBRARY'],os.environ.get('AIM_TRACKING_CPU_DLL_DIRS','').split(';') if os.name=='nt' else [],address_arguments=False)
        try:
            im=np.full((120,180,3),70,np.uint8);cv2.circle(im,(60,60),5,(255,255,255),-1)
            for config in CONFIGS.values():
                for view in [im,im[:,::-1],im[:,::2]]:
                    box=dict(box=[20.3,20.1,100.2,100.9])
                    self.assertEqual(legacy(view,box,config),self.native(view,box,config))
        finally:legacy.close()

if __name__=='__main__':unittest.main()
