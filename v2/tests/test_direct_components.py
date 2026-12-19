"""Native/reference parity, ownership and decision boundaries; saved pixels only."""
from pathlib import Path
import ctypes as ct
import math,os,sys,unittest
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from direct_white_glint import DirectGlintConfig,detect_white_plane
from direct_white_native import NativeDirectWhite,Config,Result


def assert_same(test,a,b):
    if isinstance(a,dict):
        test.assertEqual(set(a),set(b))
        for k in a:assert_same(test,a[k],b[k])
    elif isinstance(a,list):
        test.assertEqual(len(a),len(b))
        for x,y in zip(a,b):assert_same(test,x,y)
    elif isinstance(a,float):test.assertTrue(math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-9),(a,b))
    else:test.assertEqual(a,b)


@unittest.skipUnless(os.environ.get('AIM_DIRECT_COMPONENT_LIBRARY'),'Explicit native library required')
class DirectComponentsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cv2.setNumThreads(1)
    def setUp(self):self.native=NativeDirectWhite(os.environ['AIM_DIRECT_COMPONENT_LIBRARY'])
    def tearDown(self):self.native.close()
    def compare(self,white,cfg=DirectGlintConfig(),origin=(0,0)):
        before=white.copy();reference=detect_white_plane(white,cfg,origin)
        result=self.native(white,cfg,origin);assert_same(self,reference,result)
        np.testing.assert_array_equal(before,white)
        return result

    def test_random_components_and_configurations(self):
        rng=np.random.default_rng(20261203)
        for index in range(180):
            image=rng.integers(0,256,(int(rng.integers(6,96)),int(rng.integers(6,160))),dtype=np.uint8)
            cfg=DirectGlintConfig(threshold=210 if index%2 else 240,minimum_peak=245,
                minimum_area=1+index%4,maximum_area=2000,maximum_axis_ratio=1+index%8,
                reject_border=bool(index%2),minimum_mean_excess=index%12,
                batch_component_filter=bool(index%3),batch_component_min_count=1+index%64)
            self.compare(image,cfg,(13,29))

    def test_equal_mass_order_ambiguity_and_threshold_boundaries(self):
        image=np.zeros((21,51),np.uint8)
        image[8:11,8:11]=245;image[8:11,38:41]=245
        result=self.compare(image)
        self.assertEqual(result['reason'],'ambiguous_direct_white_components')
        self.assertEqual(result['candidates'][0]['center'],[9.,9.])
        self.compare(image,DirectGlintConfig(competing_distance_px=30.))
        self.compare(image,DirectGlintConfig(minimum_mean_excess=6.))
        result=self.compare(image,DirectGlintConfig(minimum_mean_excess=6.0001))
        self.assertEqual(result['reason'],'no_direct_white_component')
        image[8:11,38:41]=240
        self.compare(image)
        image[8:11,8:11]=244
        self.assertIsNone(self.compare(image)['center'])

    def test_borders_axis_ratio_and_degenerate_components(self):
        image=np.zeros((40,61),np.uint8)
        image[0:3,3:6]=255;image[12:13,10:35]=251;image[20,48]=255
        for border in [True,False]:
            for ratio in [1.,2.,6.,60.]:
                for minimum in [1,3]:self.compare(image,DirectGlintConfig(minimum_area=minimum,reject_border=border,maximum_axis_ratio=ratio))
        self.compare(np.zeros((1,1),np.uint8),DirectGlintConfig(minimum_area=1))
        self.compare(np.full((1,1),255,np.uint8),DirectGlintConfig(minimum_area=1,reject_border=False))
        self.compare(np.full((19,37),255,np.uint8),DirectGlintConfig(reject_border=False))

    def test_many_components_and_padded_or_reversed_inputs(self):
        image=np.zeros((120,242),np.uint8);image[2:-2:4,2:-2:4]=255
        cfg=DirectGlintConfig(minimum_area=1,maximum_area=1)
        for view in [image[:,:240],image[::2,::2],image[::-1,::-1]]:self.compare(view,cfg,(7,11))
        self.assertGreater(len(self.compare(image,cfg)['candidates']),1000)

    def test_results_owned_and_close_idempotent(self):
        image=np.zeros((23,31),np.uint8);image[8:11,8:11]=255
        previous=self.compare(image);snapshot=repr(previous)
        self.native(image*0);self.assertEqual(repr(previous),snapshot)
        self.native.close();self.native.close()
        with self.assertRaisesRegex(RuntimeError,'Closed'):self.native(image)

    def test_c_api_rejects_invalid_stride_and_config(self):
        image=np.zeros((23,31),np.uint8);out=Result();cfg=Config(240,245,3,256,6.,.8,3.,1,0.)
        fn=self.native.lib.aim_direct_run
        self.assertEqual(fn(self.native.context,image.ctypes.data,31,23,30,ct.byref(cfg),ct.byref(out)),-1)
        for field,value in [('threshold',245),('maximum_area',1),('maximum_axis_ratio',float('nan')),
                            ('competing_distance',0.),('minimum_mean_excess',17.)]:
            old=getattr(cfg,field);setattr(cfg,field,value)
            self.assertEqual(fn(self.native.context,image.ctypes.data,31,23,31,ct.byref(cfg),ct.byref(out)),-2)
            setattr(cfg,field,old)

    def test_invalid_python_inputs(self):
        for image in [np.zeros((0,2),np.uint8),np.zeros((2,2,3),np.uint8),np.zeros((2,2),float)]:
            with self.assertRaises(ValueError):self.native(image)


if __name__=='__main__':unittest.main()
