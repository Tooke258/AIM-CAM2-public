from pathlib import Path
import sys,unittest
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from replay_saved_glint_yolo import prepare_wide_rgb,decode_proposals


class SavedYoloInputTests(unittest.TestCase):
    def raw(self,y):
        a=np.full((390,1920),128,np.uint8);a[:260]=y
        return a

    def test_padding_and_limited_range_black(self):
        rgb=prepare_wide_rgb(self.raw(16))
        self.assertTrue(np.all(rgb[138:181]==0))
        self.assertTrue(np.all(rgb[:138]==114))
        self.assertTrue(np.all(rgb[181:]==114))

    def test_limited_range_white(self):
        self.assertTrue(np.all(prepare_wide_rgb(self.raw(235))[138:181]==255))

    def test_integer_sampling_matches_independent_opencv_conversion_resize(self):
        raw=np.random.default_rng(20261206).integers(0,256,(390,1920),dtype=np.uint8)
        expected=cv2.cvtColor(cv2.resize(cv2.cvtColor(raw,cv2.COLOR_YUV2BGR_NV21),(320,43)),cv2.COLOR_BGR2RGB)
        np.testing.assert_array_equal(prepare_wide_rgb(raw)[138:181],expected)

    def test_wrong_shape_is_rejected(self):
        with self.assertRaises(ValueError):prepare_wide_rgb(np.zeros((390,1300),np.uint8))

    def test_split_head_boxes_restore_to_roi_coordinates(self):
        heads=[]
        for stride in [8,16,32]:
            n=320//stride
            heads.append((np.full((n,n,4),2.,np.float32),np.full((n,n),-20.,np.float32)))
        heads[0][1][20,20]=np.log(.8/.2)
        proposals=decode_proposals(heads)
        self.assertEqual(len(proposals),1)
        np.testing.assert_allclose(proposals[0]['box'],[148*6,(148-138)*260/43,180*6,(180-138)*260/43],rtol=1e-6)
        self.assertAlmostEqual(proposals[0]['confidence'],.8,places=6)


if __name__=='__main__':unittest.main()
