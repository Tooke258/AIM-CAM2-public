from pathlib import Path
from dataclasses import replace
import sys,unittest,os
import numpy as np,cv2
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from direct_white_glint import DirectGlintConfig,detect_white_plane,eligible_component_ids
from glint_priority_tracker import GlintPriorityTracker

class BatchComponentTests(unittest.TestCase):
    def assert_same(self,white,cfg):
        self.assertEqual(detect_white_plane(white,cfg,(7,11)),detect_white_plane(white,replace(cfg,batch_component_filter=True),(7,11)))
    def test_seeded_noise_many_small_components_and_area_limits(self):
        rng=np.random.default_rng(20261203)
        cases=int(os.environ.get('AIM_BATCH_RANDOM_CASES','30'))
        if not 1<=cases<=30:raise ValueError('Random case count must be 1..30')
        for _ in range(cases):
            white=rng.integers(0,256,(91,213),dtype=np.uint8)
            for lo,hi in [(1,3),(3,20),(20,256)]:
                self.assert_same(white,DirectGlintConfig(threshold=200,minimum_peak=245,minimum_area=lo,maximum_area=hi))
    def test_border_gates_and_equal_mass_candidate_order(self):
        white=np.zeros((90,180),np.uint8)
        for x,y in [(0,0),(0,40),(177,40),(40,0),(40,87),(40,40),(80,40)]:white[y:y+3,x:x+3]=255
        for reject in [True,False]:self.assert_same(white,DirectGlintConfig(reject_border=reject))
    def test_no_foreground_and_giant_rejected_component(self):
        for value in [0,239,255]:self.assert_same(np.full((90,180),value,np.uint8),DirectGlintConfig(maximum_area=256))
    def test_selected_label_ids_match_scalar_order(self):
        white=np.zeros((40,100),np.uint8)
        white[0,2:5]=255;white[5,3]=255;white[10:12,10:12]=255;white[20:25,20:25]=255
        n,_,stats,_=cv2.connectedComponentsWithStats(white,8);cfg=DirectGlintConfig(minimum_area=3,maximum_area=4)
        expected=[]
        for i in range(1,n):
            x,y,w,h,area=stats[i]
            if cfg.minimum_area<=area<=cfg.maximum_area and x and y and x+w!=100 and y+h!=40:expected.append(i)
        self.assertEqual(eligible_component_ids(stats,100,40,cfg).tolist(),expected)
    def test_whole_tracking_history_matches(self):
        old=GlintPriorityTracker([0,0,300,100]);new=GlintPriorityTracker([0,0,300,100],detector_config=replace(old.detector_config,batch_component_filter=True))
        for frame in range(16):
            image=np.full((100,300,3),60,np.uint8)
            if frame not in [6,7]:cv2.circle(image,(40+frame*4,50),3,(255,255,255),-1)
            image[10:90:3,200:290:3]=255
            self.assertEqual(old.step(image,frame,frame*33_333_333),new.step(image,frame,frame*33_333_333))
    def test_config_requires_boolean(self):
        for value in [1,'yes',None]:
            with self.assertRaises(ValueError):DirectGlintConfig(batch_component_filter=value)
        for value in [0,-1,True,2.5]:
            with self.assertRaises(ValueError):DirectGlintConfig(batch_component_min_count=value)
    def test_small_search_avoids_batch_allocations_large_search_uses_them(self):
        import direct_white_glint as module
        config=DirectGlintConfig(batch_component_filter=True)
        small=np.zeros((90,180),np.uint8);small[40:43,50:53]=255
        large=small.copy();large[10:80:3,90:170:3]=255
        with patch.object(module,'eligible_component_ids',wraps=eligible_component_ids) as select:
            detect_white_plane(small,config);select.assert_not_called()
            detect_white_plane(large,config);self.assertEqual(select.call_count,1)

if __name__=='__main__':unittest.main()
