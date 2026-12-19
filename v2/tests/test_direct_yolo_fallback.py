from pathlib import Path
from dataclasses import replace
import sys,unittest
import numpy as np,cv2
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'tools')]
from glint_priority_tracker import GlintPriorityTracker,GlintPriorityConfig
from direct_yolo_fallback import select_coarse
from direct_white_glint import detect_direct_glint
from parallel_glint_pipeline import observation_row
from glint_result_protocol import observation,HAS_GLINT,CURRENT_ASSOCIATION

class DirectFallbackTests(unittest.TestCase):
    def image(self,point=None):
        a=np.full((140,700,3),60,np.uint8)
        if point:cv2.circle(a,point,3,(255,255,255),-1)
        return a
    def cache(self,f=0,p=0,boxes=None):
        return dict(status='hint',result=dict(frame=f,pts=p,candidates=boxes if boxes is not None else [dict(box=[260,45,300,85],confidence=.9)]))
    def tracker(self):
        t=GlintPriorityTracker([5,5,695,135]);t.step(self.image((100,60)),0,0)
        t.config=replace(t.config,recovery_policy='direct_yolo');return t
    def test_local_failure_queries_cache_once_and_never_scans_corridor(self):
        t=self.tracker();calls=[];rects=[]
        def detect(im,rect,cfg):rects.append(rect);return detect_direct_glint(im,rect,cfg)
        t.detector=detect
        def provider(f,p):calls.append((f,p));return self.cache()
        def forbidden(*a):self.fail('Synchronous YOLO must not run')
        result=t.step(self.image(),1,33_333_333,yolo=forbidden,async_yolo=provider)
        self.assertEqual(len(rects),1);self.assertEqual(len(calls),1)
        self.assertEqual(result['stage'],'YOLO_COARSE');self.assertIsNone(result['raw_glint_center'])
        self.assertEqual(result['coarse_observation']['source_read_ns'],0)
        self.assertEqual(result['pts'],33_333_333)
        self.assertEqual(t.point,[100.,60.]);self.assertEqual(t.observed_pts,0)
    def test_next_frame_uses_bounded_seed_and_new_pixels_not_box_center(self):
        t=self.tracker();t.step(self.image(),1,33_333_333,async_yolo=lambda *a:self.cache())
        def forbidden(*a):self.fail('Local recovery does not need NPU lookup')
        result=t.step(self.image((290,60)),2,66_666_666,async_yolo=forbidden)
        self.assertEqual(result['stage'],'LOCAL_YOLO_SEED')
        self.assertEqual(result['raw_glint_center'],[290.,60.])
        self.assertEqual(t.velocity,[0.,0.]);self.assertFalse(result['prediction_used'])
        r=result['searches'][0]['rect'];self.assertLessEqual(r[2]-r[0],97);self.assertLessEqual(r[3]-r[1],49)
    def test_normal_local_coordinates_are_unchanged(self):
        t=self.tracker()
        r=t.step(self.image((105,60)),1,33_333_333,async_yolo=lambda *a:self.fail('Unneeded NPU lookup'))
        self.assertEqual(r['raw_glint_center'],[105.,60.]);self.assertEqual(r['stage'],'LOCAL')
    def test_empty_stale_ambiguous_cache_returns_missing_without_full_scan(self):
        for response in [dict(status='busy',result=None),self.cache(),self.cache(boxes=[dict(box=[x,40,x+40,80],confidence=.8) for x in (100,300)])]:
            t=self.tracker();r=t.step(self.image(),4,150_000_000,async_yolo=lambda *a:response)
            self.assertIsNone(r['raw_glint_center']);self.assertIsNone(r['coarse_observation'])
            self.assertLessEqual(len(r['searches']),1);self.assertEqual(r['stage'],'NONE')
    def test_selector_rejects_bad_clock_and_geometry(self):
        cfg=GlintPriorityConfig()
        cases=[self.cache(2,66_666_666),self.cache(1,0),self.cache(boxes=[dict(box=[300,45,260,85],confidence=.9)]),self.cache(boxes=[dict(box=[260,45,300,85],confidence=float('nan'))])]
        predicted=self.cache();predicted['result']['prediction_used']=True;cases.append(predicted)
        busy=self.cache();busy['status']='busy';cases.append(busy)
        for case in cases:self.assertIsNone(select_coarse(case,1,33_333_333,[5,5,695,135],cfg)[0])
    def test_typed_coarse_is_not_encoded_as_v1_glint(self):
        t=self.tracker();result=t.step(self.image(),1,33_333_333,async_yolo=lambda *a:self.cache())
        row=observation_row(result,[300,500,700,140],33_333_333,40_000_000,34_000_000,.5)
        self.assertEqual(row['coarse_observation']['pixel_full'],[580.,565.])
        self.assertAlmostEqual(row['coarse_observation']['age_at_result_ms'],40)
        wire=observation(row);self.assertIsNone(wire['pixel'])
        self.assertFalse(wire['flags']&(HAS_GLINT|CURRENT_ASSOCIATION))
    def test_repeated_cache_keeps_original_source_age(self):
        t=self.tracker()
        first=t.step(self.image(),1,33_333_333,async_yolo=lambda *a:self.cache())
        second=t.step(self.image(),2,66_666_666,async_yolo=lambda *a:self.cache())
        self.assertEqual(first['coarse_observation']['source_read_ns'],second['coarse_observation']['source_read_ns'])
        self.assertGreater(second['coarse_observation']['source_age_at_current_read_ms'],first['coarse_observation']['source_age_at_current_read_ms'])

if __name__=='__main__':unittest.main()
