from pathlib import Path
import sys,unittest
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from glint_priority_tracker import GlintPriorityTracker

class AsyncAssistTests(unittest.TestCase):
    def image(self,points):
        im=np.full((140,700,3),60,np.uint8)
        for x,y in points:cv2.circle(im,(x,y),3,(255,255,255),-1)
        return im
    def tracker(self):return GlintPriorityTracker([5,5,695,135])
    def cached(self,f,pts,box):
        return lambda *args:dict(status='hint',result=dict(frame=f,pts=pts,candidates=[dict(box=box,confidence=.8)]))
    def test_normal_local_lock_does_not_consume_background_results(self):
        t=self.tracker();t.step(self.image([(100,60)]),0,0)
        def forbidden(*args):self.fail('Unneeded lookup')
        r=t.step(self.image([(104,60)]),1,33_333_333,async_yolo=forbidden)
        self.assertEqual(r['stage'],'LOCAL');self.assertFalse(r['async_yolo']['used'])
    def test_same_frame_async_result_disambiguates_without_full_scan(self):
        r=self.tracker().step(self.image([(100,60),(300,60)]),0,0,async_yolo=self.cached(0,0,[80,40,120,80]))
        self.assertEqual(r['stage'],'ASYNC_YOLO_EXACT');self.assertEqual(r['raw_glint_center'],[100.,60.])
        self.assertEqual([x['stage'] for x in r['searches']],['ASYNC_YOLO_EXACT'])
    def test_previous_box_only_locates_search_in_current_pixels(self):
        r=self.tracker().step(self.image([(130,60)]),1,33_333_333,async_yolo=self.cached(0,0,[80,40,120,80]))
        self.assertEqual(r['stage'],'ASYNC_YOLO_HINT');self.assertEqual(r['raw_glint_center'],[130.,60.])
        self.assertEqual((r['frame'],r['pts']),(1,33_333_333))
        self.assertEqual(r['async_yolo']['source_frame'],0)
    def test_older_box_never_supplies_pixel_if_current_frame_is_blank(self):
        r=self.tracker().step(self.image([]),1,33_333_333,async_yolo=self.cached(0,0,[80,40,120,80]))
        self.assertIsNone(r['raw_glint_center']);self.assertFalse(r['prediction_used'])
    def test_stale_or_future_source_is_rejected_even_if_provider_says_hint(self):
        for f,pts in [(0,0),(21,1_100_000_000)]:
            r=self.tracker().step(self.image([]),20,1_000_000_000,async_yolo=self.cached(f,pts,[80,40,120,80]))
            self.assertIsNone(r['raw_glint_center'])
            self.assertIn(r['async_yolo']['status'],['stale','future'])
    def test_result_arriving_during_full_scan_is_used_without_wait(self):
        calls=[]
        def provider(*args):
            calls.append(1)
            return dict(status='empty',result=None) if len(calls)==1 else self.cached(0,0,[80,40,120,80])()
        r=self.tracker().step(self.image([(100,60),(300,60)]),0,0,async_yolo=provider)
        self.assertEqual(r['stage'],'ASYNC_YOLO_EXACT');self.assertEqual(len(calls),2)

if __name__=='__main__':unittest.main()
