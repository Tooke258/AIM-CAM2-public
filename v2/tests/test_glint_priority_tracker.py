from pathlib import Path
import sys,unittest
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from glint_priority_tracker import GlintPriorityTracker,GlintPriorityConfig

class GlintPriorityTests(unittest.TestCase):
    def image(self,points):
        a=np.full((140,700,3),60,np.uint8)
        for x,y,r in points:cv2.circle(a,(x,y),r,(255,255,255),-1)
        return a
    def tracker(self):return GlintPriorityTracker([5,5,695,135])
    def test_current_pixel_tracking_needs_no_yolo_or_smoothed_coordinate(self):
        t=self.tracker()
        def forbidden(*a):self.fail('YOLO called during normal lock')
        for i in range(20):
            x=60+i*4;r=t.step(self.image([(x,70,3)]),i,i*33_333_333,forbidden)
            self.assertEqual(r['raw_glint_center'],[float(x),70.])
            self.assertEqual(r['stage'],'CORRIDOR' if i==0 else 'LOCAL')
            self.assertFalse(r['prediction_used'])
    def test_stronger_second_light_does_not_take_over_local_identity(self):
        t=self.tracker();t.step(self.image([(100,60,3)]),0,0)
        r=t.step(self.image([(100,60,3),(125,75,6)]),1,33_333_333)
        self.assertEqual(r['raw_glint_center'],[100.,60.]);self.assertEqual(r['stage'],'LOCAL')
    def test_failed_local_search_recovers_current_pixel_from_corridor(self):
        t=self.tracker();t.step(self.image([(100,60,3)]),0,0)
        r=t.step(self.image([(160,60,3)]),1,33_333_333)
        self.assertEqual(r['raw_glint_center'],[160.,60.]);self.assertEqual(r['stage'],'CORRIDOR')
    def test_same_frame_yolo_disambiguates_and_duplicate_boxes_count_once(self):
        t=self.tracker();calls=[]
        def provider(frame,f,pts):
            calls.append((f,pts));return dict(frame=f,pts=pts,candidates=[dict(box=[80,40,120,80],confidence=.8),dict(box=[78,38,122,82],confidence=.7)])
        r=t.step(self.image([(100,60,3),(300,60,3)]),0,0,provider)
        self.assertEqual(calls,[(0,0)]);self.assertEqual(r['stage'],'YOLO_ASSIST');self.assertEqual(r['raw_glint_center'],[100.,60.])
    def test_yolo_center_never_fills_missing_glint(self):
        t=self.tracker()
        def provider(frame,f,pts):return dict(frame=f,pts=pts,candidates=[dict(box=[80,40,120,80],confidence=.99)])
        r=t.step(self.image([]),0,0,provider)
        self.assertIsNone(r['raw_glint_center']);self.assertEqual(r['state'],'LOST')
    def test_occlusion_coasts_then_loses_without_promoting_prediction(self):
        t=self.tracker()
        for i in range(3):t.step(self.image([(100+i*4,60,3)]),i,i*33_333_333)
        r=t.step(self.image([]),3,100_000_000)
        self.assertEqual(r['state'],'COAST');self.assertIsNone(r['raw_glint_center']);self.assertFalse(r['prediction_used'])
        r=t.step(self.image([]),4,220_000_000)
        self.assertEqual(r['state'],'LOST');self.assertIsNone(r['raw_glint_center'])
    def test_stale_yolo_proposal_and_far_foreign_jump_cannot_restore_lock(self):
        t=self.tracker();t.step(self.image([(100,60,3)]),0,0)
        def stale(frame,f,pts):return dict(frame=f-1,pts=pts,candidates=[])
        r=t.step(self.image([(600,60,3)]),1,33_333_333,stale)
        self.assertIsNone(r['raw_glint_center']);self.assertEqual(r['reason'],'yolo_frame_mismatch')
    def test_distinct_yolo_targets_remain_ambiguous(self):
        def provider(frame,f,pts):return dict(frame=f,pts=pts,candidates=[dict(box=[x-20,40,x+20,80],confidence=.8) for x in [100,300]])
        r=self.tracker().step(self.image([(100,60,3),(300,60,3)]),0,0,provider)
        self.assertIsNone(r['raw_glint_center']);self.assertEqual(r['reason'],'ambiguous_yolo_glints')
    def test_nonincreasing_time_is_rejected(self):
        t=self.tracker();t.step(self.image([]),0,0)
        with self.assertRaises(ValueError):t.step(self.image([]),1,0)
    def test_bunched_read_returns_do_not_reject_one_frame_motion(self):
        t=self.tracker();t.step(self.image([(100,60,3)]),0,0)
        r=t.step(self.image([(140,60,3)]),1,9_000_000)
        self.assertEqual(r['raw_glint_center'],[140.,60.])
        self.assertEqual(r['pts'],9_000_000)
        self.assertAlmostEqual(r['motion_gate_interval_s'],1/30)
    def test_weak_white_peak_cannot_take_over_after_highlight_disappears(self):
        t=self.tracker()
        for i in range(3):t.step(self.image([(100,60,3)]),i,i*33_333_333)
        im=self.image([]);im[56:65,97:106]=242;im[60,101]=255
        r=t.step(im,3,100_000_000)
        self.assertIsNone(r['raw_glint_center']);self.assertEqual(r['state'],'COAST')
    def test_research_corridor_covers_configured_vertical_motion(self):
        t=self.tracker();t.step(self.image([(100,70,3)]),0,0)
        r=t.step(self.image([(100,125,3)]),1,33_333_333)
        self.assertEqual(r['raw_glint_center'],[100.,125.])
        self.assertEqual(r['stage'],'CORRIDOR')

if __name__=='__main__':unittest.main()
