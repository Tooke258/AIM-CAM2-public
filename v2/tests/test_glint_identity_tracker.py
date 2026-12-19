from pathlib import Path
import sys,unittest
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from glint_identity_tracker import GlintIdentityTracker,GlintIdentityConfig,GlintIdentityGuard


class IdentityTests(unittest.TestCase):
    def image(self, points):
        im=np.full((140,500,3),50,np.uint8)
        for x,y,r in points:cv2.circle(im,(x,y),r,(255,255,255),-1)
        return im

    def proposal(self,i,box=(70,40,130,100),pts=None):
        return dict(frame=i,pts=i*33_333_333 if pts is None else pts,
                    candidates=[dict(box=list(box),confidence=.8)])

    def tracker(self,**kw):
        return GlintIdentityTracker([0,0,500,140],config=GlintIdentityConfig(**kw))

    def test_large_room_reflection_cannot_dominate_near_axis_primary(self):
        t=self.tracker()
        for i in range(8):
            r=t.step(self.image([(102,70,3),(82,52,6)]),i,i*33_333_333,self.proposal(i))
            self.assertEqual(r['raw_glint_center'],[102.,70.])
            self.assertFalse(r['light_identity_qualified'])
            self.assertFalse(r['prediction_used'])

    def test_disappearing_primary_does_not_promote_nearby_room_reflection(self):
        t=self.tracker()
        for i in range(3):t.step(self.image([(102,70,3)]),i,i*33_333_333,self.proposal(i))
        r=t.step(self.image([(111,75,3)]),3,99_999_999,self.proposal(3))
        self.assertIsNone(r['raw_glint_center'])
        self.assertEqual(r['reason'],'no_identity_supported_component')
        self.assertEqual(r['identity_candidates'][0]['rejection'],'identity_offset_discontinuity')
        r=t.step(self.image([(102,70,3),(111,75,3)]),4,133_333_332,self.proposal(4))
        self.assertEqual(r['raw_glint_center'],[102.,70.])

    def test_geometry_ambiguity_stays_explicit(self):
        r=self.tracker().step(self.image([(94,70,3),(106,70,3)]),0,0,self.proposal(0))
        self.assertIsNone(r['raw_glint_center'])
        self.assertEqual(r['reason'],'ambiguous_light_identity')

    def test_ball_scale_change_preserves_dimensionless_support(self):
        t=self.tracker()
        r=t.step(self.image([(102,70,3)]),0,0,self.proposal(0))
        r=t.step(self.image([(204,70,6)]),1,100_000_000,self.proposal(1,(140,10,260,130),100_000_000))
        self.assertEqual(r['raw_glint_center'],[204.,70.])

    def test_blank_current_pixels_never_filled_by_box_or_prediction(self):
        t=self.tracker();t.step(self.image([(102,70,3)]),0,0,self.proposal(0))
        r=t.step(self.image([]),1,33_333_333,self.proposal(1))
        self.assertIsNone(r['raw_glint_center'])
        self.assertFalse(r['prediction_used'])

    def test_box_hint_bounded_in_frames_and_time(self):
        t=self.tracker();t.step(self.image([(102,70,3)]),0,0,self.proposal(0))
        r=t.step(self.image([(102,70,3)]),1,33_333_333)
        self.assertEqual(r['stage'],'PREDICTED_BOX_FRESH_PIXELS')
        self.assertEqual(r['raw_glint_center'],[102.,70.])
        r=t.step(self.image([(102,70,3)]),3,99_999_999)
        self.assertIsNone(r['raw_glint_center'])
        self.assertEqual(r['reason'],'no_fresh_ball_support')

    def test_invalid_proposal_cannot_seed_acquisition(self):
        for proposal in [self.proposal(1),self.proposal(0,pts=1),dict(frame=0,pts=0,error='bad'),
                         dict(frame=0,pts=0,candidates=[dict(box=[70,40,float('nan'),100],confidence=.9)])]:
            r=self.tracker().step(self.image([(102,70,3)]),0,0,proposal)
            self.assertIsNone(r['raw_glint_center'])

    def test_multiple_distinct_balls_are_ambiguous_but_nms_duplicates_not(self):
        p=self.proposal(0);p['candidates'].append(dict(box=[72,42,132,102],confidence=.7))
        r=self.tracker().step(self.image([(102,70,3)]),0,0,p)
        self.assertEqual(r['raw_glint_center'],[102.,70.])
        p=self.proposal(0);p['candidates'].append(dict(box=[270,40,330,100],confidence=.9))
        r=self.tracker().step(self.image([(102,70,3),(302,70,3)]),0,0,p)
        self.assertIsNone(r['raw_glint_center'])
        self.assertEqual(r['reason'],'ambiguous_ball_support')

    def test_long_gap_starts_new_unqualified_epoch(self):
        t=self.tracker();t.step(self.image([(102,70,3)]),0,0,self.proposal(0))
        r=t.step(self.image([(202,70,3)]),30,1_000_000_000,self.proposal(30,(170,40,230,100),1_000_000_000))
        self.assertEqual(r['identity_epoch'],2)
        self.assertEqual(r['state'],'ACQUIRING')
        self.assertFalse(r['light_identity_qualified'])

    def test_support_area_discontinuity_does_not_update_profile(self):
        t=self.tracker();t.step(self.image([(102,70,6)]),0,0,self.proposal(0))
        before=dict(t.profile)
        r=t.step(self.image([(102,70,1)]),1,33_333_333,self.proposal(1))
        self.assertIsNone(r['raw_glint_center'])
        self.assertEqual(t.profile,before)

    def test_nonincreasing_time_and_nonfinite_limits_rejected(self):
        t=self.tracker();t.step(self.image([]),0,0)
        with self.assertRaises(ValueError):t.step(self.image([]),1,0)
        with self.assertRaises(ValueError):GlintIdentityConfig(geometry_scale=float('nan'))

    def test_guard_preserves_only_explicitly_unresolved_candidates_without_support(self):
        t=GlintIdentityGuard([0,0,500,140])
        t.step(self.image([(102,70,3)]),0,0,self.proposal(0))
        for i in range(1,4):r=t.step(self.image([(102,70,3)]),i,i*33_333_333)
        self.assertEqual(r['raw_glint_center'],[102.,70.])
        self.assertEqual(r['state'],'IDENTITY_UNRESOLVED')
        self.assertEqual(r['output_type'],'unresolved_bright_component')
        self.assertFalse(r['light_identity_qualified'])
        self.assertFalse(r['measurement_valid'])

    def test_guard_corrects_mass_dominated_v3_with_current_geometry(self):
        t=GlintIdentityGuard([0,0,500,140])
        r=t.step(self.image([(102,70,3),(82,52,6)]),0,0,self.proposal(0))
        self.assertEqual(r['baseline_evidence']['raw_glint_center'],[82.,52.])
        self.assertEqual(r['raw_glint_center'],[102.,70.])
        self.assertEqual(r['identity_status'],'near_axis_supported')
        self.assertFalse(r['light_identity_qualified'])

    def test_weak_box_only_continues_a_recent_strong_target_for_two_frames(self):
        t=self.tracker();p=self.proposal(0);p['candidates'][0]['confidence']=.25
        r=t.step(self.image([(102,70,3)]),0,0,p)
        self.assertIsNone(r['raw_glint_center'])
        t=self.tracker();t.step(self.image([(102,70,3)]),0,0,self.proposal(0))
        for i in (1,2):
            p=self.proposal(i);p['candidates'][0]['confidence']=.25
            r=t.step(self.image([(102,70,3)]),i,i*33_333_333,p)
            self.assertEqual(r['proposal_status'],'weak_current_continuation')
            self.assertEqual(r['support_source_frame'],i)
        p=self.proposal(3);p['candidates'][0]['confidence']=.25
        r=t.step(self.image([(102,70,3)]),3,99_999_999,p)
        self.assertNotEqual(r['proposal_status'],'weak_current_continuation')
        self.assertEqual(t.box_frame,2)


if __name__=='__main__':unittest.main()
