from pathlib import Path
import sys,unittest
import numpy as np,cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from glint_candidate_gate import disambiguate_glint
from white_glint import GlintConfig
from target_lock import TargetLock

def candidate(x,score=.8):return dict(center=[x,40],box=[x-25,15,x+25,65],confidence=score)

class GlintGateTests(unittest.TestCase):
    def test_same_component_duplicate_boxes_are_one_current_identity(self):
        cs=[candidate(40,.6),dict(center=[41,40],box=[10,8,72,72],confidence=.9)]
        selected,info,cache=disambiguate_glint(self.image([40]),cs,GlintConfig())
        self.assertEqual(selected,[cs[0]])
        self.assertTrue(selected[0] is cache[0][0])
        self.assertEqual(info['duplicate_boxes_removed'],1)
        self.assertEqual(info['reason'],'shared_component_duplicate_boxes')
        self.assertTrue(info['unique_glint'])
        old,legacy,_=disambiguate_glint(self.image([40]),cs,GlintConfig(),merge_shared=False)
        self.assertEqual(old,cs);self.assertFalse(legacy['unique_glint'])
    def test_shared_component_does_not_merge_a_large_or_displaced_box(self):
        for other in [dict(box=[0,0,150,80],center=[75,40],confidence=.9),candidate(50)]:
            cs=[candidate(40),other]
            selected,info,_=disambiguate_glint(self.image([40]),cs,GlintConfig(inner_fraction=.5))
            self.assertEqual(selected,cs);self.assertFalse(info['unique_glint'])
    def test_different_component_support_is_not_a_duplicate(self):
        import copy
        from glint_candidate_gate import same_glint_hypothesis
        c=candidate(40);g=dict(center=[40,38],selected=dict(center=[40,38],area_px=20,peak=255,mass=100,box=[38,36,43,41]))
        for key,value in [('area_px',21),('mass',101),('mass',float('inf')),('box',[38,36,44,41]),('center',[40.01,38])]:
            other=copy.deepcopy(g);other['selected'][key]=value
            self.assertFalse(same_glint_hypothesis((c,g),(c,other)))
    def test_geometry_is_pairwise_not_transitive_chaining(self):
        cs=[candidate(36),candidate(40),candidate(44)]
        selected,info,_=disambiguate_glint(self.image([40]),cs,GlintConfig())
        self.assertEqual(selected,cs);self.assertFalse(info['unique_glint'])
    def test_duplicate_bright_foreign_identity_still_obeys_motion_gate(self):
        tracker=TargetLock()
        for i in range(3):tracker.step(i*.033,[candidate(40)])
        cs=[candidate(210),dict(center=[211,40],box=[180,8,242,72],confidence=.9)]
        selected,info,_=disambiguate_glint(self.image([210]),cs,GlintConfig())
        self.assertTrue(info['unique_glint'])
        self.assertFalse(tracker.step(.099,selected)['current_target_observed'])
    def image(self,points):
        im=np.full((80,240,3),90,np.uint8)
        for x in points:cv2.circle(im,(x,38),3,(255,255,255),-1)
        return im
    def test_current_glint_rejects_high_scoring_print_candidate(self):
        ball,print_=candidate(40,.6),candidate(140,.99)
        selected,info,cache=disambiguate_glint(self.image([40]),[ball,print_],GlintConfig())
        self.assertEqual(selected,[ball]);self.assertTrue(info['unique_glint']);self.assertEqual(len(cache),2)
    def test_two_active_targets_remain_ambiguous(self):
        cs=[candidate(40),candidate(140)]
        selected,info,_=disambiguate_glint(self.image([40,140]),cs,GlintConfig())
        self.assertEqual(selected,cs);self.assertFalse(info['unique_glint'])
        self.assertFalse(TargetLock().step(0,selected)['current_target_observed'])
    def test_no_glint_keeps_original_coarse_fallback_policy(self):
        cs=[candidate(40),candidate(140)]
        selected,info,_=disambiguate_glint(self.image([]),cs,GlintConfig())
        self.assertEqual(selected,cs);self.assertFalse(info['unique_glint'])
    def test_unique_bright_foreign_jump_cannot_override_motion_gate(self):
        tracker=TargetLock();near=candidate(40);far=candidate(210)
        for i in range(3):tracker.step(i*.033,[near])
        selected,_,_=disambiguate_glint(self.image([210]),[near,far],GlintConfig())
        self.assertEqual(selected,[far]);self.assertFalse(tracker.step(.099,selected)['current_target_observed'])
    def test_low_score_glint_cannot_promote_a_detection(self):
        weak,strong=candidate(40,.25),candidate(140,.8)
        selected,info,cache=disambiguate_glint(self.image([40]),[weak,strong],GlintConfig())
        self.assertEqual(selected,[weak,strong]);self.assertFalse(info['applied']);self.assertEqual(cache,[])
    def test_explicit_active_mode_does_not_keep_a_single_unlit_identity(self):
        cs=[candidate(40)]
        selected,info,_=disambiguate_glint(self.image([]),cs,GlintConfig(),require_current=True)
        self.assertEqual(selected,[]);self.assertEqual(info['passing_candidates'],0)
    def test_explicit_active_mode_keeps_both_bright_targets_ambiguous(self):
        cs=[candidate(40),candidate(140)]
        selected,info,_=disambiguate_glint(self.image([40,140]),cs,GlintConfig(),require_current=True)
        self.assertEqual(selected,cs);self.assertEqual(info['passing_candidates'],2)

if __name__=='__main__':unittest.main()
