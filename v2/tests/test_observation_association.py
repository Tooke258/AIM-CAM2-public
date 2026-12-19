"""Association must resolve image evidence, never confidence alone or stale state."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from observation_association import associate_candidates
from track_video_bearing import proposals


def candidate(x,confidence=.8):return dict(center=[x,0.],confidence=confidence)


def refiner_for(results):
    def refine(gray,center,reference,model,adaptive_radius=False):return results[center[0]]
    return refine


def accepted(x,score=.8):
    return dict(center=[x,0.],candidates=[dict(score=score)],measurement_valid=False),dict(reason='provisional_current_boundary')


class Association(unittest.TestCase):
    def run_candidates(self,cs,results):
        return associate_candidates(None,cs,None,None,refiner=refiner_for(results))

    def test_valid_geometry_beats_higher_coarse_confidence(self):
        good=accepted(20.)
        fit,debug=self.run_candidates([candidate(0,.99),candidate(20,.4)],
            {0:(None,dict(reason='no_scale_supported_current_boundary')),20:good})
        self.assertIs(fit,good[0]);self.assertEqual(debug['association'],'unique_fine_consensus')

    def test_distinct_objects_are_not_selected_by_score(self):
        fit,debug=self.run_candidates([candidate(0),candidate(20)],{0:accepted(0,.99),20:accepted(20,.5)})
        self.assertIsNone(fit);self.assertEqual(debug['reason'],'multiple_supported_objects')

    def test_transitive_chain_does_not_form_one_object(self):
        cs=[candidate(x) for x in [0,20,40]]
        fit,debug=self.run_candidates(cs,{0:accepted(0),20:accepted(1.5),40:accepted(3)})
        self.assertIsNone(fit);self.assertEqual(debug['reason'],'multiple_supported_objects')

    def test_fine_ambiguity_vetoes_other_supported_fit(self):
        fit,debug=self.run_candidates([candidate(0),candidate(20)],
            {0:accepted(0),20:(None,dict(reason='ambiguous_scale_supported_boundaries'))})
        self.assertIsNone(fit);self.assertEqual(debug['reason'],'unresolved_coarse_association')

    def test_single_candidate_keeps_original_decision(self):
        for result in [accepted(0),(None,dict(reason='trough_width_unavailable'))]:
            fit,debug=self.run_candidates([candidate(0)],{0:result})
            self.assertIs(fit,result[0]);self.assertEqual(debug['reason'],result[1]['reason'])

    def test_missing_candidates_stay_missing(self):
        fit,debug=self.run_candidates([],{})
        self.assertIsNone(fit);self.assertEqual(debug['reason'],'no_coarse_candidate')

    def test_duplicate_proposals_use_fine_score(self):
        good=accepted(.5,.95)
        fit,debug=self.run_candidates([candidate(0,.99),candidate(20,.4)],{0:accepted(0,.7),20:good})
        self.assertIs(fit,good[0])

    def test_small_box_bounds_are_explicit(self):
        records=[dict(setting='test',candidates=[dict(box=[10,10,65,65],confidence=.9)])]
        self.assertEqual(proposals(records,[0,0,100,100]),[])
        self.assertEqual(len(proposals(records,[0,0,100,100],(30,130))),1)
        with self.assertRaises(ValueError):proposals(records,[0,0,100,100],(60,30))


if __name__=='__main__':unittest.main()
