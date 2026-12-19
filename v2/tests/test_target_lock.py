from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from target_lock import TargetLock


def candidate(x=100,y=100,confidence=.7):
    return dict(center=[x,y],box=[x-40,y-40,x+40,y+40],confidence=confidence)


class LockTests(unittest.TestCase):
    def test_coarse_continuity_does_not_fabricate_precise_centers(self):
        tracker=TargetLock();first=tracker.step(0,[candidate()],fine_center=[101,100])
        self.assertEqual(first['state'],'FINE')
        row=tracker.step(.033,[candidate(103)])
        self.assertEqual(row['state'],'COARSE');self.assertTrue(row['target_locked'])
        self.assertIsNone(row['precise_center']);self.assertFalse(row['precise_center_available'])
        self.assertFalse(row['angle_valid'])

    def test_ambiguity_never_uses_highest_confidence_shortcut(self):
        tracker=TargetLock();tracker.step(0,[candidate()],fine_center=[100,100])
        row=tracker.step(.033,[candidate(103),candidate(110,confidence=.99)])
        self.assertEqual(row['state'],'COAST');self.assertFalse(row['current_target_observed'])
        self.assertIsNone(row['coarse_center']);self.assertIsNone(row['precise_center'])

    def test_isolated_motion_match_can_reject_a_higher_confidence_proposal(self):
        tracker=TargetLock();tracker.step(0,[candidate()],fine_center=[100,100])
        row=tracker.step(.033,[candidate(103,confidence=.5),candidate(130,confidence=.99)])
        self.assertEqual(row['state'],'COARSE');self.assertEqual(row['coarse_center'],[103.,100.])
        self.assertEqual(row['reason'],'unique_motion_consistent_current_detection')

    def test_prediction_expires_and_cannot_be_a_lock(self):
        tracker=TargetLock();tracker.step(0,[candidate()],fine_center=[100,100])
        row=tracker.step(.033,[]);self.assertEqual(row['state'],'COAST')
        self.assertFalse(row['target_locked']);self.assertIsNotNone(row['predicted_center'])
        row=tracker.step(.2,[]);self.assertEqual(row['state'],'LOST');self.assertIsNone(row['predicted_center'])

    def test_three_hits_before_coarse_only_acquisition_and_reacquisition(self):
        tracker=TargetLock()
        self.assertEqual(tracker.step(0,[candidate()])['state'],'ACQUIRING')
        self.assertEqual(tracker.step(.033,[candidate()])['state'],'ACQUIRING')
        self.assertEqual(tracker.step(.066,[candidate()])['state'],'COARSE')
        tracker.step(.4,[])
        self.assertEqual(tracker.step(.433,[candidate(700)])['state'],'ACQUIRING')

    def test_unknown_geometry_cannot_initialize_a_coarse_only_target(self):
        row=TargetLock().step(0,[candidate()],geometry_known=False)
        self.assertEqual(row['state'],'LOST')

    def test_foreign_jump_and_out_of_order_clock_are_rejected(self):
        tracker=TargetLock();tracker.step(0,[candidate()],fine_center=[100,100])
        row=tracker.step(.033,[candidate(900)])
        self.assertFalse(row['current_target_observed'])
        with self.assertRaises(ValueError):tracker.step(.033,[])

    def test_fine_fit_cannot_override_a_foreign_target_jump(self):
        tracker=TargetLock();tracker.step(0,[candidate()],fine_center=[100,100])
        row=tracker.step(.033,[candidate(900)],fine_center=[900,100])
        self.assertFalse(row['current_target_observed'])


if __name__=='__main__':unittest.main()
