"""Check that comparison statistics preserve missing observations and time pairing."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from comparison_metrics import aggregate,paired


def record(case,errors):
    return dict(case=case,frames=len(errors),input_sha256='same',series=[dict(frame=i,time_s=i/30,accepted=e is not None,error_mm=e) for i,e in enumerate(errors)])


class ComparisonSemantics(unittest.TestCase):
    def test_missing_baseline_is_not_perfect(self):
        old=record('a',[None,None]);new=record('a',[.1,.2]);self.assertIsNone(aggregate([old])['error_mm'])
        result=paired([old],[new]);self.assertEqual(result['common_frames'],0);self.assertIsNone(result['pooled']['reduction_fraction'])
    def test_only_same_accepted_frames(self):
        result=paired([record('a',[10,None,4])],[record('a',[1,100,2])]);self.assertEqual(result['common_frames'],2)
        self.assertAlmostEqual(result['old_error_mm']['mean'],7);self.assertAlmostEqual(result['new_error_mm']['mean'],1.5)
    def test_equal_case_and_pooled_are_distinct(self):
        result=paired([record('a',[10,10]),record('b',[2])],[record('a',[1,1]),record('b',[1])])
        self.assertAlmostEqual(result['old_error_mm']['mean'],22/3);self.assertAlmostEqual(result['case_balanced']['old_mean_mm'],6)
    def test_reject_different_inputs_or_time(self):
        old=record('a',[1]);new=record('a',[.1]);new['input_sha256']='different'
        with self.assertRaises(ValueError):paired([old],[new])
        new['input_sha256']='same';new['series'][0]['time_s']=.1
        with self.assertRaises(ValueError):paired([old],[new])


if __name__=='__main__':unittest.main()
