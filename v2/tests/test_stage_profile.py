import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from stage_profile import StageProfile


class StageProfileTests(unittest.TestCase):
    def test_nested_or_repeated_stages_keep_cpu_wall_and_count(self):
        p=StageProfile(snapshot=lambda:{})
        p.begin(7)
        p.record('glint',(0,0),(10000000,3000000))
        p.record('glint',(10000000,3000000),(15000000,5000000))
        row=p.finish()['stages']['glint']
        self.assertEqual(row,dict(wall_ms=15.,thread_cpu_ms=5.,wall_minus_thread_cpu_ms=10.,calls=2))
    def test_thread_counter_deltas_and_independent_frame_records(self):
        snapshots=iter([dict(minor_faults=4,sched_runqueue_ns=10),dict(minor_faults=8,sched_runqueue_ns=40),{},{}])
        p=StageProfile(snapshot=lambda:next(snapshots));p.begin(1)
        p.record('work',(0,0),(1000000,800000));a=p.finish()
        p.begin(2);p.record('work',(0,0),(2000000,1000000));b=p.finish()
        self.assertEqual(a['thread_counters'],dict(minor_faults=4,sched_runqueue_ns=30))
        self.assertEqual(a['stages']['work']['wall_ms'],1.)
        self.assertEqual(b['stages']['work']['wall_ms'],2.)
    def test_clock_uncertainty_is_not_silently_clamped_to_zero(self):
        p=StageProfile(snapshot=lambda:{});p.begin(1)
        p.record('tiny',(0,0),(100,120))
        self.assertLess(p.finish()['stages']['tiny']['wall_minus_thread_cpu_ms'],0)
