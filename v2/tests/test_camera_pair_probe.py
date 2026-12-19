from pathlib import Path
import sys,tempfile,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from camera_pair_probe import CameraPairProbe,INDEX,MARKS,decompose_pair_gap


class Clock:
    def __init__(self):self.now=1000000
    def __call__(self):self.now+=1000;return self.now


class PairProbeTests(unittest.TestCase):
    def pair(self,probe,clock,pause_first=0,pause_close=0):
        probe.begin();probe.mark('first_enter');start=clock();clock.now+=pause_first;end=clock()
        probe.sdk('first',start,end);probe.mark('first_return');probe.mark('first_close_begin')
        clock.now+=pause_close;probe.mark('first_close_end');probe.mark('second_enter')
        start=clock();end=clock();probe.sdk('second',start,end)
        for name in ['second_return','roi_begin','roi_end','second_close_begin','second_close_end']:probe.mark(name)
        probe.finish()

    def test_long_first_sdk_read_is_partitioned_without_misattributing_release(self):
        clock=Clock();probe=CameraPairProbe(2,clock=clock,cpu_clock=clock)
        self.pair(probe,clock);self.pair(probe,clock,pause_first=33000000)
        gap=decompose_pair_gap(*probe.data)
        self.assertEqual(sum(gap['stages_ns'].values()),gap['selected_interval_ns'])
        self.assertGreater(gap['stages_ns']['first_sdk_return'],33000000)
        self.assertLess(gap['stages_ns']['first_close_end'],10000)

    def test_release_stall_and_between_frame_work_are_separate(self):
        clock=Clock();probe=CameraPairProbe(2,clock=clock,cpu_clock=clock)
        self.pair(probe,clock);clock.now+=20000000;self.pair(probe,clock,pause_close=15000000)
        gap=decompose_pair_gap(*probe.data)
        self.assertGreater(gap['stages_ns']['current_entry'],20000000)
        self.assertGreater(gap['stages_ns']['first_close_end'],15000000)
        self.assertLess(gap['stages_ns']['first_sdk_return'],10000)

    def test_capacity_and_post_capture_save_preserve_partial_pair(self):
        clock=Clock();probe=CameraPairProbe(2,clock=clock,cpu_clock=clock)
        self.pair(probe,clock);probe.begin();probe.mark('first_enter')
        with tempfile.TemporaryDirectory() as tmp:
            probe.save(tmp);stored=np.load(Path(tmp)/'camera-pairs.npy',allow_pickle=False)
            self.assertEqual(stored.shape[0],2);np.testing.assert_array_equal(stored,probe.data)
            probe.save(tmp)  # idempotent cleanup, no overwrite
        probe.row=None;probe.count=2
        with self.assertRaisesRegex(RuntimeError,'capacity'):probe.begin()

    def test_incomplete_or_nonmonotonic_sdk_events_rejected(self):
        clock=Clock();probe=CameraPairProbe(2,clock=clock,cpu_clock=clock)
        probe.begin()
        with self.assertRaises(ValueError):probe.sdk('first',20,10)
        with self.assertRaises(ValueError):decompose_pair_gap(probe.data[0],probe.data[1])


if __name__=='__main__':unittest.main()
