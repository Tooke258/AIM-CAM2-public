from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from result_latency import cross_clock_interval_ms,position_latency


class LatencyTests(unittest.TestCase):
    def test_device_minus_pc_offset_and_segment_identity(self):
        frame=dict(read_ns=1_100_000_000,result_ns=1_108_000_000,send_ns=1_110_000_000,receiver_ns=1_012_000_000)
        out=position_latency(frame,callback_entry_ns=1_012_100_000,solve_begin_ns=1_012_400_000,position_ready_ns=1_013_000_000,offset_bounds=[99_000_000,101_000_000])
        self.assertEqual(out['read_to_position_ready']['lower_ms'],12)
        self.assertEqual(out['read_to_position_ready']['upper_ms'],14)
        self.assertAlmostEqual(out['pc_joint_solve_ms'],.6)
        self.assertAlmostEqual(out['cam_read_to_send_encode_ms']+out['send_encode_to_pc_receive']['midpoint_estimate_ms']+out['pc_receive_to_position_ready_ms'],out['read_to_position_ready']['midpoint_estimate_ms'])

    def test_uncertain_negative_bound_is_not_clamped(self):
        out=cross_clock_interval_ms(100_000_000,1_000_000,98_000_000,100_000_000)
        self.assertEqual(out['lower_ms'],-1);self.assertEqual(out['upper_ms'],1)

    def test_missing_clock_and_invalid_order(self):
        f=dict(read_ns=10,result_ns=20,send_ns=30,receiver_ns=40)
        out=position_latency(f,callback_entry_ns=41,solve_begin_ns=42,position_ready_ns=43,offset_bounds=None)
        self.assertIsNone(out['read_to_position_ready'])
        with self.assertRaises(ValueError):cross_clock_interval_ms(1,2,10,9)
        with self.assertRaises(ValueError):position_latency(f,callback_entry_ns=39,solve_begin_ns=42,position_ready_ns=43,offset_bounds=None)


if __name__=='__main__':unittest.main()
