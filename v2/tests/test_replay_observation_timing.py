from pathlib import Path
import json,sys,tempfile,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from replay_observation_timing import replay

MS=1_000_000
class ReplayTimingTests(unittest.TestCase):
    def test_fixed_ticks_keep_aging_during_message_gap_and_missing_packet(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);wire=root/'wire.jsonl';solutions=root/'solutions.jsonl'
            events=[dict(event='hello',metadata=dict(session_id='s',clock=dict(clock_id='c'))),
                    dict(event='clock_exchange',receiver_ns=99*MS,network_rtt_ns=2*MS,offset_low_ns=99*MS,offset_high_ns=101*MS)]
            rows=[]
            for fid,read,ready,present in [(0,190,100,True),(1,240,150,False)]:
                events.append(dict(event='frame',frame_id=fid,read_ns=read*MS,receiver_ns=ready*MS,pixel=[1,2] if present else None,current_association=present))
                rows.append(dict(frame_id=fid,position_ready_pc_ns=ready*MS,candidate_available=present,reason='test',
                                 metric_valid=False,ball_center_valid=False,frame_pitch_timing_calibrated=False))
            wire.write_text(''.join(json.dumps(r)+'\n' for r in events),encoding='utf-8')
            solutions.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
            summary=replay(solutions,wire,root/'out',rate_hz=100)
            self.assertEqual(summary['frames'],2);self.assertEqual(summary['control_ticks'],6)
            self.assertEqual(summary['control_tick_age']['position_candidate']['max_upper_ms'],61)
            self.assertEqual(summary['last_output_phase_error_ms'],40)
            self.assertEqual(summary['accepted_observations']['qualified_position'],0)
            ticks=[json.loads(s) for s in (root/'out/timing.jsonl').read_text().splitlines() if json.loads(s)['event']=='control_tick']
            self.assertEqual([s['ages']['position_candidate']['frame_id'] for s in ticks],[0]*6)
            with self.assertRaises(FileExistsError):replay(solutions,wire,root/'out')

if __name__=='__main__':unittest.main()
