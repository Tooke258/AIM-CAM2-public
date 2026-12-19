from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from observation_timing import ObservationTiming

MS=1_000_000
class TimingTests(unittest.TestCase):
    def make(self):return ObservationTiming(session_id='s',device_clock_id='c',reference_pc_ns=100*MS,rate_hz=100)
    def observe(self,t,fid,read,now,*,pixel=True,candidate=True,qualified=False,bounds=(99*MS,101*MS),exchange=None):
        f=dict(frame_id=fid,read_ns=read*MS,pixel=[1,2] if pixel else None,current_association=pixel,prediction_used=False)
        s=dict(frame_id=fid,candidate_available=candidate,metric_valid=qualified,ball_center_valid=qualified,frame_pitch_timing_calibrated=qualified)
        return t.observe(f,s,ready_pc_ns=now*MS,offset_bounds=bounds,exchange_pc_ns=now*MS if exchange is None else exchange,
                         session_id='s',device_clock_id='c')
    def test_missing_frame_and_tick_do_not_refresh_valid_observation(self):
        t=self.make();self.observe(t,0,190,100)
        out=self.observe(t,1,200,110,pixel=False,candidate=False)
        self.assertEqual(out['last_packet_read_to_output_ms']['midpoint_estimate_ms'],10)
        self.assertEqual(out['ages']['position_candidate']['age_midpoint_estimate_ms'],20)
        a=t.tick(150*MS)['ages']['position_candidate']
        self.assertEqual(a['frame_id'],0);self.assertEqual([a['age_lower_ms'],a['age_upper_ms']],[59,61])
    def test_stale_pitch_does_not_refresh_position_but_pixel_can_advance(self):
        t=self.make();self.observe(t,0,190,100)
        out=self.observe(t,1,200,110,candidate=False)
        self.assertEqual(out['ages']['current_pixel']['frame_id'],1)
        self.assertEqual(out['ages']['position_candidate']['frame_id'],0)
    def test_diagnostic_candidate_does_not_become_qualified(self):
        t=self.make();out=self.observe(t,0,190,100)
        self.assertIsNone(out['ages']['qualified_position'])
        self.assertIsNotNone(out['ages']['position_candidate'])
        out=self.observe(t,1,200,110,qualified=True)
        self.assertEqual(out['ages']['qualified_position']['frame_id'],1)
    def test_missing_stale_and_future_clock_mappings_cannot_refresh(self):
        t=self.make();self.observe(t,0,190,100)
        for fid,kwargs in [(1,dict(bounds=None)),(2,dict(exchange=0)),(3,dict(exchange=5000*MS))]:
            self.observe(t,fid,190+fid*10,4000+fid,**kwargs)
        self.assertEqual(t.tick(4010*MS)['ages']['position_candidate']['frame_id'],0)
    def test_clock_update_does_not_retimestamp_previous_measurement(self):
        t=self.make();self.observe(t,0,190,100)
        self.observe(t,1,200,110,pixel=False,candidate=False,bounds=(50*MS,52*MS))
        self.assertEqual(t.tick(120*MS)['ages']['position_candidate']['age_midpoint_estimate_ms'],30)
    def test_fixed_grid_keeps_gaps_and_phase_is_not_reset(self):
        t=self.make();self.observe(t,0,190,100)
        a=self.observe(t,3,220,140)
        self.assertEqual(a['last_output_phase_error_ms'],10)
        self.assertEqual(a['last_output_interval_ms'],40)
        b=self.observe(t,4,230,145)
        self.assertEqual(b['last_output_phase_error_ms'],5)
        self.assertEqual(b['last_output_interval_ms'],5)
    def test_out_of_order_host_device_and_session_are_rejected(self):
        t=self.make();self.observe(t,0,190,100)
        with self.assertRaises(ValueError):t.tick(99*MS)
        with self.assertRaises(ValueError):self.observe(t,0,200,110)
        with self.assertRaises(ValueError):self.observe(t,1,180,110)
        with self.assertRaises(ValueError):
            t.observe(dict(frame_id=1,read_ns=200*MS),dict(frame_id=1),ready_pc_ns=110*MS,
                      offset_bounds=None,exchange_pc_ns=None,session_id='reboot',device_clock_id='c')
        self.assertIsNone(self.make().tick(100*MS)['ages']['position_candidate'])
    def test_uncertainty_overlapping_zero_is_visible_not_clamped(self):
        t=self.make();out=self.observe(t,0,200,100)
        age=out['ages']['position_candidate']
        self.assertEqual((age['age_lower_ms'],age['age_upper_ms']),(-1,1))
    def test_definitely_future_read_does_not_replace_history(self):
        t=self.make();self.observe(t,0,190,100)
        out=self.observe(t,1,250,110)
        self.assertEqual(out['clock_mapping_reason'],'mapped read definitely in future')
        self.assertEqual(out['ages']['position_candidate']['frame_id'],0)
    def test_prediction_does_not_refresh_measurement_age(self):
        t=self.make();self.observe(t,0,190,100)
        out=t.observe(dict(frame_id=1,read_ns=200*MS,pixel=[1,2],current_association=True,prediction_used=True),
            dict(frame_id=1,candidate_available=True,metric_valid=True,ball_center_valid=True,frame_pitch_timing_calibrated=True),
            ready_pc_ns=110*MS,offset_bounds=[99*MS,101*MS],exchange_pc_ns=110*MS,session_id='s',device_clock_id='c')
        self.assertEqual(out['ages']['current_pixel']['frame_id'],0)
        self.assertIsNone(out['ages']['qualified_position'])

if __name__=='__main__':unittest.main()
