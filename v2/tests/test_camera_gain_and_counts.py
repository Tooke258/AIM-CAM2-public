from pathlib import Path
from unittest.mock import patch
import json,sys,tempfile,unittest
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from tracking_counts import TrackingCounts
from camera_gain_control import CameraGainScope

class TrackingCountTests(unittest.TestCase):
    def test_publisher_tracks_without_usb_peer(self):
        from glint_result_stream import ResultPublisher
        with tempfile.TemporaryDirectory() as tmp:
            p=ResultPublisher(dict(enabled=False),Path(tmp)/'status.json',{})
            try:
                for i,(point,state) in enumerate([([100,120],'FINE'),(None,'COAST'),(None,'LOST'),([100,120],'ACQUIRING')]):
                    p.offer(dict(frame=i,pts=100+i*100,done_ns=101+i*100,raw_glint_center=point,current_association=point is not None,state=state))
                status=p.snapshot()
                self.assertEqual(status['tracking']['frames'],status['counters']['offered'])
                self.assertEqual((status['tracking']['selected_frames'],status['tracking']['missing_frames'],status['tracking']['loss_events']),(2,2,1))
            finally:closed=p.close()
            self.assertEqual(closed['tracking']['frames'],4)

    def test_coast_missing_and_loss_episodes_are_distinct(self):
        c=TrackingCounts()
        for p,s in [(None,'LOST'),([1,2],'ACQUIRING'),([1,2],'FINE'),(None,'COAST'),(None,'COAST'),(None,'LOST'),(None,'LOST'),([1,2],'ACQUIRING'),(None,'LOST'),([1,2],'FINE'),(None,'LOST')]:c.add(p,s)
        r=c.snapshot();self.assertEqual((r['frames'],r['selected_frames'],r['missing_frames']),(11,4,7))
        self.assertEqual((r['lost_frames'],r['loss_events'],r['max_missing_streak']),(5,2,4))
        self.assertAlmostEqual(r['selected_rate'],4/11)
    def test_every_new_capture_starts_at_zero(self):
        c=TrackingCounts();self.assertIsNone(c.snapshot()['selected_rate']);c.add([3,4],'FINE')
        self.assertEqual(TrackingCounts().snapshot()['frames'],0)

class FakeApi:
    schema='AX620E_ISP_V4.0.39'
    def __init__(self,_):
        self.old={'analog_gain':1024,'sensor_digital_gain':1024,'isp_gain':10568,'system_total_gain':10568,'sensor_total_analog_gain':1024,'shutter_us':2459,'hcg_lcg':2}
        self.state=dict(self.old);self.closed=False;self.fail=False
    def read(self):return dict(ae_enabled=0,manual_config=dict(self.state),exposure_status=dict(self.state))
    def begin(self,target):
        self.state.update(isp_gain=target,system_total_gain=target)
        if self.fail:raise RuntimeError('injected partial setup failure')
    def restore(self):self.state=dict(self.old)
    def close(self):self.closed=True

class GainScopeTests(unittest.TestCase):
    def make_scope(self):
        with patch('camera_gain_control.Path.read_text',return_value='AX620E_ISP_V4.0.39'):
            return CameraGainScope('/unused',api_factory=FakeApi)
    def test_gain_scope_verifies_and_restores_without_exposure_drift(self):
        s=self.make_scope();a=s.start();self.assertEqual(a['active']['isp_gain'],1024);self.assertEqual(a['active']['shutter_us'],2459)
        s.verify();a=s.close();self.assertTrue(a['verified']);self.assertEqual(a['restored']['isp_gain'],10568);self.assertTrue(s.api.closed)
        self.assertEqual(s.close(),a)
    def test_partial_setup_failure_still_restores(self):
        s=self.make_scope();s.api.fail=True
        with self.assertRaisesRegex(RuntimeError,'partial'):s.start()
        self.assertEqual(s.close()['restored']['isp_gain'],10568)
    def test_unknown_schema_never_starts(self):
        class Wrong(FakeApi):schema='unknown'
        with self.assertRaisesRegex(RuntimeError,'schema'):CameraGainScope('/unused',api_factory=Wrong)
