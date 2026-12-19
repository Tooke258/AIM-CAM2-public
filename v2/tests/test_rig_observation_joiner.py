from pathlib import Path
import sys,json,math,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from controller_pitch_reference import ControllerPitchReference
from static_glint_rig_candidate import StaticGlintRigCandidate
from rig_observation_joiner import RigObservationJoiner


class Bearing:
    def estimate(self,point):return dict(estimate_available=True,alpha_x_deg=0.)


class JoinerTests(unittest.TestCase):
    def setUp(self):
        p=Path(__file__).resolve().parents[1]/'configs'
        self.j=RigObservationJoiner(Bearing(),ControllerPitchReference(json.loads((p/'cboard-horizontal-reference-20261203.json').read_text()),nominal_sign=1),StaticGlintRigCandidate(p/'tv-aim-static-candidate-20261203.json'))
        self.frame=dict(frame_id=1,read_ns=1_000_000_000,pixel=[966,609],current_association=True,prediction_used=False)
        self.c=dict(pc_receive_ns=895_000_000,angle_rad=-.037,enabled=True,feedback_ok=True,fault=0)

    def test_device_minus_pc_clock_and_zero_reference(self):
        out=self.j.solve(self.frame,[self.c],[99_000_000,101_000_000],reference_epoch_confirmed=True)
        self.assertTrue(out['candidate_available']);self.assertEqual(out['candidate_theta_rad'],0)
        self.assertEqual(out['controller_age_interval_ms'],[4.,6.])
        self.assertAlmostEqual(out['candidate_position_mm'],99)
        self.assertFalse(out['metric_valid']);self.assertFalse(out['ball_center_valid'])

    def test_future_snapshot_not_used(self):
        c=self.c|dict(pc_receive_ns=900_000_000)
        out=self.j.solve(self.frame,[c],[99_000_000,101_000_000],reference_epoch_confirmed=True)
        self.assertFalse(out['candidate_available'])

    def test_stale_missing_clock_and_reset_rejected(self):
        for samples,clock,epoch in [([self.c|dict(pc_receive_ns=0)],[99_000_000,101_000_000],True),([self.c],None,True),([self.c],[99_000_000,101_000_000],False),([self.c],[0,100_000_000],True)]:
            self.assertFalse(self.j.solve(self.frame,samples,clock,reference_epoch_confirmed=epoch)['candidate_available'])

    def test_disabled_missing_pixel_and_prediction_rejected(self):
        for frame,c in [(self.frame,self.c|dict(enabled=False)),(self.frame|dict(pixel=None),self.c),(self.frame|dict(prediction_used=True),self.c)]:
            self.assertFalse(self.j.solve(frame,[c],[99_000_000,101_000_000],reference_epoch_confirmed=True)['candidate_available'])


if __name__=='__main__':unittest.main()
