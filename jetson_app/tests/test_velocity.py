import math
from pathlib import Path
import random
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from velocity import RailVelocity,validate_velocity_config


class VelocityTests(unittest.TestCase):
    def update(self, estimator, i, t, x, key='one', valid=True):
        return estimator.update(key,i,t,x,valid=valid,clock_id='camera-monotonic')

    def test_constant_position_and_warmup(self):
        e=RailVelocity()
        for i in range(5):
            r=self.update(e,i,i*33_333_333,10.)
            self.assertEqual(r['velocity_candidate_available'],i>=1)
            self.assertEqual(r['velocity_quality'],'fitted' if i==4 else 'preliminary' if i>=1 else 'unavailable')
        self.assertAlmostEqual(r['velocity_candidate_mm_s'],0.,places=12)
        self.assertFalse(r['velocity_metric_valid'])

    def test_constant_velocity_with_irregular_times_and_large_clock_origin(self):
        e=RailVelocity();base=9_000_000_000_000_000_000
        t=0
        for i,delta in enumerate([0,27_000_000,39_000_000,31_000_000,36_000_000,29_000_000,34_000_000]):
            t+=delta;r=self.update(e,i,base+t,50.-12.5*t/1e9)
            if i>=4:
                self.assertAlmostEqual(r['velocity_candidate_mm_s'],-12.5,places=9)
                self.assertAlmostEqual(r['velocity_raw_mm_s'],-12.5,places=9)
                self.assertEqual(r['velocity_timestamp_ns'],base+t)

    def test_acceleration_is_differentiated_at_latest_frame(self):
        e=RailVelocity()
        for i in range(30):
            t=i/30;x=15.+7.*t+40.*t*t/2
            r=self.update(e,i,round(t*1e9),x)
            if i>=4:self.assertAlmostEqual(r['velocity_candidate_mm_s'],7.+40.*t,places=5)

    def test_duplicate_is_not_another_measurement(self):
        e=RailVelocity()
        for i in range(5):r=self.update(e,i,i*33_333_333,float(i))
        repeated=self.update(e,4,4*33_333_333,4.)
        self.assertEqual(r,repeated);self.assertEqual(len(e.rows),5)
        conflict=self.update(e,4,4*33_333_333,40.)
        self.assertFalse(conflict['velocity_candidate_available']);self.assertEqual(len(e.rows),0)

    def test_missing_gap_and_epoch_reset_warmup(self):
        for kind in ('missing','gap','epoch'):
            e=RailVelocity()
            for i in range(5):self.update(e,i,i*33_333_333,float(i))
            if kind=='missing':
                r=self.update(e,5,5*33_333_333,None,valid=False)
                self.assertIsNone(r['velocity_candidate_mm_s'])
                r=self.update(e,6,6*33_333_333,6.)
            elif kind=='gap':r=self.update(e,5,500_000_000,6.)
            else:r=self.update(e,0,0,6.,key='two')
            self.assertFalse(r['velocity_candidate_available']);self.assertEqual(r['velocity_sample_count'],1)
            self.assertIsNone(r['velocity_raw_mm_s'])

    def test_two_real_points_provide_interval_average_not_fake_fit(self):
        e=RailVelocity();self.update(e,0,0,20.)
        r=self.update(e,1,40_000_000,21.)
        self.assertEqual(r['velocity_quality'],'preliminary')
        self.assertEqual(r['velocity_candidate_mm_s'],25.)
        self.assertEqual(r['velocity_effective_timestamp_ns'],20_000_000)
        self.assertEqual(r['velocity_sample_count'],2)
        self.assertIsNone(r['velocity_fit_std_mm_s'])

    def test_two_missing_frames_preserve_real_window_and_resume_immediately(self):
        e=RailVelocity()
        for i in range(5):self.update(e,i,i*33_333_333,float(i))
        for i in (5,6):
            r=e.update('one',i,i*33_333_333,None,valid=False,soft_missing=True)
            self.assertFalse(r['velocity_candidate_available'])
            self.assertIsNone(r['velocity_candidate_mm_s'])
            self.assertTrue(r['velocity_prediction_available'])
            self.assertEqual(r['velocity_sample_count'],5)
            self.assertAlmostEqual(r['velocity_predicted_mm_s'],30.,places=5)
        r=self.update(e,7,7*33_333_333,7.)
        self.assertEqual(r['velocity_quality'],'fitted')
        self.assertAlmostEqual(r['velocity_candidate_mm_s'],30.,places=5)
        self.assertEqual(r['velocity_sample_count'],5)
        self.assertFalse(r['velocity_prediction_available'])

    def test_third_visual_miss_expires_history_and_prediction(self):
        e=RailVelocity()
        for i in range(5):self.update(e,i,i*33_333_333,float(i))
        for i in (5,6,7):r=e.update('one',i,i*33_333_333,None,valid=False,soft_missing=True)
        self.assertFalse(r['velocity_prediction_available']);self.assertEqual(len(e.rows),0)
        r=self.update(e,8,8*33_333_333,8.)
        self.assertFalse(r['velocity_candidate_available'])
        r=self.update(e,9,9*33_333_333,9.)
        self.assertEqual(r['velocity_quality'],'preliminary')

    def test_prediction_horizon_and_reference_changes_are_hard_limits(self):
        e=RailVelocity({'prediction_horizon_ms':20.})
        for i in range(5):self.update(e,i,i*33_333_333,float(i))
        r=e.update('one',5,5*33_333_333,None,valid=False,soft_missing=True)
        self.assertFalse(r['velocity_prediction_available'])
        r=e.update('new-reference',6,6*33_333_333,None,valid=False,soft_missing=True)
        self.assertFalse(r['velocity_prediction_available']);self.assertEqual(len(e.rows),0)

    def test_repeated_missing_frame_does_not_exhaust_gap_budget(self):
        e=RailVelocity()
        for i in range(5):self.update(e,i,i*33_333_333,float(i))
        r=e.update('one',5,5*33_333_333,None,valid=False,soft_missing=True)
        for _ in range(10):self.assertEqual(r,e.update('one',5,5*33_333_333,None,valid=False,soft_missing=True))
        self.assertEqual(e.missing_count,1);self.assertEqual(len(e.rows),5)

    def test_reversed_and_too_close_time_rejected(self):
        for stamp in (0,100_000,1_000_000):
            e=RailVelocity();self.update(e,0,1_000_000,1.)
            r=self.update(e,1,stamp,2.)
            self.assertFalse(r['velocity_candidate_available']);self.assertEqual(len(e.rows),0)

    def test_nonconsecutive_frame_ids_use_actual_time(self):
        e=RailVelocity()
        for i,t in zip((0,1,3,4,6),(0.,.033,.100,.133,.200)):
            r=self.update(e,i,round(t*1e9),20+10*t)
        self.assertTrue(r['velocity_candidate_available'])
        self.assertAlmostEqual(r['velocity_candidate_mm_s'],10.,places=9)

    def test_nan_and_invalid_configuration_rejected(self):
        for x in (math.nan,math.inf,True):
            r=self.update(RailVelocity(),0,0,x)
            self.assertFalse(r['velocity_candidate_available'])
        for c in ({'window_size':2},{'min_samples':2},{'window_size':True},{'max_gap_ms':math.nan},{'max_gap_ms':.1}):
            with self.assertRaises(ValueError):validate_velocity_config(c)

    def test_smoothing_reduces_white_position_noise_vs_difference(self):
        rng=random.Random(258);e=RailVelocity();raw=[];fit=[]
        for i in range(1000):
            r=self.update(e,i,round(i/30*1e9),30+8*i/30+rng.gauss(0,.04))
            if r['velocity_candidate_available']:
                raw.append((r['velocity_raw_mm_s']-8)**2);fit.append((r['velocity_candidate_mm_s']-8)**2)
        self.assertLess(sum(fit),sum(raw))

    def test_damped_reversal_remains_signed_without_target_deadband(self):
        for fps in (30,60):
            e=RailVelocity();errors=[];positive=negative=False
            for i in range(8*fps):
                t=i/fps;a=5*math.exp(-.4*t);w=2*math.pi*.7
                x=100+a*math.cos(w*t);truth=a*(-.4*math.cos(w*t)-w*math.sin(w*t))
                r=self.update(e,i,round(t*1e9),x)
                if r['velocity_candidate_available']:
                    v=r['velocity_candidate_mm_s'];errors.append((v-truth)**2)
                    positive|=v>0;negative|=v<0
            self.assertTrue(positive and negative)
            self.assertLess(math.sqrt(sum(errors)/len(errors)),1.)


if __name__=='__main__':unittest.main()
