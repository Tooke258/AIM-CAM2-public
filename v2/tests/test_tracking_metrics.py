"""Metric semantics: prediction must not count as a successful image observation."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from evaluate_tracking import evaluate


class MetricsTest(unittest.TestCase):
    def fixture(self):
        rows, truth=[],[]
        for i in range(5):
            rows.append(dict(frame=str(i),time_s=str(i/30),center_x='0',center_y='0',accepted='1',
                             prediction_valid='1',vx_px_s='10',vy_px_s='0',ax_px_s2='0',ay_px_s2='0',
                             next_x='0',next_y='0',prediction_time_s=str((i+1)/30)))
            truth.append(dict(frame=str(i),time_s=str(i/30),x='0',y='0',visible='1',arc_degrees='360',
                              derivative_valid='1',vx='10',vy='0',ax='0',ay='0',next_x='0',next_y='0'))
        return rows,truth

    def test_observation_coverage_errors_and_recovery(self):
        rows,truth=self.fixture()
        rows[0]['prediction_valid']='0'
        truth[1]['visible']='0';truth[1]['arc_degrees']='0';rows[1]['accepted']='0'
        rows[2]['center_x']='10'
        rows[3]['accepted']='0'
        report=evaluate(rows,truth,warmup=0)
        self.assertEqual(report['visible_observation_rate'],3/4)
        self.assertEqual(report['accurate_visible_observation_rate'],2/4)
        self.assertEqual(report['accurate_valid_output_rate'],3/5)
        self.assertEqual(report['inaccurate_accepted_frames'],1)
        self.assertEqual(report['accepted_position_error_px']['max'],10)
        self.assertEqual(report['hidden_accepted_frames'],0)
        self.assertEqual(report['reacquisition'][0]['delay_frames'],2)
        self.assertEqual(report['longest_without_accurate_observation_frames'],3)

    def test_hidden_acceptance_and_timestamp_mismatch(self):
        rows,truth=self.fixture()
        truth[1]['visible']='0';truth[1]['arc_degrees']='0'
        self.assertEqual(evaluate(rows,truth)['hidden_accepted_frames'],1)
        truth[2]['time_s']='100'
        with self.assertRaisesRegex(ValueError,'timestamp mismatch'):
            evaluate(rows,truth)

    def test_coverage_and_heading_denominators(self):
        rows,truth=self.fixture()
        for r in rows:r['prediction_valid']='0'
        report=evaluate(rows,truth,warmup=0)
        self.assertIsNone(report['velocity_vector_error_px_s'])
        self.assertEqual(report['accurate_valid_output_rate'],0)
        rows[0]['prediction_valid']='1';rows[0]['vx_px_s']='-10'
        report=evaluate(rows,truth,warmup=0)
        self.assertEqual(report['heading_error_deg']['max'],180)

    def test_position_success_does_not_hide_dynamic_settling(self):
        rows,truth=self.fixture()
        for i in range(5,10):
            row=dict(rows[-1],frame=str(i),time_s=str(i/30),prediction_time_s=str((i+1)/30))
            gt=dict(truth[-1],frame=str(i),time_s=str(i/30))
            rows.append(row);truth.append(gt)
        truth[1]['derivative_valid']='0'
        rows[2]['vx_px_s']='-10';rows[3]['vx_px_s']='-10'
        result=evaluate(rows,truth,warmup=0)
        self.assertEqual(result['accurate_visible_observation_rate'],1)
        self.assertEqual(result['velocity_settling_after_events'][0]['settling']['delay_frames'],3)

    def test_prediction_includes_the_turning_event(self):
        rows,truth=self.fixture()
        truth[2]['derivative_valid']='0';rows[2]['next_x']='9'
        report=evaluate(rows,truth,warmup=0)
        self.assertEqual(report['velocity_vector_error_px_s']['n'],4)
        self.assertEqual(report['next_position_error_px']['n'],5)
        self.assertEqual(report['next_position_error_px']['max'],9)


if __name__=='__main__':unittest.main()
