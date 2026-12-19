"""Independent synthetic geometry and refusal tests; no hardware calibration truth."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from dynamic_scale_reference import DynamicScaleReference,FLAGS
from rail_observation_pipeline import RailObservationPipeline
from replay_dynamic_rail import adapt_observation
from test_rail_spatial import config,independent_project


def surface():
    context=dict(image_size=[1920,1080],coordinate_space='delivered_raw_pixels',
                 optics_state_id='numerical_fixture',geometry_id='fixture_rail',sensor_roi_px=[0,0,1920,1080])
    intervals=[[[[.48+.1*i+.04*j,.52+.1*i+.04*j],[.50+.1*i+.04*j,.54+.1*i+.04*j]] for i in range(2)] for j in range(2)]
    return dict(format_version=1,kind='position_pitch_scale_grid',reference_id='numerical_fixture',synthetic_only=False,
        edge_pair_id='white_trough_outer_edges',context=context,qualification={k:True for k in FLAGS},
        s_m=[-.08,.08],pitch_rad=[-.6,.6],diameter_ratio_intervals=intervals,
        evidence=[['independent_fixture_00','independent_fixture_01'],['independent_fixture_10','independent_fixture_11']],
        validated_cells=[[True]],max_s_gap_m=.17,max_pitch_gap_rad=1.3)


def reference():
    return dict(valid=True,edge_pair_id='white_trough_outer_edges',
                top=dict(coefficients=[0.,490.]),bottom=dict(coefficients=[0.,590.]),x_coverage=[0,1919])


def expected_diameters(s,pitch):
    minor=.5+.1*(s+.08)/.16+.04*(pitch+.6)/1.2
    return [100*minor,100*(minor+.02)]


def fixture_config():
    c=config();c['rail']['pitch_source']='samples';c['geometry_id']='fixture_rail'
    # Artificial flags only to exercise interface branches in a numerical test.
    c['synthetic_only']=False;c['qualification']={k:True for k in c['qualification']}
    c['camera']['distortion']=[0.,0.,0.,0.,0.]
    return c


def clock():return dict(clock_id='fixture_clock',timestamp_reference='exposure',exposure_timestamp_valid=True)


def poses(times=(0,33000000,66000000),angles=(0.,.2,-.2)):
    return dict(clock_id='fixture_clock',angle_reference='relative_to_configured_camera_rail_zero',
                samples=[dict(timestamp_ns=t,pitch_rad=a,valid=True,reference_valid=True) for t,a in zip(times,angles)])


def observation(s=.03,pitch=0.,stamp=0):
    import cv2
    rot,_=cv2.Rodrigues(np.array([0.,pitch,0.]))
    point=np.array([0.,0.,.2])+rot@np.array([s,0.,0.])
    center=independent_project(point,fixture_config()).tolist()
    return dict(frame=stamp,timestamp_ns=stamp,center=center,
        ellipse=dict(center=center,diameters=expected_diameters(s,pitch),angle_deg=0.),reference=reference(),
        center_projection_qualified=True)


class ScaleSurface(unittest.TestCase):
    def evaluate(self,c=None,s=0.,angle=0.,diameters=None):
        c=surface() if c is None else c
        e=dict(center=[960.,540.],diameters=diameters or [57.,59.])
        return DynamicScaleReference(c).evaluate(s,angle,e,c['context'],reference())

    def test_bilinear_envelope_uses_both_axes(self):
        r=self.evaluate();self.assertTrue(r['consistent'])
        np.testing.assert_allclose(r['expected_scale_intervals'],[[.55,.59],[.57,.61]],atol=1e-12)
        r=self.evaluate(s=.08,angle=.6,diameters=[64.,66.]);self.assertTrue(r['consistent'])
        self.assertEqual(len(r['evidence']),4);self.assertIsNone(r['probability'])

    def test_no_extrapolation(self):
        for s,p in [(.081,0.),(0.,.601),(-.081,0.)]:
            self.assertEqual(self.evaluate(s=s,angle=p)['reason'],'outside_position_pitch_coverage')

    def test_unreviewed_cells_and_large_gaps_rejected(self):
        c=surface();c['validated_cells']=[[False]]
        self.assertEqual(self.evaluate(c)['reason'],'unvalidated_position_pitch_cell')
        c=surface();c['max_s_gap_m']=.1
        self.assertEqual(self.evaluate(c)['reason'],'unvalidated_position_pitch_gap')

    def test_scale_and_context_rejected(self):
        self.assertEqual(self.evaluate(diameters=[40.,42.])['reason'],'scale_mismatch')
        c=surface();r=DynamicScaleReference(c).evaluate(0.,0.,None,c['context']|dict(optics_state_id='different'),reference())
        self.assertEqual(r['reason'],'scale_context_mismatch')

    def test_unreviewed_and_synthetic_cannot_qualify_reference(self):
        c=surface();c['qualification']['pose_coverage_validated']=False
        self.assertFalse(self.evaluate(c)['reference_qualified'])
        c=surface();c['synthetic_only']=True;r=self.evaluate(c)
        self.assertTrue(r['consistent']);self.assertFalse(r['reference_qualified'])

    def test_missing_evidence_and_bad_bounds_are_errors(self):
        c=surface();c['evidence'][0][0]=''
        with self.assertRaises(ValueError):DynamicScaleReference(c)
        c=surface();c['diameter_ratio_intervals'][0][0][0]=[.6,.4]
        with self.assertRaises(ValueError):DynamicScaleReference(c)


class Pipeline(unittest.TestCase):
    def pipeline(self,c=None,scale=None,timing=None,data=None):
        return RailObservationPipeline(c or fixture_config(),scale or surface(),surface()['context'],
            timing or clock(),data if data is not None else poses())

    def test_fixed_rail_coordinate_is_preserved_while_pitch_and_pixel_change(self):
        pipeline=self.pipeline();pixels=[]
        for t,a in [(0,0.),(33000000,.2),(66000000,-.2)]:
            f=observation(pitch=a,stamp=t);r=pipeline.process(f);pixels.append(f['center'][0])
            self.assertTrue(r['metric_valid'],r['rejection_reasons']);self.assertAlmostEqual(r['along_rail_m'],.03,places=10)
        self.assertGreater(np.ptp(pixels),5.)

    def test_stale_pose_and_missing_pixel_have_no_stale_position(self):
        pipeline=self.pipeline();self.assertTrue(pipeline.process(observation())['metric_valid'])
        r=pipeline.process(observation(stamp=25000000));self.assertFalse(r['metric_valid'])
        self.assertIsNone(r['along_rail_m']);self.assertEqual(r['reason'],'stale_pitch')
        f=observation(stamp=33000000);f['center']=None;r=pipeline.process(f)
        self.assertEqual(r['reason'],'no_supported_pixel_center');self.assertIsNone(r['candidate_along_rail_m'])

    def test_pts_and_unqualified_current_center_cannot_be_measurements(self):
        timing=clock()|dict(timestamp_reference='video_pts',exposure_timestamp_valid=False)
        f=observation();f['center_projection_qualified']=False
        r=self.pipeline(timing=timing).process(f)
        self.assertTrue(r['spatial']['geometry_valid']);self.assertFalse(r['metric_valid'])
        self.assertIn('unqualified_current_center_projection',r['rejection_reasons'])
        self.assertIn('unverified_frame_exposure_time',r['rejection_reasons'])

    def test_wrong_size_and_mismatched_ellipse_are_not_positions(self):
        f=observation();f['ellipse']['diameters']=[40.,42.]
        r=self.pipeline().process(f);self.assertFalse(r['metric_valid']);self.assertIn('scale_mismatch',r['rejection_reasons'])
        f=observation();f['ellipse']['center']=[960.,540.]
        r=self.pipeline().process(f);self.assertFalse(r['metric_valid'])
        self.assertIn('ellipse_center_disagrees_with_observation',r['rejection_reasons'])

    def test_synthetic_geometry_and_reference_cannot_be_real_measurements(self):
        c=fixture_config();c['synthetic_only']=True
        r=self.pipeline(c=c).process(observation());self.assertTrue(r['spatial']['geometry_valid']);self.assertFalse(r['metric_valid'])
        c=surface();c['synthetic_only']=True
        r=self.pipeline(scale=c).process(observation());self.assertFalse(r['metric_valid'])

    def test_wrong_clock_and_fixed_pitch_config_rejected(self):
        d=poses();d['clock_id']='other'
        with self.assertRaises(ValueError):self.pipeline(data=d)
        c=fixture_config();c['rail']['pitch_source']='fixed'
        with self.assertRaises(ValueError):self.pipeline(c=c)
        c=fixture_config();c['geometry_id']='other'
        with self.assertRaises(ValueError):self.pipeline(c=c)

    def test_duplicate_timestamps_and_fake_exposure_time_rejected(self):
        pipeline=self.pipeline();pipeline.process(observation())
        with self.assertRaises(ValueError):pipeline.process(observation())
        with self.assertRaises(ValueError):self.pipeline(timing=clock()|dict(timestamp_reference='video_pts'))

    def test_pending_installation_retains_pixel_only(self):
        c=json.loads((ROOT/'configs/cam2-dynamic-spatial-pending.json').read_text())
        scale=json.loads((ROOT/'configs/cam2-dynamic-scale-pending.json').read_text())
        p=RailObservationPipeline(c,scale,scale['context'],clock())
        r=p.process(observation())
        self.assertEqual(r['pixel_center'],observation()['center']);self.assertFalse(r['metric_valid'])
        self.assertEqual(r['reason'],'missing_camera_calibration');self.assertIsNone(r['candidate_along_rail_m'])

    def test_missing_pitch_never_falls_back_to_zero(self):
        p=RailObservationPipeline(fixture_config(),surface(),surface()['context'],clock())
        r=p.process(observation());self.assertEqual(r['reason'],'missing_pitch')
        self.assertIsNone(r['along_rail_m']);self.assertIsNone(r['candidate_along_rail_m'])

    def test_complete_geometry_does_not_bypass_unqualified_scale(self):
        scale=json.loads((ROOT/'configs/cam2-dynamic-scale-pending.json').read_text())
        r=self.pipeline(scale=scale).process(observation())
        self.assertTrue(r['spatial']['metric_valid']);self.assertFalse(r['metric_valid'])
        self.assertIsNone(r['along_rail_m']);self.assertIsNotNone(r['candidate_along_rail_m'])
        self.assertIn('unqualified_dynamic_scale_reference',r['rejection_reasons'])


class ReplayAdapter(unittest.TestCase):
    def row(self):
        return dict(frame=1,pts=512,time_base=[1,15360],center=[100.,200.],ellipse=None,reference={},reason='candidate',measurement_valid=True)

    def test_rational_pts_and_no_upstream_qualification_promotion(self):
        result=adapt_observation(self.row())
        self.assertEqual(result['timestamp_ns'],33333333)
        self.assertFalse(result['center_projection_qualified'])
        self.assertEqual(result['center'],[100.,200.])

    def test_invalid_pts_and_time_base_rejected(self):
        for change in [dict(pts=-1),dict(pts=1.),dict(time_base=[1,0]),dict(frame=-1)]:
            with self.assertRaises(ValueError):adapt_observation(self.row()|change)


if __name__=='__main__':unittest.main()
