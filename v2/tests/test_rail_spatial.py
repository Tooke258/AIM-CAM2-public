"""Numerical geometry and validity tests; not physical camera accuracy tests."""
import copy
import json
import math
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from rail_spatial import PastPitchSamples, RailSpatialSolver
from bearing_track_geometry import track_position


def config():
    return json.loads((ROOT/'configs/rail-spatial-synthetic-example.json').read_text())


def independent_project(point, c):
    cam = c['camera']
    point = np.array(point, float).reshape(1,1,3)
    fn = cv2.fisheye.projectPoints if cam['distortion_model'] == 'fisheye' else cv2.projectPoints
    uv,_ = fn(point, np.zeros(3), np.zeros(3), np.array(cam['matrix']), np.array(cam['distortion']))
    return uv.reshape(2)


class Geometry(unittest.TestCase):
    def test_forward_inverse_distorted_and_rotated_rail(self):
        for model in ('brown_conrady','fisheye'):
            c = config()
            c['camera']['distortion_model'] = model
            if model == 'fisheye':
                c['camera']['distortion'] = [-.03,.002,0.,0.]
            # Off-axis rail, nontrivial pivot, offset and yaw; forward points are
            # constructed with OpenCV Rodrigues, independently of inverse code.
            rail = c['rail']
            rail['pivot_camera_m'] = [.012,.021,.23]
            rail['ball_center_offset_at_zero_camera_m'] = [.0,.003,-.005]
            rail['axis_at_zero_camera'] = [math.cos(.2),math.sin(.2),0.]
            rail['pitch_source'] = 'samples'
            solver = RailSpatialSolver(c)
            for angle in np.deg2rad([-35.,0.,35.]):
                rot,_ = cv2.Rodrigues(np.array([0.,angle,0.]))
                for s in [-.075,0.,.075]:
                    point = np.array(rail['pivot_camera_m'])+rot@(np.array(rail['ball_center_offset_at_zero_camera_m'])+s*np.array(rail['axis_at_zero_camera']))
                    result = solver.solve(independent_project(point,c), dict(valid=True,pitch_rad=float(angle)))
                    self.assertTrue(result['geometry_valid'])
                    self.assertFalse(result['metric_valid'])
                    np.testing.assert_allclose(result['candidate_position_camera_m'],point,atol=1e-9)
                    self.assertAlmostEqual(result['candidate_along_rail_m'],s,places=9)

    def test_existing_two_angle_geometry_consistency(self):
        for theta in np.deg2rad([-30.,0.,30.]):
            c = config(); c['rail']['fixed_pitch_rad'] = float(theta)
            solver=RailSpatialSolver(c)
            for s in [-.08,0.,.08]:
                point = [s*math.cos(theta),0.,.2-s*math.sin(theta)]
                result=solver.solve(independent_project(point,c))
                ref=track_position(math.atan2(point[0],point[2]),theta,(0.,.2),(0.,0.))
                self.assertAlmostEqual(result['candidate_along_rail_m'],ref['s_m'],places=10)

    def test_synthetic_can_never_be_marked_measured(self):
        c=config()
        c['qualification']={k:True for k in c['qualification']}
        r=RailSpatialSolver(c).solve([960.,540.])
        self.assertTrue(r['geometry_valid']);self.assertFalse(r['metric_valid'])
        self.assertIn('synthetic_only',r['unqualified']);self.assertIsNone(r['position_camera_m'])

    def test_qualified_interface(self):
        # Exercise the valid branch with exact numerical fixtures, not hardware.
        c=config();c['synthetic_only']=False
        c['qualification']={k:True for k in c['qualification']}
        result=RailSpatialSolver(c).solve([960.,540.])
        self.assertTrue(result['metric_valid'])
        np.testing.assert_allclose(result['position_camera_m'],[0,0,.2])

    def test_pending_real_parameters_never_reuse_body_distance(self):
        c=json.loads((ROOT/'configs/cam2-white-10mm-spatial-pending.json').read_text())
        solver=RailSpatialSolver(c);r=solver.solve([1003.,546.])
        self.assertEqual(r['reason'],'missing_camera_calibration')
        self.assertTrue(r['pixel_supported']);self.assertFalse(r['metric_valid'])
        self.assertIsNone(r['candidate_position_camera_m'])

    def test_supported_radius_is_not_an_input(self):
        a=config();b=copy.deepcopy(a)
        a['metadata_support_radius']=40.;b['metadata_support_radius']=62.
        self.assertEqual(RailSpatialSolver(a).solve([1000.,540.]),RailSpatialSolver(b).solve([1000.,540.]))

    def test_missing_center_has_no_stale_position(self):
        solver=RailSpatialSolver(config());solver.solve([960.,540.])
        r=solver.solve(None)
        self.assertFalse(r['geometry_valid']);self.assertIsNone(r['candidate_position_camera_m'])

    def test_bad_pixel(self):
        solver=RailSpatialSolver(config())
        for pixel in ([float('nan'),540.],[-1.,540.],[1920.,540.]):
            self.assertEqual(solver.solve(pixel)['reason'],'invalid_pixel_center')

    def test_frame_mode_mismatch(self):
        with self.assertRaises(ValueError):RailSpatialSolver(config()).validate_frame_size([1280,720])

    def test_parallel_line(self):
        c=config();c['rail']['axis_at_zero_camera']=[0.,0.,1.]
        self.assertEqual(RailSpatialSolver(c).solve([960.,540.])['reason'],'ray_near_parallel_to_rail')

    def test_behind_camera(self):
        c=config();c['rail']['pivot_camera_m']=[0.,0.,-.2]
        self.assertEqual(RailSpatialSolver(c).solve([960.,540.])['reason'],'intersection_behind_camera')

    def test_outside_rail(self):
        c=config();point=[.15,0.,.2]
        self.assertEqual(RailSpatialSolver(c).solve(independent_project(point,c))['reason'],'outside_rail_limits')

    def test_off_line_observation(self):
        c=config()
        self.assertEqual(RailSpatialSolver(c).solve([960.,640.])['reason'],'pixel_ray_misses_rail')

    def test_reprojection_gate(self):
        c=config();c['gates']['max_ray_line_distance_m']=1.
        self.assertEqual(RailSpatialSolver(c).solve([960.,550.])['reason'],'reprojection_disagreement')

    def test_missing_and_stale_pose(self):
        c=config();c['rail']['pitch_source']='samples'
        solver=RailSpatialSolver(c)
        self.assertEqual(solver.solve([960.,540.])['reason'],'missing_pitch')
        self.assertEqual(solver.solve([960.,540.],dict(valid=False,reason='stale_pitch'))['reason'],'stale_pitch')

    def test_bad_configuration(self):
        c=config();c['rail']['pitch_axis_camera']=[0.,0.,0.]
        with self.assertRaises(ValueError):RailSpatialSolver(c)
        c=config();c['camera']['distortion']=[0.,0.]
        with self.assertRaises(ValueError):RailSpatialSolver(c)

    def test_rotating_rail_state_derivatives(self):
        c=config();c['rail']['ball_center_offset_at_zero_camera_m']=[.0,.002,-.008]
        solver=RailSpatialSolver(c)
        def point(t):
            s=.02+.03*t-.004*t*t
            angle=.1+.2*t+.025*t*t
            rot,_=cv2.Rodrigues(np.array([0.,angle,0.]))
            return np.array([0.,0.,.2])+rot@(np.array([0.,.002,-.008])+np.array([s,0.,0.]))
        t=.4;dt=1e-4
        r=solver.state_vectors(.02+.03*t-.004*t*t,.03-.008*t,-.008,
                               .1+.2*t+.025*t*t,.2+.05*t,.05)
        np.testing.assert_allclose(r['position_camera_m'],point(t),atol=1e-12)
        np.testing.assert_allclose(r['coordinate_velocity_camera_m_s'],(point(t+dt)-point(t-dt))/(2*dt),atol=1e-8)
        np.testing.assert_allclose(r['coordinate_acceleration_camera_m_s2'],(point(t+dt)-2*point(t)+point(t-dt))/dt**2,atol=1e-7)

    def test_zero_along_rail_speed_is_not_zero_spatial_speed_when_tilting(self):
        result=RailSpatialSolver(config()).state_vectors(.05,0.,0.,0.,1.,0.)
        np.testing.assert_allclose(result['coordinate_velocity_camera_m_s'],[0.,0.,-.05],atol=1e-12)
        np.testing.assert_allclose(result['coordinate_acceleration_camera_m_s2'],[-.05,0.,0.],atol=1e-12)


class PitchTiming(unittest.TestCase):
    def data(self):
        return dict(clock_id='camera',angle_reference='relative_to_configured_camera_rail_zero',
                    samples=[dict(timestamp_ns=t,pitch_rad=a,valid=True,reference_valid=True)
                     for t,a in [(100,.1),(200,.2)]])

    def test_past_only_and_age(self):
        stream=PastPitchSamples(self.data(),'camera',20)
        self.assertEqual(stream.sample(99)['reason'],'no_past_pitch')
        self.assertEqual(stream.sample(110)['pitch_rad'],.1)
        self.assertEqual(stream.sample(150)['reason'],'stale_pitch')
        self.assertEqual(stream.sample(200)['pitch_rad'],.2)

    def test_clock_and_reference(self):
        with self.assertRaises(ValueError):PastPitchSamples(self.data(),'fpga',20)
        wrong=self.data();wrong['angle_reference']='world_gravity'
        with self.assertRaises(ValueError):PastPitchSamples(wrong,'camera',20)
        d=self.data();d['samples'][0]['reference_valid']=False
        self.assertEqual(PastPitchSamples(d,'camera',20).sample(100)['reason'],'invalid_pitch_reference')

    def test_duplicate_or_invalid_times(self):
        d=self.data();d['samples'][1]['timestamp_ns']=100
        with self.assertRaises(ValueError):PastPitchSamples(d,'camera',20)


if __name__ == '__main__':
    unittest.main(verbosity=2)
