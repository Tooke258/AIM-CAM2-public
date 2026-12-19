import copy
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rig_geometry_v1 import RigGeometryV1, beta_to_pitch

CONFIG = Path(__file__).resolve().parents[1] / "configs/tv-aim-rig-v1-coarse-20261202.json"


class RigGeometryTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(CONFIG.read_text(encoding="utf-8"))

    def complete_synthetic_config(self):
        cfg = copy.deepcopy(self.config)
        cfg["refinement"].update(optical_center_above_lens_front_mm=4,
            pivot_height_above_base_mm=120,
            ball_center_above_nominal_bottom_contact_mm=1,
            camera_from_pivot_longitudinal_sign=-1,
            position_zero_along_from_pivot_mm=-100,
            effective_position_limits_mm=[0, 200], camera_motion_plane_registered=True)
        return cfg

    def test_measured_derived_dimensions(self):
        d = RigGeometryV1(self.config).derived_mm()
        self.assertEqual(d["lens_front_height"], 332)
        self.assertEqual(d["lens_front_to_slot_top"], 217)
        self.assertAlmostEqual(d["nominal_slot_bottom_height"], 108.7)
        self.assertAlmostEqual(d["nominal_ball_center_height"], 113.7)
        self.assertAlmostEqual(d["nominal_lens_front_to_ball_center"], 218.3)
        self.assertAlmostEqual(d["nominal_pivot_height"], 107.0)
        self.assertAlmostEqual(d["nominal_ball_center_above_pivot"], 6.7)
        self.assertAlmostEqual(d["nominal_lens_front_above_pivot"], 225.0)

    def test_angle_reference_and_sign(self):
        self.assertEqual(beta_to_pitch(math.pi/2), 0)
        self.assertAlmostEqual(beta_to_pitch(math.pi/2+.2), .2)
        with self.assertRaises(ValueError):
            beta_to_pitch(float("nan"))

    def test_far_stop_cad_anchor_does_not_qualify_inverse_or_set_travel(self):
        rig = RigGeometryV1(self.config)
        self.assertEqual(rig.derived_mm()["nominal_far_stop_ball_center_from_outer_face"], 7)
        self.assertEqual(rig.derived_mm()["nominal_near_stop_ball_center_from_outer_face"], 193)
        self.assertIsNone(rig.ref["effective_position_limits_mm"])
        result = rig.solve(0, math.pi/2)
        self.assertEqual(result["status"], "unavailable")
        self.assertFalse(result["metric_valid"])
        cfg = copy.deepcopy(self.config)
        cfg["raw_mm"].pop("slot_far_end_wall_thickness")
        self.assertNotIn("nominal_far_stop_ball_center_from_outer_face", RigGeometryV1(cfg).derived_mm())

    def test_coarse_geometry_does_not_fill_missing_pivot(self):
        self.config["raw_mm"].pop("slot_bottom_above_pivot")
        result = RigGeometryV1(self.config).solve(.1, math.pi/2)
        self.assertEqual(result["status"], "unavailable")
        self.assertIn("pivot_height_above_base_mm", result["missing"])
        self.assertIsNone(result["candidate_position_m"])

    def test_cad_dimension_resolves_nominal_pivot_but_not_other_missing_parameters(self):
        rig = RigGeometryV1(self.config)
        self.assertAlmostEqual(rig.pivot_height_mm(), 107)
        out = rig.solve(0, math.pi/2)
        self.assertNotIn("pivot_height_above_base_mm", out["missing"])
        self.assertIn("optical_center_above_lens_front_mm", out["missing"])
        self.assertFalse(out["metric_valid"])

    def test_cad_nominal_pivot_used_by_inverse_and_refinement_can_override(self):
        cfg = self.complete_synthetic_config()
        cfg["refinement"]["pivot_height_above_base_mm"] = None
        cfg["refinement"]["ball_center_above_nominal_bottom_contact_mm"] = 0
        theta, expected = .25, .05
        ball = (expected-.100)*np.array([math.cos(theta), math.sin(theta)])
        ball += .0067*np.array([-math.sin(theta), math.cos(theta)])
        camera = np.array([-.120, .336-.107])
        ray = ball-camera
        alpha = math.atan2(ray[0], -ray[1])
        rig = RigGeometryV1(cfg)
        out = rig.solve(alpha, theta+math.pi/2)
        self.assertEqual(out["status"], "candidate")
        self.assertAlmostEqual(out["candidate_position_m"], expected, places=12)
        self.assertFalse(out["metric_valid"])
        cfg["refinement"]["pivot_height_above_base_mm"] = 108
        self.assertEqual(RigGeometryV1(cfg).pivot_height_mm(), 108)

    def test_level_offset_is_explicit_candidate_not_absolute_position(self):
        out = RigGeometryV1(self.config).nominal_level_offset(math.atan(.02/.2183))
        self.assertAlmostEqual(out["candidate_camera_axis_relative_m"], .02)
        self.assertFalse(out["metric_valid"])
        self.assertIn("optical center at lens front", out["assumptions"])

    def test_forward_inverse_for_rotating_offset_line(self):
        rng = np.random.default_rng(20261202)
        for _ in range(200):
            cfg = self.complete_synthetic_config()
            gamma = float(rng.uniform(-.08, .08))
            cfg["angles"]["camera_axis_tilt_gamma_rad"] = gamma
            theta, s = float(rng.uniform(-.35, .35)), float(rng.uniform(.005, .195))
            # Independent forward construction in pivot-relative X/Z frame.
            u = np.array([math.cos(theta), math.sin(theta)])
            n = np.array([-math.sin(theta), math.cos(theta)])
            b = (.1137+.001)-.120
            ball = (s-.100)*u+b*n
            camera = np.array([-.120, .336-.120])
            direction = ball-camera
            alpha = math.atan2(direction[0], -direction[1])-gamma
            out = RigGeometryV1(cfg).solve(alpha, theta+math.pi/2,
                timestamp_ns=123456789, clock_id="camera_monotonic")
            self.assertEqual(out["status"], "candidate")
            self.assertAlmostEqual(out["candidate_position_m"], s, places=12)
            self.assertEqual(out["timestamp_ns"], 123456789)
            self.assertEqual(out["clock_id"], "camera_monotonic")
            self.assertFalse(out["metric_valid"])

    def test_reject_observation_parallel_behind_and_travel(self):
        rig = RigGeometryV1(self.complete_synthetic_config())
        self.assertIn("raw glint", rig.solve(0, math.pi/2, observation_kind="raw_glint")["reason"])
        self.assertEqual(rig.solve(0, math.pi/2, observation_valid=False)["status"], "unavailable")
        self.assertIn("ill-conditioned", rig.solve(0, math.pi)["reason"])
        self.assertIn("outside", rig.solve(.9, math.pi/2)["reason"])
        self.assertEqual(rig.solve(float("nan"), math.pi/2)["status"], "unavailable")
        cfg = self.complete_synthetic_config()
        cfg["refinement"]["ball_center_above_nominal_bottom_contact_mm"] = 500
        self.assertIn("behind", RigGeometryV1(cfg).solve(0, math.pi/2)["reason"])

    def test_61_mm_structural_datum_does_not_change_inverse(self):
        cfg = self.complete_synthetic_config()
        a = RigGeometryV1(cfg).solve(0, math.pi/2)
        cfg["raw_mm"]["camera_axis_to_support_face"] = 999
        b = RigGeometryV1(cfg).solve(0, math.pi/2)
        self.assertEqual(a, b)

    def test_bad_refinement_is_not_accepted(self):
        for field, value in [("camera_from_pivot_longitudinal_sign", 0),
                             ("effective_position_limits_mm", [200, 0]),
                             ("pivot_height_above_base_mm", float("nan"))]:
            cfg = self.complete_synthetic_config()
            cfg["refinement"][field] = value
            with self.assertRaises(ValueError):
                RigGeometryV1(cfg)


if __name__ == "__main__":
    unittest.main()
