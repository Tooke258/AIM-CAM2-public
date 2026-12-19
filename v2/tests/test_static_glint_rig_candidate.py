import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from static_glint_rig_candidate import StaticGlintRigCandidate


class NominalObservationTests(unittest.TestCase):
    def setUp(self):
        self.model = StaticGlintRigCandidate(Path(__file__).resolve().parents[1]/"configs/tv-aim-static-candidate-20261203.json")

    def solve(self, alpha, beta=math.pi/2, **kw):
        return self.model.solve(alpha, beta, timestamp_ns=12345, clock_id="device_read_return", **kw)

    def test_horizontal_zero_ray_origin_and_radius(self):
        r = self.solve(0)
        self.assertAlmostEqual(r["candidate_from_far_face_mm"], 99)
        self.assertAlmostEqual(self.model.camera[1]-self.model.b, .2183)
        self.assertFalse(r["metric_valid"])
        self.assertFalse(r["ball_center_valid"])
        self.assertEqual(r["timestamp_ns"], 12345)

    def test_forward_inverse_under_tilted_nominal_geometry(self):
        for theta in (-.2, 0, .2):
            for x in (.02, .1, .19):
                ell = self.model.l0+x
                bx = ell*math.cos(theta)-self.model.b*math.sin(theta)
                bz = ell*math.sin(theta)+self.model.b*math.cos(theta)
                alpha = math.atan2(bx-self.model.camera[0], self.model.camera[1]-bz)
                r = self.solve(alpha, theta+math.pi/2)
                self.assertAlmostEqual(r["candidate_from_far_face_mm"], x*1000, places=10)

    def test_missing_invalid_and_parallel_do_not_emit_position(self):
        for r in (self.solve(0, observation_valid=False), self.solve(float("nan")), self.solve(0, math.pi)):
            self.assertFalse(r["candidate_available"])
            self.assertIsNone(r["candidate_from_far_face_mm"])


if __name__ == "__main__":
    unittest.main()
