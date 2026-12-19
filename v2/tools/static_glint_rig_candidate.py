"""Nominal raw-observation ray intersection; never qualifies a ball center.

The strict RigGeometryV1.solve path is unchanged. This separate adapter makes
missing optical/contact corrections explicit in a session assumptions file.
"""
import json
import math
from pathlib import Path

from bearing_track_geometry import track_position
from rig_geometry_v1 import RigGeometryV1, beta_to_pitch


class StaticGlintRigCandidate:
    def __init__(self, path):
        path = Path(path)
        self.session = json.loads(path.read_text(encoding="utf-8-sig"))
        if self.session["schema"] != "aim-static-glint-rig-candidate-v1":
            raise ValueError("Unsupported candidate schema")
        self.rig = RigGeometryV1.read(path.parent / self.session["rig_reference"])
        self.assumptions = self.session["assumptions"]
        if self.assumptions["far_end_distance_is_longitudinal"] is not True:
            raise ValueError("Longitudinal CAD distance assumption required")
        sign = self.assumptions["far_end_from_pivot_sign"]
        if sign not in (-1, 1):
            raise ValueError("Signed far-end direction required")
        d, r = self.rig.derived_mm(), self.rig.raw
        pivot = self.rig.pivot_height_mm()
        if pivot is None:
            raise ValueError("Nominal pivot geometry unavailable")
        optical = self.rig.ref["optical_center_above_lens_front_mm"]
        contact = self.rig.ref["ball_center_above_nominal_bottom_contact_mm"]
        if optical is None:
            optical = self.assumptions["optical_center_above_lens_front_mm"]
        if contact is None:
            contact = self.assumptions["ball_center_above_nominal_bottom_contact_mm"]
        c_sign = self.rig.ref["camera_from_pivot_longitudinal_sign"]
        if c_sign not in (-1, 1) or not all(math.isfinite(x) for x in (optical, contact)):
            raise ValueError("Finite nominal optical/contact geometry and direction required")
        self.camera = (c_sign*r["camera_axis_to_pivot"]*.001,
                       (d["lens_front_height"]+optical-pivot)*.001)
        self.b = (d["nominal_ball_center_height"]+contact-pivot)*.001
        self.l0 = sign*r["slot_far_outer_face_to_pivot"]*.001
        self.structural_length_m = r["slot_outer_length"]*.001

    def solve(self, observation_alpha_rad, beta_rad, *, timestamp_ns, clock_id,
              observation_valid=True):
        out = dict(candidate_available=False, candidate_from_far_face_mm=None,
                   candidate_pivot_relative_along_mm=None, metric_valid=False,
                   ball_center_valid=False, timestamp_ns=timestamp_ns, clock_id=clock_id,
                   observation_kind="raw_glint", assumptions_applied=True)
        if observation_valid is not True:
            return out | dict(reason="missing current pixel observation")
        if not math.isfinite(observation_alpha_rad) or abs(observation_alpha_rad) >= math.pi/2 or not math.isfinite(beta_rad):
            return out | dict(reason="invalid bearing or beta")
        theta = beta_to_pitch(beta_rad)
        phi = observation_alpha_rad+self.rig.gamma
        if abs(math.cos(theta-phi)) < self.rig.min_cross:
            return out | dict(reason="ill-conditioned ray-line intersection")
        try:
            point = track_position(phi, theta, self.camera, (0, 0), self.b)
        except ValueError as error:
            return out | dict(reason=str(error))
        along = point["s_m"]-self.l0
        return out | dict(candidate_available=True,
                          candidate_from_far_face_mm=along*1000,
                          candidate_pivot_relative_along_mm=point["s_m"]*1000,
                          inside_structural_span=0 <= along <= self.structural_length_m,
                          horizontal_pitch_rad=theta,
                          reason="nominal raw-glint intersection, not calibrated ball position")
