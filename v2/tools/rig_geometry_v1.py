"""Host-side coarse rig adapter; lengths become metres, angles remain radians.

No camera intrinsics are duplicated here. Existing pixel-ray and CUDA detection
paths remain responsible for observations. All outputs from V1 are candidates.
"""
import argparse
import json
import math
from pathlib import Path

from bearing_track_geometry import track_position


def beta_to_pitch(beta):
    if not math.isfinite(beta):
        raise ValueError("Finite beta in radians required")
    return beta - math.pi / 2


class RigGeometryV1:
    def __init__(self, config):
        self.config = config
        if config.get("schema") != "tv-aim-rig-v1" or config.get("raw_length_unit") != "mm":
            raise ValueError("Expected tv-aim-rig-v1 with raw millimetres")
        self.raw = config["raw_mm"]
        for key, value in self.raw.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Positive finite raw measurement required: {key}")
        self.ref = config["refinement"]
        for key, value in self.ref.items():
            if key in ("effective_position_limits_mm", "camera_motion_plane_registered") or value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Finite refinement required: {key}")
        sign = self.ref["camera_from_pivot_longitudinal_sign"]
        if sign is not None and sign not in (-1, 1):
            raise ValueError("Longitudinal sign must be -1 or +1")
        limits = self.ref["effective_position_limits_mm"]
        if limits is not None and (not isinstance(limits, list) or len(limits) != 2 or
                not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in limits) or
                limits[0] >= limits[1]):
            raise ValueError("Ordered finite position limits required")
        self.gamma = config["angles"]["camera_axis_tilt_gamma_rad"]
        self.min_cross = config["gates"]["min_ray_line_cross"]
        if not math.isfinite(self.gamma) or not math.isfinite(self.min_cross) or not 0 < self.min_cross <= 1:
            raise ValueError("Invalid camera tilt or intersection gate")

    @classmethod
    def read(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8-sig")))

    def derived_mm(self):
        r = self.raw
        front = r["support_lower_height"] + r["support_upper_height"]
        bottom = r["slot_top_height"] - r["slot_depth"]
        center = bottom + r["ball_diameter"] / 2
        derived = dict(lens_front_height=front, lens_front_to_slot_top=front-r["slot_top_height"],
                    ball_radius=r["ball_diameter"]/2, nominal_slot_bottom_height=bottom,
                    nominal_ball_center_height=center, nominal_lens_front_to_ball_center=front-center)
        if "slot_far_end_wall_thickness" in r:
            # CAD anchor only: sphere tangent to a flat end face normal to the
            # rail. Do not infer measured travel limits or calibration flags.
            derived["nominal_far_stop_ball_center_from_outer_face"] = (
                r["slot_far_end_wall_thickness"] + r["ball_diameter"]/2)
        if "slot_near_end_wall_thickness" in r:
            derived["nominal_near_stop_ball_center_from_outer_face"] = (
                r["slot_outer_length"] - r["slot_near_end_wall_thickness"] - r["ball_diameter"]/2)
        if "slot_bottom_above_pivot" in r:
            pivot = bottom - r["slot_bottom_above_pivot"]
            derived.update(nominal_pivot_height=pivot,
                           nominal_ball_center_above_pivot=center-pivot,
                           nominal_lens_front_above_pivot=front-pivot)
        return derived

    def pivot_height_mm(self):
        """Explicit refinement overrides the nominal CAD/height-derived value."""
        measured = self.ref["pivot_height_above_base_mm"]
        if measured is not None:
            return measured
        return self.derived_mm().get("nominal_pivot_height")

    def nominal_level_offset(self, alpha):
        """Camera-axis-relative level offset only; explicit zero-offset assumptions.

        Not the chosen groove position. No pivot, zero or travel is inferred.
        """
        if not math.isfinite(alpha) or abs(alpha) >= math.pi / 2:
            raise ValueError("Forward finite bearing required")
        return dict(candidate_camera_axis_relative_m=
                    self.derived_mm()["nominal_lens_front_to_ball_center"] * .001 * math.tan(alpha),
                    metric_valid=False, assumptions=["level rail", "ideal downward optical axis",
                    "optical center at lens front", "ball bottom contact", "signed ball-center ray"])

    def solve(self, alpha, beta, *, timestamp_ns=None, clock_id=None,
              observation_valid=True, observation_kind="ball_center"):
        result = dict(status="unavailable", metric_valid=False, candidate_position_m=None,
                      timestamp_ns=timestamp_ns, clock_id=clock_id)
        if observation_valid is not True or observation_kind != "ball_center":
            return dict(result, reason="valid ball-center bearing required; raw glint needs correction")
        if not math.isfinite(alpha) or not math.isfinite(beta) or abs(alpha) >= math.pi / 2:
            return dict(result, reason="invalid or backward bearing/angle")
        missing = [k for k, v in self.ref.items() if v is None and
                   not (k == "pivot_height_above_base_mm" and self.pivot_height_mm() is not None)]
        if self.ref["camera_motion_plane_registered"] is not True:
            missing.append("camera_motion_plane_registered")
        if missing:
            return dict(result, reason="incomplete installation", missing=missing)
        d, r = self.derived_mm(), self.ref
        camera_height = d["lens_front_height"] + r["optical_center_above_lens_front_mm"]
        pivot_height = self.pivot_height_mm()
        b = (d["nominal_ball_center_height"] + r["ball_center_above_nominal_bottom_contact_mm"] - pivot_height) * .001
        c = self.raw["camera_axis_to_pivot"] * r["camera_from_pivot_longitudinal_sign"] * .001
        height = (camera_height - pivot_height) * .001
        theta, phi = beta_to_pitch(beta), alpha + self.gamma
        if abs(math.cos(theta-phi)) < self.min_cross:
            return dict(result, reason="ill-conditioned ray/line intersection")
        try:
            position = track_position(phi, theta, (c, height), (0, 0), b)
        except ValueError as error:
            return dict(result, reason=str(error))
        s = position["s_m"] - r["position_zero_along_from_pivot_mm"] * .001
        low, high = [x*.001 for x in r["effective_position_limits_mm"]]
        if not low <= s <= high:
            return dict(result, reason="outside effective ball-center travel")
        # Coarse parameters cannot be qualified by editing a single enable flag.
        return dict(result, status="candidate", candidate_position_m=s,
                    horizontal_pitch_rad=theta, d_s_d_alpha_m_rad=position["d_s_d_alpha"],
                    d_s_d_beta_m_rad=position["d_s_d_theta"],
                    reason="V1 coarse geometry; physical and timing qualification pending")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--nominal-level-alpha-rad", type=float)
    args = parser.parse_args()
    rig = RigGeometryV1.read(args.config)
    out = dict(status=rig.config["status"], derived_mm=rig.derived_mm(), metric_valid=False)
    if args.nominal_level_alpha_rad is not None:
        out["nominal_level_example"] = rig.nominal_level_offset(args.nominal_level_alpha_rad)
    print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
