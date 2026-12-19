"""Scalar Brown-Conrady inversion and the frozen coarse ray/rail intersection.

Python stdlib only. Qualifications intentionally remain false. Millimetres on
the interface, metres internally; raw glint is not a qualified ball-center ray.
"""
import json
import math
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


class ScalarBearing:
    def __init__(self, config):
        camera = config['camera']
        if camera['distortion_model'] != 'brown_conrady':
            raise ValueError('This package supports the frozen Brown model only')
        self.size = camera['image_size']
        k = camera['matrix']; d = camera['distortion']
        if len(k) != 3 or any(len(row) != 3 for row in k):
            raise ValueError('Expected 3x3 K')
        if not all(finite(v) for row in k for v in row) or k[0][0] <= 0 or k[1][1] <= 0:
            raise ValueError('Invalid K')
        if k[2] != [0, 0, 1] or k[0][1] or k[1][0]:
            raise ValueError('Unskewed OpenCV K required')
        if len(d) not in (0, 4, 5, 8) or not all(finite(v) for v in d):
            raise ValueError('Unsupported Brown coefficients')
        self.fx, self.fy, self.cx, self.cy = k[0][0], k[1][1], k[0][2], k[1][2]
        self.d = list(d) + [0.] * (8-len(d))

    def estimate(self, pixel):
        out = dict(estimate_available=False, alpha_x_deg=None, angle_calibrated_valid=False)
        if pixel is None or len(pixel) != 2 or not all(finite(v) for v in pixel):
            return out
        u, v = pixel
        if not (0 <= u < self.size[0] and 0 <= v < self.size[1]):
            return out
        x0, y0 = (u-self.cx)/self.fx, (v-self.cy)/self.fy
        x, y = x0, y0
        k1, k2, p1, p2, k3, k4, k5, k6 = self.d
        for _ in range(50):
            r2 = x*x+y*y
            num = 1+((k6*r2+k5)*r2+k4)*r2
            den = 1+((k3*r2+k2)*r2+k1)*r2
            if abs(den) < 1e-15 or abs(num) < 1e-15:
                return out
            inverse = num/den
            if inverse < 0:
                return out
            dx = 2*p1*x*y+p2*(r2+2*x*x)
            dy = p1*(r2+2*y*y)+2*p2*x*y
            x, y = (x0-dx)*inverse, (y0-dy)*inverse
            r2 = x*x+y*y
            radial = (1+((k3*r2+k2)*r2+k1)*r2)/(1+((k6*r2+k5)*r2+k4)*r2)
            px = self.fx*(x*radial+2*p1*x*y+p2*(r2+2*x*x))+self.cx
            py = self.fy*(y*radial+p1*(r2+2*y*y)+2*p2*x*y)+self.cy
            if math.hypot(px-u, py-v) < 1e-12:
                break
        if not all(math.isfinite(t) for t in (x, y)):
            return out
        norm = math.sqrt(x*x+y*y+1)
        return out | dict(estimate_available=True, alpha_x_deg=math.degrees(math.atan(x)),
                          ray_camera=[x/norm, y/norm, 1/norm], reason='raw-glint bearing candidate')


class ScalarGeometry:
    def __init__(self, path):
        path = Path(path); candidate = load(path)
        if candidate['schema'] != 'aim-static-glint-rig-candidate-v1':
            raise ValueError('Unsupported geometry candidate')
        rig = load(path.parent/candidate['rig_reference'])
        if rig['schema'] != 'tv-aim-rig-v1' or rig['raw_length_unit'] != 'mm':
            raise ValueError('Millimetre rig configuration required')
        raw, ref, assumptions = rig['raw_mm'], rig['refinement'], candidate['assumptions']
        if not all(finite(v) and v > 0 for v in raw.values()):
            raise ValueError('Positive finite raw dimensions required')
        if assumptions['far_end_distance_is_longitudinal'] is not True:
            raise ValueError('Longitudinal CAD assumption required')
        self.gamma = rig['angles']['camera_axis_tilt_gamma_rad']
        self.min_cross = rig['gates']['min_ray_line_cross']
        bottom = raw['slot_top_height']-raw['slot_depth']
        pivot = ref['pivot_height_above_base_mm']
        if pivot is None:
            pivot = bottom-raw['slot_bottom_above_pivot']
        optical = ref['optical_center_above_lens_front_mm']
        contact = ref['ball_center_above_nominal_bottom_contact_mm']
        if optical is None: optical = assumptions['optical_center_above_lens_front_mm']
        if contact is None: contact = assumptions['ball_center_above_nominal_bottom_contact_mm']
        sign = ref['camera_from_pivot_longitudinal_sign']
        far_sign = assumptions['far_end_from_pivot_sign']
        if sign not in (-1, 1) or far_sign not in (-1, 1):
            raise ValueError('Explicit longitudinal signs required')
        self.cx = sign*raw['camera_axis_to_pivot']*.001
        self.cz = (raw['support_lower_height']+raw['support_upper_height']+optical-pivot)*.001
        self.b = (bottom+raw['ball_diameter']/2+contact-pivot)*.001
        self.l0 = far_sign*raw['slot_far_outer_face_to_pivot']*.001
        self.length_mm = raw['slot_outer_length']
        if not all(finite(v) for v in (self.gamma, self.min_cross, self.cx, self.cz, self.b, self.l0)) or not 0 < self.min_cross <= 1:
            raise ValueError('Invalid derived geometry')

    def solve(self, alpha, beta, *, timestamp_ns, clock_id):
        out = dict(candidate_available=False, candidate_from_far_face_mm=None,
                   metric_valid=False, ball_center_valid=False, timestamp_ns=timestamp_ns, clock_id=clock_id)
        if not finite(alpha) or not finite(beta) or abs(alpha) >= math.pi/2:
            return out | dict(reason='invalid bearing or beta')
        theta, phi = beta-math.pi/2, alpha+self.gamma
        ux, uz = math.cos(theta), math.sin(theta)
        nx, nz = -uz, ux
        rx, rz = math.sin(phi), -math.cos(phi)
        denominator = ux*rz-uz*rx
        if abs(denominator) < self.min_cross:
            return out | dict(reason='ill-conditioned ray-line intersection')
        ox, oz = self.b*nx, self.b*nz
        s = ((self.cx-ox)*rz-(self.cz-oz)*rx)/denominator
        if (ox+s*ux-self.cx)*rx+(oz+s*uz-self.cz)*rz <= 0:
            return out | dict(reason='intersection behind camera')
        position = (s-self.l0)*1000
        return out | dict(candidate_available=True, candidate_from_far_face_mm=position,
                          inside_structural_span=0 <= position <= self.length_mm,
                          reason='nominal raw-glint intersection, not calibrated ball position')
