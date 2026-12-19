"""Calibrated pixel ray / rotating ball-center-line geometry, PC and CAM2.

Camera frame: x right, y down, z forward, metres. No sphere radius is consumed.
This estimates one constrained coordinate embedded in 3D, not unconstrained depth.
"""
import bisect
import math

import cv2
import numpy as np


QUALIFICATIONS = ('intrinsics_calibrated', 'installation_calibrated',
                  'center_projection_qualified', 'pitch_reference_calibrated')
ANGLE_REFERENCE = 'relative_to_configured_camera_rail_zero'


def vector(value, name, unit=False):
    a = np.asarray(value, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError(name+' must be a finite 3-vector')
    if unit:
        length = np.linalg.norm(a)
        if length < 1e-12:
            raise ValueError(name+' must be nonzero')
        a = a/length
    return a


def rotation(axis, angle):
    x, y, z = axis
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3)+math.sin(angle)*skew+(1-math.cos(angle))*(skew@skew)


class PastPitchSamples:
    """Past-only, same-clock pose selection. No future interpolation or extrapolation."""
    def __init__(self, data, clock_id, max_age_ns):
        if data['clock_id'] != clock_id:
            raise ValueError('Pitch and frame clocks differ; explicit clock mapping is required')
        if data.get('angle_reference') != ANGLE_REFERENCE:
            raise ValueError('Pitch must be relative to the configured camera/rail zero, not a world-frame angle')
        if type(max_age_ns) is not int or max_age_ns < 0:
            raise ValueError('Invalid pitch age limit')
        self.rows = data['samples']
        self.times = []
        for row in self.rows:
            stamp = row['timestamp_ns']
            if type(stamp) is not int or stamp < 0 or (self.times and stamp <= self.times[-1]):
                raise ValueError('Pitch times must be strictly increasing nonnegative integers')
            if not math.isfinite(row['pitch_rad']):
                raise ValueError('Nonfinite pitch')
            if any(type(row.get(k)) is not bool for k in ('valid', 'reference_valid')):
                raise ValueError('Pitch validity fields must be explicit booleans')
            self.times.append(stamp)
        self.max_age_ns = max_age_ns

    def sample(self, timestamp_ns):
        if type(timestamp_ns) is not int or timestamp_ns < 0:
            raise ValueError('Invalid frame timestamp')
        index = bisect.bisect_right(self.times, timestamp_ns)-1
        if index < 0:
            return dict(valid=False, reason='no_past_pitch')
        row = self.rows[index]
        age = timestamp_ns-row['timestamp_ns']
        if not row['valid'] or not row['reference_valid']:
            return dict(valid=False, reason='invalid_pitch_reference', age_ns=age)
        if age > self.max_age_ns:
            return dict(valid=False, reason='stale_pitch', age_ns=age)
        return dict(valid=True, pitch_rad=row['pitch_rad'], age_ns=age,
                    timestamp_ns=row['timestamp_ns'])


class RailSpatialSolver:
    def __init__(self, config):
        if config.get('format_version') != 1:
            raise ValueError('Unsupported spatial configuration version')
        self.candidate_only = config.get('candidate_only', False)
        if type(self.candidate_only) is not bool:
            raise ValueError('candidate_only must be an explicit boolean')
        self.config = config
        camera, rail, gates = config['camera'], config['rail'], config['gates']
        self.size = camera['image_size']
        if len(self.size) != 2 or any(type(v) is not int or v <= 0 for v in self.size):
            raise ValueError('Invalid delivered image size')
        self.missing = []
        self.k = self.d = None
        if camera['matrix'] is None or camera['distortion'] is None:
            self.missing.append('camera_intrinsics_or_distortion')
        else:
            self.k = np.asarray(camera['matrix'], float)
            if self.k.shape != (3, 3) or not np.isfinite(self.k).all() or min(self.k[0,0], self.k[1,1]) <= 0:
                raise ValueError('Invalid camera matrix')
            if not np.allclose(self.k[2], [0,0,1], atol=1e-12) or abs(self.k[0,1])+abs(self.k[1,0]) > 1e-12:
                raise ValueError('Expected OpenCV camera matrix without skew')
            self.d = np.asarray(camera['distortion'], float)
            if self.d.ndim != 1 or not np.isfinite(self.d).all():
                raise ValueError('Invalid distortion vector')
        self.model = camera['distortion_model']
        if self.model not in ('brown_conrady', 'fisheye'):
            raise ValueError('Unsupported distortion model')
        if self.d is not None:
            if self.model == 'fisheye' and self.d.size != 4:
                raise ValueError('Fisheye requires four coefficients')
            if self.model == 'brown_conrady' and self.d.size not in (0,4,5,8):
                raise ValueError('Brown-Conrady requires 0, 4, 5 or 8 coefficients')
            if self.d.size == 0:
                self.d = np.zeros(5)
        self.geometry = {}
        for name, unit in [('pivot_camera_m',False), ('axis_at_zero_camera',True),
                           ('pitch_axis_camera',True), ('ball_center_offset_at_zero_camera_m',False)]:
            if rail[name] is None:
                self.missing.append(name)
            else:
                self.geometry[name] = vector(rail[name], name, unit)
        limits = rail['s_limits_m']
        if limits is None:
            self.missing.append('s_limits_m')
        elif len(limits) != 2 or not np.isfinite(limits).all() or limits[0] >= limits[1]:
            raise ValueError('Invalid rail position limits')
        self.limits = limits
        if rail['pitch_source'] not in ('fixed', 'samples'):
            raise ValueError('Invalid pitch source')
        if rail['fixed_pitch_rad'] is not None and not math.isfinite(rail['fixed_pitch_rad']):
            raise ValueError('Nonfinite fixed pitch')
        for key in QUALIFICATIONS+('frame_pitch_timing_calibrated',):
            if type(config['qualification'].get(key)) is not bool:
                raise ValueError('Qualification flags must be explicit booleans: '+key)
        if type(config.get('synthetic_only')) is not bool:
            raise ValueError('synthetic_only must be an explicit boolean')
        self.min_sin = gates['min_ray_line_sin']
        self.max_miss = gates['max_ray_line_distance_m']
        self.max_reprojection = gates['max_reprojection_error_px']
        if not np.isfinite([self.min_sin, self.max_miss, self.max_reprojection]).all() or not 0 < self.min_sin <= 1 or min(self.max_miss,self.max_reprojection) <= 0:
            raise ValueError('Invalid spatial geometry gates')

    def validate_frame_size(self, size):
        if list(size) != self.size:
            raise ValueError('Delivered resolution differs from calibration; crop/scale must be mapped explicitly')

    def ray(self, pixel):
        point = np.asarray(pixel, float).reshape(1,1,2)
        if self.model == 'fisheye':
            undistorted = cv2.fisheye.undistortPoints(point, self.k, self.d)
        else:
            # OpenCV 5 merged the iterative API into undistortPoints; CAM2 4.x
            # still exposes undistortPointsIter. Use explicit named arguments.
            undistort = getattr(cv2, 'undistortPointsIter', cv2.undistortPoints)
            undistorted = undistort(point, self.k, self.d, R=None, P=None,
                criteria=(cv2.TERM_CRITERIA_COUNT+cv2.TERM_CRITERIA_EPS, 50, 1e-12))
        direction = np.r_[undistorted.reshape(2), 1.]
        if not np.isfinite(direction).all():
            raise ValueError('Nonfinite undistorted ray')
        return direction/np.linalg.norm(direction)

    def rays(self, pixels):
        """Batch of unit camera rays, using the scalar path's distortion policy."""
        points=np.asarray(pixels,float)
        if points.ndim!=2 or points.shape[1]!=2 or not np.isfinite(points).all():
            raise ValueError('Finite Nx2 pixel array required')
        if not len(points):return np.empty((0,3),float)
        if self.model=='fisheye':
            xy=cv2.fisheye.undistortPoints(points.reshape(-1,1,2),self.k,self.d)
        else:
            undistort=getattr(cv2,'undistortPointsIter',cv2.undistortPoints)
            xy=undistort(points.reshape(-1,1,2),self.k,self.d,R=None,P=None,
                criteria=(cv2.TERM_CRITERIA_COUNT+cv2.TERM_CRITERIA_EPS,50,1e-12))
        directions=np.column_stack((xy.reshape(-1,2),np.ones(len(points))))
        if not np.isfinite(directions).all():raise ValueError('Nonfinite undistorted ray')
        return directions/np.linalg.norm(directions,axis=1)[:,None]

    def project(self, point):
        point = np.asarray(point, float).reshape(1,1,3)
        if self.model == 'fisheye':
            pixel,_ = cv2.fisheye.projectPoints(point, np.zeros(3), np.zeros(3), self.k, self.d)
        else:
            pixel,_ = cv2.projectPoints(point, np.zeros(3), np.zeros(3), self.k, self.d)
        return pixel.reshape(2)

    def state_vectors(self, s, velocity, acceleration, pitch, pitch_rate=0., pitch_acceleration=0.):
        """Map supplied scalar states to camera-coordinate derivatives.

        This is not a velocity estimator or an inertial-frame transformation.
        Input state and angle derivatives need their own validity assessment.
        """
        if self.missing or not np.isfinite([s,velocity,acceleration,pitch,pitch_rate,pitch_acceleration]).all():
            raise ValueError('Finite states and complete calibrated geometry required')
        g = self.geometry
        rot = rotation(g['pitch_axis_camera'], pitch)
        axis = rot@g['axis_at_zero_camera']
        q = rot@g['ball_center_offset_at_zero_camera_m']+s*axis
        tangent = np.cross(g['pitch_axis_camera'],q)
        first = velocity*axis+pitch_rate*tangent
        second = (acceleration*axis+2*velocity*pitch_rate*np.cross(g['pitch_axis_camera'],axis)
                  +pitch_acceleration*tangent
                  +pitch_rate**2*np.cross(g['pitch_axis_camera'],tangent))
        return dict(position_camera_m=(g['pivot_camera_m']+q).tolist(),
                    coordinate_velocity_camera_m_s=first.tolist(),
                    coordinate_acceleration_camera_m_s2=second.tolist(),
                    reference='camera_coordinate_derivatives_not_inertial')

    def solve(self, pixel, pose=None):
        out = dict(status='unavailable', reason=None, pixel_supported=False, geometry_valid=False,
                   metric_valid=False, position_camera_m=None, along_rail_m=None,
                   candidate_position_camera_m=None, candidate_along_rail_m=None,
                   ray_camera=None, off_axis_angle_rad=None, pitch_rad=None,
                   ray_line_distance_m=None, reprojection_error_px=None, angular_condition=None,
                   support_radius_used=False, coordinate_frame='camera_x_right_y_down_z_forward')
        def reject(reason):
            out['reason'] = reason
            return out
        if pixel is None:
            return reject('no_supported_pixel_center')
        pixel = np.asarray(pixel, float)
        if pixel.shape != (2,) or not np.isfinite(pixel).all() or not (0 <= pixel[0] < self.size[0] and 0 <= pixel[1] < self.size[1]):
            return reject('invalid_pixel_center')
        out['pixel_supported'] = True
        if self.k is None:
            out['missing_configuration'] = self.missing
            return reject('missing_camera_calibration')
        ray = self.ray(pixel)
        out.update(ray_camera=ray.tolist(), off_axis_angle_rad=math.atan2(np.linalg.norm(ray[:2]), ray[2]))
        if self.missing:
            out['missing_configuration'] = self.missing
            return reject('missing_installation_geometry')
        rail = self.config['rail']
        if rail['pitch_source'] == 'fixed':
            angle = rail['fixed_pitch_rad']
            if angle is None:
                return reject('missing_fixed_pitch')
        else:
            if not pose or pose.get('valid') is not True:
                return reject(pose.get('reason','missing_pitch') if pose else 'missing_pitch')
            angle = pose['pitch_rad']
        if not math.isfinite(angle):
            return reject('invalid_pitch')
        out['pitch_rad'] = angle
        g = self.geometry
        rot = rotation(g['pitch_axis_camera'], angle)
        axis = rot@g['axis_at_zero_camera']
        origin = g['pivot_camera_m']+rot@g['ball_center_offset_at_zero_camera_m']
        cosine = float(ray@axis)
        sin_squared = max(0., 1-cosine*cosine)
        if sin_squared < self.min_sin**2:
            return reject('ray_near_parallel_to_rail')
        out['angular_condition'] = 1/math.sqrt(sin_squared)
        ro, ao = float(ray@origin), float(axis@origin)
        distance = (ro-cosine*ao)/sin_squared
        s = (cosine*ro-ao)/sin_squared
        point = origin+s*axis
        if distance <= 0 or point[2] <= 0:
            return reject('intersection_behind_camera')
        miss = float(np.linalg.norm(distance*ray-point))
        residual = float(np.linalg.norm(self.project(point)-pixel))
        if not np.isfinite([s,miss,residual]).all():
            return reject('nonfinite_geometry')
        out.update(ray_line_distance_m=miss, reprojection_error_px=residual)
        if not self.limits[0] <= s <= self.limits[1]:
            return reject('outside_rail_limits')
        if miss > self.max_miss:
            return reject('pixel_ray_misses_rail')
        if residual > self.max_reprojection:
            return reject('reprojection_disagreement')
        out.update(geometry_valid=True, candidate_position_camera_m=point.tolist(), candidate_along_rail_m=s)
        q = self.config['qualification']
        unqualified = [key for key in QUALIFICATIONS if not q[key]]
        if rail['pitch_source'] == 'samples' and not q['frame_pitch_timing_calibrated']:
            unqualified.append('frame_pitch_timing_calibrated')
        if self.config['synthetic_only']:
            unqualified.append('synthetic_only')
        if self.candidate_only:
            unqualified.append('candidate_only')
        out['unqualified'] = unqualified
        if unqualified:
            out['status'] = 'provisional'
            return reject('unqualified_metric_geometry')
        out.update(status='measured', reason='calibrated_rail_intersection', metric_valid=True,
                   position_camera_m=point.tolist(), along_rail_m=s)
        return out
