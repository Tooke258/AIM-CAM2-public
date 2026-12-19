"""Bearing + measured rail pitch reference, in the camera/rail motion plane.

x is horizontal along the level rail, z points up. Alpha is signed from the
downward camera axis; theta is rail pitch up toward +x. All angles are radians.
The calibrated normal offset locates the ball-center line relative to the pivot;
it need not be inferred from the apparent ball diameter.
"""
import math
import numpy as np


def cross(a,b):
    return float(a[0]*b[1]-a[1]*b[0])


def bearing_from_pixel(coordinate,principal,focal_pixels):
    """Input must already be undistorted and expressed along the motion plane."""
    if not math.isfinite(focal_pixels) or focal_pixels<=0:raise ValueError('Invalid focal calibration')
    return math.atan((coordinate-principal)/focal_pixels)


def track_position(alpha,theta,camera,pivot,normal_offset=0.):
    camera=np.asarray(camera,dtype=float);pivot=np.asarray(pivot,dtype=float)
    if camera.shape!=(2,) or pivot.shape!=(2,) or not np.all(np.isfinite(np.r_[camera,pivot,alpha,theta,normal_offset])):raise ValueError('Finite 2D rig geometry required')
    u=np.array([math.cos(theta),math.sin(theta)]);n=np.array([-math.sin(theta),math.cos(theta)])
    origin=pivot+normal_offset*n;ray=np.array([math.sin(alpha),-math.cos(alpha)])
    denominator=cross(u,ray)
    if abs(denominator)<1e-8:raise ValueError('Viewing ray is parallel to ball-center line')
    numerator=cross(camera-origin,ray);s=numerator/denominator;position=origin+s*u
    distance=float((position-camera)@ray)
    if distance<=0:raise ValueError('Intersection is behind camera')
    ray_derivative=np.array([math.cos(alpha),math.sin(alpha)])
    d_alpha=(cross(camera-origin,ray_derivative)*denominator-numerator*cross(u,ray_derivative))/denominator**2
    d_theta=normal_offset-s*cross(n,ray)/denominator
    return dict(s_m=float(s),position_m=position,range_m=distance,d_s_d_alpha=d_alpha,d_s_d_theta=d_theta,
        angular_condition=1/abs(denominator))


def track_state(s,velocity,acceleration,theta,theta_rate=0.,theta_acceleration=0.,pivot=(0.,0.),normal_offset=0.):
    """Coordinate derivatives in the carrier frame; not inertial world motion."""
    u=np.array([math.cos(theta),math.sin(theta)]);n=np.array([-math.sin(theta),math.cos(theta)])
    position=np.asarray(pivot)+s*u+normal_offset*n
    v=(velocity-normal_offset*theta_rate)*u+s*theta_rate*n
    a=(acceleration-normal_offset*theta_acceleration-s*theta_rate**2)*u+(2*velocity*theta_rate-normal_offset*theta_rate**2+s*theta_acceleration)*n
    return dict(position_m=position,velocity_m_s=v,acceleration_m_s2=a)
