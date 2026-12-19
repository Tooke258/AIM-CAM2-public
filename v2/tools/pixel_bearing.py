"""Distance-free pixel bearings, with explicit calibration status."""
import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np

from rail_spatial import RailSpatialSolver


def fov_assumption(template, horizontal_fov_deg):
    if not math.isfinite(horizontal_fov_deg) or not 0 < horizontal_fov_deg < 180:
        raise ValueError('Invalid horizontal FOV')
    c=copy.deepcopy(template)
    w,h=c['camera']['image_size']
    focal=(w/2)/math.tan(math.radians(horizontal_fov_deg)/2)
    c['camera'].update(matrix=[[focal,0.,(w-1)/2],[0.,focal,(h-1)/2],[0.,0.,1.]],
                       distortion_model='brown_conrady',distortion=[0.,0.,0.,0.,0.])
    c['qualification']['intrinsics_calibrated']=False
    c['qualification']['center_projection_qualified']=False
    c['bearing_assumption']=dict(horizontal_fov_deg=horizontal_fov_deg,square_pixels=True,
        equivalent_vertical_fov_deg=math.degrees(2*math.atan(h/(2*focal))),distortion_ignored=True,
        principal_point_assumed_image_center=True,
        status='illustration_only_not_camera_calibration')
    return c


class PixelBearing:
    def __init__(self, config):
        self.camera=RailSpatialSolver(config)
        self.config=config

    def estimate(self, center):
        result=dict(estimate_available=False,angle_calibrated_valid=False,alpha_x_deg=None,
                    beta_y_deg=None,alpha_offaxis_deg=None,ray_camera=None,
                    reason='no_supported_center')
        if center is None:return result
        p=np.asarray(center,float)
        if p.shape!=(2,) or not np.isfinite(p).all() or not (0<=p[0]<self.camera.size[0] and 0<=p[1]<self.camera.size[1]):
            return result | dict(reason='invalid_pixel_center')
        if self.camera.k is None:
            return result | dict(reason='missing_camera_model')
        ray=self.camera.ray(p)
        q=self.config['qualification']
        qualified=q['intrinsics_calibrated'] and q['center_projection_qualified'] and not self.config['synthetic_only'] and not self.camera.candidate_only
        result.update(estimate_available=True,angle_calibrated_valid=qualified,
                      alpha_x_deg=math.degrees(math.atan2(ray[0],ray[2])),
                      beta_y_deg=math.degrees(math.atan2(ray[1],ray[2])),
                      alpha_offaxis_deg=math.degrees(math.atan2(np.linalg.norm(ray[:2]),ray[2])),
                      ray_camera=ray.tolist(),reason='calibrated_bearing' if qualified else 'uncalibrated_bearing_estimate')
        if self.camera.candidate_only:result['reason']='candidate_intrinsics_bearing_estimate'
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--template',type=Path,required=True)
    p.add_argument('--hfov-deg',type=float,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    config=fov_assumption(json.loads(a.template.read_text()),a.hfov_deg)
    with a.output.open('x') as f:f.write(json.dumps(config,indent=2)+'\n')
    print(json.dumps(config['bearing_assumption']),flush=True)


if __name__=='__main__':
    main()
