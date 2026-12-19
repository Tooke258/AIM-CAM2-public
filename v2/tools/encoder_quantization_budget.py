"""Ideal x4 count quantization contribution; excludes installation/sensor errors."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from bearing_track_geometry import track_position
from comparison_metrics import describe


def main():
    p=argparse.ArgumentParser();p.add_argument('--track-rig',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    c=json.loads(a.track_rig.read_text());e=c['encoder'];step=2*math.pi/(e['pulses_per_revolution']*e['decode_multiplier']*e['encoder_revolutions_per_rail_revolution'])
    along=[];spatial=[];sensitivity=[]
    # Dense deterministic grid with non-count-aligned endpoints, not independent
    # random hardware measurements. The exact same camera/pivot scale is used.
    for theta in np.linspace(math.radians(-60.013),math.radians(60.017),449):
        theta_q=e['zero_angle_rad']+round((theta-e['zero_angle_rad'])/step)*step
        u=np.array([math.cos(theta),math.sin(theta)]);n=np.array([-u[1],u[0]])
        for s in np.linspace(-.1,.1,101):
            world=np.array(c['pivot_m'])+s*u+c['normal_offset_m']*n;d=world-np.array(c['camera_m']);alpha=math.atan2(d[0],-d[1])
            exact=track_position(alpha,theta,c['camera_m'],c['pivot_m'],c['normal_offset_m'])
            estimated=track_position(alpha,theta_q,c['camera_m'],c['pivot_m'],c['normal_offset_m'])
            assert exact['angular_condition']<=1/c['min_ray_track_cross']
            along.append(abs(estimated['s_m']-s)*1000);spatial.append(float(np.linalg.norm(estimated['position_m']-world))*1000)
            sensitivity.append(abs(exact['d_s_d_theta'])*1000)
    result=dict(step_deg=step*180/math.pi,half_step_deg=step*90/math.pi,grid_points=len(along),pitch_range_deg=[-60.013,60.017],s_range_m=[-.1,.1],
        along_rail_quantization_error_mm=describe(along),spatial_quantization_error_mm=describe(spatial),sensitivity_mm_per_rad=describe(sensitivity),
        qualification='Ideal uniform x4 edge spacing, rounded nearest count, exact camera/pivot/zero. Dense deterministic grid of preset geometry, not random trials or real E6B2 accuracy. No phase spacing error, backlash, alignment, temporal skew, optical or other noise. Fixed -45deg replay is exactly count-aligned and does not exercise this error.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
