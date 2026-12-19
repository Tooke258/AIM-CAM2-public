"""Independent geometric intersection, angle Jacobian and moving-rail checks."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from bearing_track_geometry import track_position,track_state,bearing_from_pixel
from glint_geometry import forward


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    maximum_error=maximum_jacobian=0.;count=0
    for camera,pivot,offset in [((0,.251),(0,0),0.),((.03,.3),(-.01,.02),.01)]:
        for theta in np.deg2rad([-30,0,30]):
            for s in [-.08,0,.08]:
                point=np.asarray(pivot)+s*np.array([np.cos(theta),np.sin(theta)])+offset*np.array([-np.sin(theta),np.cos(theta)])
                alpha=math.atan2(point[0]-camera[0],camera[1]-point[1]);result=track_position(alpha,theta,camera,pivot,offset)
                error=abs(result['s_m']-s);maximum_error=max(maximum_error,error);assert error<1e-12
                for name,index in [('alpha',0),('theta',1)]:
                    delta=1e-6;angles=[alpha,theta];angles[index]+=delta;plus=track_position(*angles,camera,pivot,offset)['s_m'];angles[index]-=2*delta;minus=track_position(*angles,camera,pivot,offset)['s_m']
                    difference=abs((plus-minus)/(2*delta)-result['d_s_d_'+name]);maximum_jacobian=max(maximum_jacobian,difference);assert difference<1e-8
                count+=1
    try:track_position(-math.pi/6,math.pi/3,(0,.251),(0,0))
    except ValueError:pass
    else:raise AssertionError('Parallel line accepted')
    def state(t):return track_state(.02+.01*t-.002*t*t,.01-.004*t,-.004,.1+.05*t+.02*t*t,.05+.04*t,.04,normal_offset=.01)
    t=.4;dt=1e-4;mid=state(t);plus=state(t+dt);minus=state(t-dt)
    velocity_error=float(np.linalg.norm((plus['position_m']-minus['position_m'])/(2*dt)-mid['velocity_m_s']))
    acceleration_error=float(np.linalg.norm((plus['position_m']-2*mid['position_m']+minus['position_m'])/dt**2-mid['acceleration_m_s2']))
    assert velocity_error<1e-8 and acceleration_error<1e-7
    # Link ideal symmetric glints to the proposed bearing measurement. The
    # LED baseline is normal to the x-z motion plane, so each glint's x-bearing
    # equals the ball-center bearing even as radius and baseline change.
    maximum_glint_bearing_position_error=0.
    f=866.;k=np.array([[f,0,399.5],[0,f,299.5],[0,0,1.]])
    for radius in [.005,.01]:
        for baseline in [.02,.5]:
            for theta in np.deg2rad([-30,0,30]):
                s=.08;center=np.array([s*np.cos(theta),0,.251-s*np.sin(theta)]);lights=np.array([[0,-baseline/2,0],[0,baseline/2,0]])
                points=forward(center,radius,lights,k)
                for pixel in points[:,0]:
                    result=track_position(bearing_from_pixel(pixel,399.5,f),theta,(0,.251),(0,0))
                    error=abs(result['s_m']-s);maximum_glint_bearing_position_error=max(maximum_glint_bearing_position_error,error);assert error<1e-10
    # Unknown focal-calibration error remains visible despite successful spot detection.
    s=.05;h=.251;f=866.;pixel=399.5+f*s/h;wrong_alpha=bearing_from_pixel(pixel,399.5,f*1.01)
    wrong=track_position(wrong_alpha,0,(0,h),(0,0))['s_m']
    report=dict(status='PASS',geometric_cases=count,maximum_position_error_m=maximum_error,maximum_jacobian_error=maximum_jacobian,
        moving_rail_velocity_error_m_s=velocity_error,moving_rail_acceleration_error_m_s2=acceleration_error,
        ideal_glint_bearing_position_error_m=maximum_glint_bearing_position_error,
        example_calibration_bias_m=wrong-s,qualification='Numerical consistency only. No real focus/defocus or hardware precision validation; main CUDA tracker not yet switched to this measurement model.')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
