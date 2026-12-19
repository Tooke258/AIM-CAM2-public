"""Numerical example with explicitly fictitious calibration, never real metric measurements."""
import argparse
import copy
import json
import math
from pathlib import Path

import cv2
import numpy as np

from rail_spatial import RailSpatialSolver


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    config=json.loads(a.config.read_text())
    if config.get('synthetic_only') is not True:
        p.error('Use the supplied synthetic example, not real calibration')
    # This teaching example fixes a simple zero-offset, x-z rail at 200 mm.
    expected=dict(pivot_camera_m=[0.,0.,.2],axis_at_zero_camera=[1.,0.,0.],
                  pitch_axis_camera=[0.,1.,0.],ball_center_offset_at_zero_camera_m=[0.,0.,0.])
    if any(config['rail'][k]!=v for k,v in expected.items()) or config['camera']['distortion_model']!='brown_conrady':
        p.error('Example expects the provided synthetic geometry and Brown-Conrady model')
    rows=[]
    for theta in [-math.pi/6,0.,math.pi/6]:
        c=copy.deepcopy(config);c['rail']['fixed_pitch_rad']=theta
        solver=RailSpatialSolver(c)
        for s in [-.08,0.,.08]:
            point=np.array([s*math.cos(theta),0.,.2-s*math.sin(theta)])
            pixel,_=cv2.projectPoints(point.reshape(1,1,3),np.zeros(3),np.zeros(3),
                                      np.array(c['camera']['matrix']),np.array(c['camera']['distortion']))
            result=solver.solve(pixel.reshape(2))
            if not result['geometry_valid'] or result['metric_valid']:
                raise RuntimeError('Synthetic example must compute only a provisional candidate')
            rows.append(dict(input_along_rail_m=s,pitch_rad=theta,input_position_camera_m=point.tolist(),
                             input_pixel=pixel.reshape(2).tolist(),result=result,
                             numerical_position_difference_m=float(np.linalg.norm(np.array(result['candidate_position_camera_m'])-point))))
    output=dict(qualification='Entirely synthetic illustration; numerical consistency is not physical accuracy.',
                examples=rows,maximum_numerical_difference_m=max(r['numerical_position_difference_m'] for r in rows),
                supplied_state_conversion=RailSpatialSolver(config).state_vectors(.05,.1,.2,.3,.2,.1),
                supplied_states_are_not_estimated_from_video=True,cv2_version=cv2.__version__)
    a.output.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(examples=len(rows),maximum_numerical_difference_m=output['maximum_numerical_difference_m'],
                         real_measurements=False)),flush=True)


if __name__=='__main__':
    main()
