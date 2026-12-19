"""Exact-model local sensitivity; assumed independent 0.1px glint-coordinate noise."""
import argparse
import json
from pathlib import Path
import numpy as np
from glint_geometry import forward,projection_jacobian,solve


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    f=500/np.tan(np.pi/6);k=np.array([[f,0,399.5],[0,f,299.5],[0,0,1.]])
    rows=[]
    for radius,z in [(.005,.1),(.01,.1),(.01,.251),(.01,.5)]:
        for baseline in [.02,.04,.08,.16,.5]:
            c=np.array([0.,0,z]);lights=np.array([[0.,-baseline/2,0],[0,baseline/2,0]])
            points=forward(c,radius,lights,k);gap=np.linalg.norm(points[0]-points[1]);j=projection_jacobian(c,radius,lights,k)
            cov=.1**2*np.linalg.inv(j.T@j);far=np.sqrt(f*radius*baseline/(2*gap))
            paraxial=(radius+np.sqrt(radius**2+2*f*radius*baseline/gap))/2
            biases={}
            for name,rad,lamp,cal in [('radius_plus1pct',radius*1.01,lights,k),('baseline_plus1pct',radius,lights*1.01,k),('focal_plus1pct',radius,lights,np.diag([1.01,1.01,1.])@k)]:
                cal=cal.copy()
                if name=='focal_plus1pct':cal[0,2]=k[0,2];cal[1,2]=k[1,2]
                fit=solve(points,rad,lamp,cal);biases[name]=float((fit['center'][2]-z)*1000)
            rows.append(dict(radius_m=radius,baseline_m=baseline,depth_m=z,gap_px=float(gap),depth_sigma_mm=float(np.sqrt(cov[2,2])*1000),
                far_depth_bias_mm=float((far-z)*1000),paraxial_depth_bias_mm=float((paraxial-z)*1000),resolvable_current_gate=bool(gap>3),calibration_depth_bias_mm=biases))
    a.output.write_text(json.dumps(dict(pixel_sigma_assumed=.1,qualification='Exact point-emitter model, on-axis, known calibration. No image noise realization or real-hardware precision claim.',cases=rows),indent=2))


if __name__=='__main__':main()
