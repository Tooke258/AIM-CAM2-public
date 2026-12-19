"""Independent reflected-ray and noiseless inverse checks; finite-difference sensitivity."""
import argparse
import json
from pathlib import Path
import numpy as np
from glint_geometry import forward,reflection_point,solve,projection_jacobian


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    f=500/np.tan(np.pi/6);k=np.array([[f,0,399.5],[0,f,299.5],[0,0,1.]])
    records=[]
    for radius,baseline,z,x,y in [(.01,.5,.251,-.05,0),(.01,.5,.251,.10,.03),(.005,.04,.1,.02,0),(.005,.04,.3,.02,-.02),(.01,.08,.6,0,0)]:
        c=np.array([x,y,z]);lights=np.array([[0,-baseline/2,0],[0,baseline/2,0]])
        points=forward(c,radius,lights,k);errors=[]
        for light in lights:
            point=reflection_point(c,radius,light);n=(point-c)/radius
            incoming=(point-light)/np.linalg.norm(point-light);outgoing=-point/np.linalg.norm(point)
            reflected=incoming-2*(incoming@n)*n;errors.append(float(np.linalg.norm(reflected-outgoing)))
        fitted=solve(points,radius,lights,k);error=float(np.linalg.norm(fitted['center']-c))
        assert max(errors)<1e-9 and fitted['accepted'] and error<1e-7,(errors,error)
        cov=.1**2*np.linalg.inv(projection_jacobian(c,radius,lights,k).T@projection_jacobian(c,radius,lights,k))
        gap=float(np.linalg.norm(points[0]-points[1]));approx=f*radius*baseline/(2*z*z)
        records.append(dict(radius_m=radius,baseline_m=baseline,center_m=c.tolist(),gap_px=gap,far_approx_gap_px=approx,
            reflected_ray_error=max(errors),inverse_error_m=error,depth_sigma_m=float(np.sqrt(cov[2,2])),
            paraxial_gap_px=f*radius*baseline/(2*z*(z-radius)),midpoint_bias_px=float(np.linalg.norm(np.mean(points,axis=0)-((k@c)[:2]/c[2])))))
    # Confirm near-axis far-field slope approaches -2, rather than assuming it at all baselines.
    lights=np.array([[0,-.02,0],[0,.02,0]]);zs=np.array([1.,2.,4.,8.])
    gaps=[np.linalg.norm(np.diff(forward([0,0,z],.005,lights,k),axis=0)) for z in zs]
    slope=float(np.polyfit(np.log(zs),np.log(gaps),1)[0]);assert abs(slope+2)<.01
    result=dict(status='PASS',cases=records,asymptotic_log_slope=slope,qualification='Point emitters, exact sphere and known calibration; pixel sigma 0.1 is an assumption, not observed hardware precision')
    (a.output/'geometry-checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
