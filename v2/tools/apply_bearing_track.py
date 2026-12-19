"""Apply the bearing/pitch reference to a glint CSV; optional truth is post-run only.

This offline bridge preserves the upstream accepted mask. It does not claim that
the existing native free-XYZ frontend has been replaced by bearing-only gating.
"""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from bearing_track_geometry import bearing_from_pixel,track_position


def main():
    p=argparse.ArgumentParser();p.add_argument('--glints',type=Path,required=True);p.add_argument('--camera-rig',type=Path,required=True)
    p.add_argument('--track-rig',type=Path,required=True);p.add_argument('--truth',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    camera=json.loads(a.camera_rig.read_text());rig=json.loads(a.track_rig.read_text());k=np.array(camera['k'])
    if rig.get('motion_image_axis','x')!='x':raise ValueError('This reference requires horizontal motion-plane projection')
    raw=list(csv.DictReader(a.glints.open()));rows=[]
    for r in raw:
        row=dict(frame=int(r['frame']),time_s=float(r['time_s']),upstream_accepted=int(r['accepted']),accepted=0,alpha_rad=None,theta_rad=rig['theta_rad'],s_m=None,x_m=None,z_m=None)
        if row['upstream_accepted']:
            points=np.array([[float(r['p1x']),float(r['p1y'])],[float(r['p2x']),float(r['p2y'])]])
            if camera.get('distortion'):points=cv2.undistortPoints(points.reshape(-1,1,2),k,np.array(camera['distortion']),P=k).reshape(2,2)
            alpha=bearing_from_pixel(float(np.mean(points[:,0])),k[0,2],k[0,0])
            try:
                fit=track_position(alpha,rig['theta_rad'],rig['camera_m'],rig['pivot_m'],rig.get('normal_offset_m',0.))
                row.update(accepted=1,alpha_rad=alpha,s_m=fit['s_m'],x_m=float(fit['position_m'][0]),z_m=float(fit['position_m'][1]))
            except ValueError:pass
        rows.append(row)
    if not rows:raise ValueError('Empty input trace')
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'bearing.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    report=dict(frames=len(rows),accepted=sum(r['accepted'] for r in rows),
        qualification='Offline bearing/pitch bridge on upstream accepted glints. Exact preset geometry, no lens/encoder uncertainty, no hardware accuracy or new frontend tracking-rate claim.')
    if a.truth:
        # Tracking inputs and all position estimates are completed before truth is loaded.
        truth=np.loadtxt(a.truth,encoding='utf-8-sig');assert len(truth)==len(rows);errors=[]
        for row,g in zip(rows,truth):
            assert int(g[0])==row['frame']
            if row['accepted']:errors.append(float(np.linalg.norm(np.array([row['x_m'],row['z_m']])-g[[2,4]])))
        report['conditional_position_error_mm']=None if not errors else dict(rmse=float(np.sqrt(np.mean(np.square(errors)))*1000),p95=float(np.quantile(errors,.95)*1000),max=float(max(errors)*1000))
    (a.output/'evaluation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
