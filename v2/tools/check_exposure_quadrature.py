"""Sparse convergence assay. Known per-image seed isolates integration and edge fitting from temporal tracking."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

import imageio_ffmpeg as ff
import numpy as np
import make_sphere_fixtures as raster
from test_sphere_stages import render,state
from evaluate_sphere_stages import frame_fit,projection


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);root=Path(__file__).resolve().parents[1]
    raster.F=raster.focal_from_fov(60,'diagonal');rays=raster.ray_maps([0.]*5);norm=np.sum(rays*rays,-1)
    k=np.array([[raster.F,0,400],[0,raster.F,300],[0,0,1.]])
    env=os.environ.copy();env['PATH']='E:/opencv-cuda-4.13.0/x64/vc17/bin'+os.pathsep+env['PATH']
    records=[]
    for duration in [.015,.030]:
        for index in [0,22,46,70,94]:
            c,_,_=state(index/30,'fast');_,h,radius=projection(c,k,.02)
            for samples in [5,17,33]:
                target=out/f'exp{round(duration*1000)}-frame{index}-n{samples}';target.mkdir(exist_ok=True)
                gray,_,_=render(index/30,dict(kind='fast',exposure_s=duration,exposure_samples=samples),rays,norm,k)
                gray=np.clip(gray,0,255).astype(np.uint8);video=target/'input.mkv'
                writer=ff.write_frames(str(video),(800,600),fps=30,codec='ffv1',quality=None,macro_block_size=1,pix_fmt_out='bgr0')
                writer.send(None);writer.send(np.stack([(gray>>3)*8,(gray>>2)*4,(gray>>3)*8],-1).tobytes());writer.close()
                run=target/'run';result=subprocess.run([str(root/'build/Release/ball_tracker_sphere.exe'),
                    '--input',str(video),'--profile',str(root/'configs/sphere-synthetic-dfov60-camera-xyz.json'),
                    '--output',str(run),'--no-video','--diagnostics','--seed',str(h[0]),str(h[1]),str(radius)],env=env,capture_output=True,text=True,errors='replace')
                if result.returncode:raise RuntimeError(result.stderr)
                points=np.array([[float(e['x']),float(e['y'])] for e in csv.DictReader((run/'sphere_edges.csv').open())]).reshape(-1,2)
                fit=frame_fit(points,h,radius,k,.02)
                row=next(csv.DictReader((run/'sphere_track.csv').open()))
                record=dict(exposure_s=duration,source_frame=index,integration_samples=samples,
                    production_accepted=row['accepted']=='1',data_fit_accepted=bool(fit and fit['accepted']),
                    data_fit_center=fit['center'].tolist() if fit else None,
                    data_fit_error_m=float(np.linalg.norm(fit['center']-c)) if fit else None)
                records.append(record);print(duration,index,samples,record['data_fit_accepted'],record['data_fit_error_m'],flush=True)
    changes=[]
    for duration in [.015,.030]:
        for index in [0,22,46,70,94]:
            group={r['integration_samples']:r for r in records if r['exposure_s']==duration and r['source_frame']==index}
            changes.append(dict(exposure_s=duration,source_frame=index,
                displacement_17_to_33_m=float(np.linalg.norm(np.array(group[17]['data_fit_center'])-group[33]['data_fit_center']))
                    if group[17]['data_fit_center'] is not None and group[33]['data_fit_center'] is not None else None,
                acceptance_17_equals_33=group[17]['data_fit_accepted']==group[33]['data_fit_accepted']))
    (out/'convergence.json').write_text(json.dumps(dict(synthetic_only=True,
        scope='30 one-frame probes with known per-image seed; tests integration/edge-fit convergence, not temporal tracking or acquisition',
        records=records,changes_17_to_33=changes),indent=2))


if __name__=='__main__':main()
