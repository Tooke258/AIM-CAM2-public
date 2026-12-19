"""Replay polarized RGB intensity images, never Stokes/truth-derived edges, into CUDA tracker."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import imageio_ffmpeg as ff
import numpy as np
from PIL import Image
from evaluate_sphere_stages import evaluate,projection


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--modes',nargs='+',choices=['legacy','local','consensus'],default=['legacy','local','consensus'])
    p.add_argument('--selection',type=Path,help='Optional list of render/analyzer_deg pairs from study results')
    args=p.parse_args();source=args.study.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    data=json.loads((source/'results.json').read_text())
    if json.loads((source/'progress.json').read_text())['status']!='finished':raise RuntimeError('Incomplete render')
    selected=None if args.selection is None else json.loads(args.selection.read_text())
    cases=data['cases'] if selected is None else [r for r in data['cases'] if any(r['render']==v['render'] and r['analyzer_deg']==v['analyzer_deg'] for v in selected)]
    profile=json.loads((source/'profile.json').read_text());a=profile['assumed_intrinsics']
    k=np.array([[a['fx_px'],0,a['cx_px']],[0,a['fy_px'],a['cy_px']],[0,0,1.]])
    # Evaluate sphere center from the independent analytic fixture geometry. Same transform as exported profile axes.
    cv=np.column_stack([profile['motion_plane']['axis_x_camera'],np.cross(profile['motion_plane']['axis_y_camera'],profile['motion_plane']['axis_x_camera']),profile['motion_plane']['axis_y_camera']])
    camera_origin=np.array(profile['motion_plane']['origin_camera_m'])
    angle=-math.radians(12);co,si=math.cos(angle),math.sin(angle);rotation=np.array([[co,0,si],[0,1,0],[-si,0,co]])
    exe=Path(__file__).resolve().parents[1]/'build/Release/ball_tracker_sphere.exe';exe_hash=hashlib.sha256(exe.read_bytes()).hexdigest()
    env=os.environ.copy();env['PATH']='E:/opencv-cuda-4.13.0/x64/vc17/bin'+os.pathsep+env['PATH'];records=[]
    for i,case in enumerate(cases):
        identifier=case['render']+'-analyzer'+str(case['analyzer_deg']);fixture=out/'fixtures'/identifier;fixture.mkdir(parents=True,exist_ok=True)
        stokes=np.load(source/'renders'/(case['render']+'.npz'))['stokes']
        theta=case['analyzer_deg'];linear=stokes[0] if theta is None else .5*(stokes[0]+stokes[1]*math.cos(math.radians(theta*2))+stokes[2]*math.sin(math.radians(theta*2)))
        linear=np.clip(linear*case['common_gain'],0,1);rgb=np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
        rgb=np.rint(rgb*255).astype(np.uint8);rgb[:,:,0]=(rgb[:,:,0]>>3)*8;rgb[:,:,1]=(rgb[:,:,1]>>2)*4;rgb[:,:,2]=(rgb[:,:,2]>>3)*8
        Image.fromarray(rgb).save(fixture/'image.png')
        video=fixture/'input.mkv';writer=ff.write_frames(str(video),(800,600),fps=30,codec='ffv1',quality=None,macro_block_size=1,pix_fmt_out='bgr0');writer.send(None);writer.send(rgb.tobytes());writer.close()
        t=case['frame']/30;x=.055*math.sin(1.5*t-.6);v=.0825*math.cos(1.5*t-.6);acc=-.12375*math.sin(1.5*t-.6)
        c=camera_origin+cv@(rotation@np.array([x,0,.02])+[0,0,.28]);vc=cv@rotation@[v,0,0];ac=cv@rotation@[acc,0,0]
        truth=[dict(frame=0,time_s=0.,source_frame=case['frame'],visible=1,partial=0,derivative_valid=1,
            **{f'camera_{axis}_m':float(c[j]) for j,axis in enumerate('xyz')},
            **{f'camera_v{axis}_m_s':float(vc[j]) for j,axis in enumerate('xyz')},
            **{f'camera_a{axis}_m_s2':float(ac[j]) for j,axis in enumerate('xyz')})]
        (fixture/'truth.json').write_text(json.dumps(truth,indent=2));(fixture/'profile.json').write_text(json.dumps(profile,indent=2))
        (fixture/'timestamps.csv').write_text('frame_index,frame_id,timestamp_ticks\n0,100,18000000000000000000\n')
        (fixture/'timing.json').write_text(json.dumps(dict(format_version=1,profile_id='mitsuba-single-frame-synthetic',tick_hz=90000,nominal_fps=30,event='vsync_rising',exposure_mapping_status='unknown',synthetic_only=1)))
        _,h,r=projection(c,k,.02);runs={}
        for mode in args.modes:
            target=out/'runs'/identifier/mode
            command=[str(exe),'--input',str(video),'--profile',str(fixture/'profile.json'),'--output',str(target),'--timestamps',str(fixture/'timestamps.csv'),
                '--timing-profile',str(fixture/'timing.json'),'--seed',str(h[0]),str(h[1]),str(r),'--edge-mode',mode,'--no-video','--diagnostics']
            result=subprocess.run(command,env=env,capture_output=True,text=True,errors='replace')
            if result.returncode:raise RuntimeError(result.stdout+result.stderr)
            (target/'native.log').write_text(result.stdout+result.stderr);(target/'command.json').write_text(json.dumps(command,indent=2))
            metrics=evaluate(target,truth,profile);row=next(csv.DictReader((target/'sphere_track.csv').open()))
            estimate=np.array([float(row[f'camera_{ax}_m']) for ax in 'xyz']);accepted=row['accepted']=='1'
            runs[mode]=dict(accepted=accepted,error_mm=float(np.linalg.norm(estimate-c)*1000) if accepted else None,metrics=metrics)
        records.append(dict(id=identifier,optics=case,runs=runs,input_pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),input_file_sha256=hashlib.sha256(video.read_bytes()).hexdigest()))
        (out/'results.json').write_text(json.dumps(dict(synthetic_only=True,executable_sha256=exe_hash,cases=records,
            qualification='One frame per known-seed probe. Only rendered RGB intensity enters tracker. No temporal tracking/CMOS or physical accuracy acceptance.'),indent=2))
        (out/'progress.json').write_text(json.dumps(dict(status='running',completed=i+1,total=len(cases))))
        print(i+1,len(cases),identifier,[(m,runs[m]['error_mm']) for m in args.modes],flush=True)
    (out/'progress.json').write_text(json.dumps(dict(status='finished',completed=len(cases),total=len(cases))))


if __name__=='__main__':main()
