"""Matched-input descriptive comparison of existing edge and active-glint pipelines.

Seven versions of one repaired 45-degree sequence are sensitivity controls, not
seven independent physical scenes. Initial seeds use frame zero only. Ground
truth is excluded from all native runs and used after execution for evaluation.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import cv2
import imageio_ffmpeg as ff
import numpy as np
from PIL import Image
from bearing_track_geometry import bearing_from_pixel,track_position
from evaluate_sphere_stages import projection
from glint_geometry import forward


def summary(values):
    values=np.asarray(values,dtype=float)
    if not len(values):return None
    return dict(n=len(values),mean=float(values.mean()),rmse=float(np.sqrt(np.mean(values**2))),p50=float(np.quantile(values,.5)),p95=float(np.quantile(values,.95)),max=float(values.max()))


def evaluate_results(out,fixture,rig,rail,k,manifest,executions):
    # Load complete trajectory for the first time after all native execution.
    truth=np.loadtxt(fixture/'ball_track.txt',encoding='utf-8-sig');all_records=[]
    for execution in executions:
        rows=list(csv.DictReader((out/execution['trace']).open()));series={name:[] for name in ['xyz','bearing']};compute_times=[]
        if len(rows)!=len(truth):raise ValueError('Trace and truth frame counts differ')
        for i,(row,g) in enumerate(zip(rows,truth)):
            assert int(row['frame'])==int(g[0])==i
            assert abs(float(row['time_s'])-g[1])<.0001
            accepted=row['accepted']=='1';actual=np.array([g[2],-g[3],.2-g[4]])
            estimated=np.array([float(row[f'camera_{axis}_m']) for axis in 'xyz']) if accepted else None
            direct_error=None if estimated is None else float(np.linalg.norm(estimated-actual)*1000)
            if execution['mode']=='glint':
                if accepted:
                    points=np.array([[float(row['p1x']),float(row['p1y'])],[float(row['p2x']),float(row['p2y'])]])
                    if rig.get('distortion'):points=cv2.undistortPoints(points.reshape(-1,1,2),k,np.array(rig['distortion']),P=k).reshape(2,2)
                    coordinate=float(np.mean(points[:,0]))
                else:coordinate=None
            else:coordinate=float(row['center_x']) if accepted else None
            converted=None;compute_ms=0.
            if coordinate is not None:
                begin=time.perf_counter()
                position=None
                try:
                    alpha=bearing_from_pixel(coordinate,k[0,2],k[0,0]);fit=track_position(alpha,rail['theta_rad'],rail['camera_m'],rail['pivot_m'],rail.get('normal_offset_m',0.))
                    position=fit['position_m']
                except ValueError:pass
                compute_ms=(time.perf_counter()-begin)*1000
                if position is not None:converted=float(np.linalg.norm(position-g[[2,4]])*1000)
            compute_times.append(compute_ms)
            base=dict(frame=i,time_s=float(row['time_s']),accepted=accepted,error_mm=direct_error)
            series['xyz'].append(base);series['bearing'].append(dict(base,accepted=accepted and converted is not None,error_mm=converted,bearing_compute_ms=compute_ms))
        for output_mode,values in series.items():
            selected=[r['error_mm'] for r in values if r['accepted']];latency=[float(r['process_ms']) for r in rows[10:]]
            if output_mode=='bearing':latency=[x+delta for x,delta in zip(latency,compute_times[10:])]
            record=dict(case=execution['case'],mode=execution['mode'],position_model=output_mode,frames=len(values),accepted=len(selected),
                accurate_2mm=sum(e<=2 for e in selected),error_mm=summary(selected),native_process_ms=summary([float(r['process_ms']) for r in rows[10:]]),
                software_compute_ms=summary(latency),series=values,input_sha256=execution['input_sha256'])
            all_records.append(record)
    results=dict(manifest=manifest,records=all_records)
    (out/'results.json').write_text(json.dumps(results,indent=2));(out/'checks.json').write_text(json.dumps(dict(execution='PASS',physical_scenes=1,cases=7,native_runs=len(executions),frames_per_method=840,output_variants=len(all_records)),indent=2))
    for r in all_records:
        if r['position_model']=='bearing':print(r['case'],r['mode'],r['accepted'],r['error_mm'],flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--fixture',type=Path,required=True);p.add_argument('--glint-rig',type=Path,required=True)
    p.add_argument('--track-rig',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--evaluate-only',action='store_true');a=p.parse_args()
    fixture=a.fixture.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);root=Path(__file__).resolve().parents[1]
    if json.loads((fixture/'progress.json').read_text())['status']!='finished':raise ValueError('Render is incomplete')
    rig=json.loads(a.glint_rig.read_text());rail=json.loads(a.track_rig.read_text());k=np.array(rig['k'])
    if a.evaluate_only:
        manifest=json.loads((out/'manifest.json').read_text());executions=json.loads((out/'executions.json').read_text())
        for filename,key in [('ball_tracker_sphere.exe','edge_executable_sha256'),('ball_tracker_glint.exe','glint_executable_sha256')]:
            if hashlib.sha256((root/'build/Release'/filename).read_bytes()).hexdigest()!=manifest[key]:raise ValueError('Executable differs from recorded run')
        for execution in executions:
            command=json.loads((out/Path(execution['trace']).parent/'command.json').read_text());video=Path(command[command.index('--input')+1])
            if hashlib.sha256(video.read_bytes()).hexdigest()!=execution['input_sha256']:raise ValueError('Input differs from recorded run')
        evaluate_results(out,fixture,rig,rail,k,manifest,executions);return
    # Only the first known pose is made available to initialization.
    first=np.loadtxt(fixture/'ball_track.txt',encoding='utf-8-sig',max_rows=1);c0=np.array([first[2],-first[3],.2-first[4]])
    rig['seed']=forward(c0,rig['radius'],np.array(rig['lights']),k).tolist()
    _,ellipse,radius=projection(c0,k,rig['radius'])
    profile=json.loads((root/'configs/sphere-synthetic-dfov60-camera-xyz.json').read_text())
    profile.update(profile_id='matched-repaired-pitch45-edges',intrinsics_source='assumed_intrinsics',ball_diameter_m=rig['radius']*2)
    profile['assumed_intrinsics']=dict(fx_px=k[0,0],fy_px=k[1,1],cx_px=k[0,2],cy_px=k[1,2])
    profile['motion_plane']=dict(origin_camera_m=[0.,0.,.2],axis_x_camera=[1.,0.,0.],axis_y_camera=[0.,0.,-1.])
    (out/'edge-profile.json').write_text(json.dumps(profile,indent=2));(out/'glint-rig.json').write_text(json.dumps(rig,indent=2));(out/'track-rig.json').write_text(json.dumps(rail,indent=2))
    cases=[dict(id='clean_lossless'),dict(id='h264_crf18'),dict(id='rgb565'),dict(id='rgb565_noise255_seed20261101',noise=2.55,seed=20261101),
        dict(id='rgb565_noise255_seed73193',noise=2.55,seed=73193),dict(id='rgb565_blur06',blur=.6),dict(id='rgb565_blur10',blur=1.)]
    images=[np.array(Image.open(path).convert('RGB')) for path in sorted((fixture/'frames').glob('*.png'))]
    if len(images)!=120:raise ValueError('Expected the complete 120-frame repaired fixture')
    videos={}
    for case in cases:
        if case['id']=='h264_crf18':videos[case['id']]=fixture/'V01_np_clean.mp4';continue
        target=out/'inputs'/(case['id']+'.mkv');target.parent.mkdir(exist_ok=True)
        rng=np.random.default_rng(case.get('seed',258));writer=ff.write_frames(str(target),(800,600),fps=30,codec='ffv1',quality=None,macro_block_size=1,pix_fmt_out='bgr0');writer.send(None)
        for original in images:
            image=original.copy()
            if 'blur' in case:image=cv2.GaussianBlur(image,(0,0),case['blur'],borderType=cv2.BORDER_REFLECT_101)
            if 'noise' in case:image=np.clip(image.astype(float)+rng.normal(0,case['noise'],image.shape),0,255).astype(np.uint8)
            if case['id'].startswith('rgb565'):
                image[:,:,0]=(image[:,:,0]>>3)*8;image[:,:,1]=(image[:,:,1]>>2)*4;image[:,:,2]=(image[:,:,2]>>3)*8
            writer.send(image.tobytes())
        writer.close();videos[case['id']]=target
    del images
    ticks=out/'timestamps.csv'
    with ticks.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['frame_index','frame_id','timestamp_ticks'])
        for i in range(120):w.writerow([i,100+i,18000000000000000000+3000*i])
    timing=out/'timing.json';timing.write_text(json.dumps(dict(format_version=1,profile_id='matched-input-uniform-synthetic',tick_hz=90000,nominal_fps=30,event='vsync_rising',exposure_mapping_status='unknown',synthetic_only=1)))
    edge_exe=root/'build/Release/ball_tracker_sphere.exe';glint_exe=root/'build/Release/ball_tracker_glint.exe'
    env=os.environ.copy();env['PATH']='E:/opencv-cuda-4.13.0/x64/vc17/bin'+os.pathsep+env['PATH']
    manifest=dict(cases=cases,physical_scenes=1,frames_per_case=120,initialization='Same known frame-zero pose only: exact projected ellipse for edges and exact point-source glint pair for glints; no later truth input',
        timebase='Same synthetic uint64 90kHz timestamps, 3000 ticks/frame; exposure mapping unknown',
        edge_executable_sha256=hashlib.sha256(edge_exe.read_bytes()).hexdigest(),glint_executable_sha256=hashlib.sha256(glint_exe.read_bytes()).hexdigest(),
        render_configuration=json.loads((fixture/'render_settings.json').read_text()),
        qualification='One repaired synthetic trajectory, exact preset calibration; Gaussian blur is an image-domain control, not a physical focus/PSF simulation. Fixed thresholds, no per-case tuning.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    executions=[];modes=['legacy','local','consensus','glint']
    for i,case in enumerate(cases):
        video=videos[case['id']];input_hash=hashlib.sha256(video.read_bytes()).hexdigest()
        for mode in modes[i%4:]+modes[:i%4]:
            run=out/'runs'/case['id']/mode
            if mode=='glint':command=[str(glint_exe),'--input',str(video),'--rig',str(out/'glint-rig.json'),'--output',str(run)]
            else:command=[str(edge_exe),'--input',str(video),'--profile',str(out/'edge-profile.json'),'--output',str(run),'--seed',str(ellipse[0]),str(ellipse[1]),str(radius),'--edge-mode',mode,'--no-video']
            command+=['--timestamps',str(ticks),'--timing-profile',str(timing)]
            result=subprocess.run(command,env=env,capture_output=True,text=True,errors='replace');run.mkdir(parents=True,exist_ok=True)
            (run/'native.log').write_text(result.stdout+result.stderr);(run/'command.json').write_text(json.dumps(command,indent=2))
            if result.returncode:raise RuntimeError(case['id']+'/'+mode+'\n'+result.stdout+result.stderr)
            path=run/('glints.csv' if mode=='glint' else 'sphere_track.csv');rows=list(csv.DictReader(path.open()));assert len(rows)==120
            executions.append(dict(case=case['id'],mode=mode,input_sha256=input_hash,trace=str(path.relative_to(out))))
            (out/'executions.json').write_text(json.dumps(executions,indent=2));print('RUN',case['id'],mode,flush=True)
    evaluate_results(out,fixture,rig,rail,k,manifest,executions)



if __name__=='__main__':main()
