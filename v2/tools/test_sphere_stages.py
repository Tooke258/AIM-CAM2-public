"""Deterministic subpixel, image-formation and association stress study; local CPU/CUDA only."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

import imageio_ffmpeg as ff
import numpy as np
import make_sphere_fixtures as raster
from evaluate_sphere_stages import evaluate,projection


def state(t,kind='normal'):
    t=np.asarray(t);zero=np.zeros_like(t)
    if kind=='stationary':
        return np.stack([zero+.037,zero+.006,zero+.303],-1),np.stack([zero]*3,-1),np.stack([zero]*3,-1)
    frequency=4. if kind=='fast' else 1.4
    x=.055*np.sin(frequency*t+.2);vx=.055*frequency*np.cos(frequency*t+.2);ax=-.055*frequency**2*np.sin(frequency*t+.2)
    y=.006+.003*np.sin(1.1*t);vy=.0033*np.cos(1.1*t);ay=-.00363*np.sin(1.1*t)
    z=.3+.02*np.sin(1.8*t+.3);vz=.036*np.cos(1.8*t+.3);az=-.0648*np.sin(1.8*t+.3)
    if kind=='reversal':
        x=np.where(t<2,-.045+.045*t,.045-.045*(t-2));vx=np.where(t<2,zero+.045,zero-.045);ax=zero
        y=zero+.006;vy=zero;ay=zero;z=zero+.3;vz=zero;az=zero
    return np.stack([x,y,z],-1),np.stack([vx,vy,vz],-1),np.stack([ax,ay,az],-1)


def render(t,case,rays,norm,k):
    """Independent tangent-free ray/surface intersection, row-time and exposure integration."""
    yy,xx=np.mgrid[:600,:800];background=np.full((600,800),24.,np.float32)
    if case.get('rails'):
        background+=9*np.sin(xx*.04)*np.cos(yy*.037)
        background[np.abs(yy-(.16*xx+230))<2]=120
        background[np.abs(yy-(-.12*xx+395))<2]=135
    i=round(t*30);visible=not(case.get('occlusion') and 45<=i<55)
    if case.get('replacement') and 45<=i<75:visible=False
    c,_,_=state(t,case.get('kind','normal'));_,ellipse,radius=projection(c,k,.02)
    # Padding covers fast motion during exposure and rolling readout.
    bound=radius*1.2+24
    left,right=max(0,int(ellipse[0]-bound)),min(800,int(ellipse[0]+bound+1))
    top,bottom=max(0,int(ellipse[1]-bound)),min(600,int(ellipse[1]+bound+1))
    image=background.copy()
    if visible:
        ray=rays[:,top:bottom,left:right];rn=norm[:,top:bottom,left:right]
        exposure=case.get('exposure_s',0);samples=case.get('exposure_samples',5)
        times=((np.arange(samples)+.5)/samples-.5)*exposure if exposure else [0.]
        accumulated=np.zeros((bottom-top,right-left),np.float32)
        for offset in times:
            row_time=t+offset+(np.arange(top,bottom)-300)*case.get('readout_s',0)/600
            centers,_,_=state(row_time,case.get('kind','normal'));centers=centers[None,:,None,:]
            dot=np.sum(ray*centers,-1);cc=np.sum(centers*centers,-1)-.02**2
            delta=dot*dot-cc*rn;mask=(delta>=0)&(dot>0)
            distance=(dot-np.sqrt(np.maximum(delta,0)))/rn
            surface=distance[...,None]*ray-centers
            angle=case.get('rotation_rad_s',0)*row_time[None,:,None]
            sx=surface[...,0]*np.cos(angle)-surface[...,1]*np.sin(angle)
            sy=surface[...,0]*np.sin(angle)+surface[...,1]*np.cos(angle)
            shade=205+12*np.sin(sx/.02*8)*np.cos(sy/.02*7)
            if case.get('glare'):
                shade+=90*np.exp(-((sx-.006*np.sin(3*t))**2+(sy+.004)**2)/(2*.004**2))
            contrast=case.get('contrast',1)
            bg=background[top:bottom,left:right]
            accumulated+=np.mean(np.where(mask,bg+(shade-bg)*contrast,bg),axis=0)/len(times)
        if case.get('occlusion') and 75<=i<85:
            accumulated[:,np.arange(left,right)<ellipse[0]]=background[top:bottom,left:right][:,np.arange(left,right)<ellipse[0]]
        image[top:bottom,left:right]=accumulated
    if case.get('replacement') and 45<=i<90:
        # A second, visually identical stationary sphere replaces the hidden target near its last location.
        fake,_,_=state(44/30);image=np.maximum(image,raster.render(fake,[0.]*5,rays,True,False))
    if case.get('blur_sigma'):
        sigma=case['blur_sigma'];weights=np.exp(-np.arange(-4,5)**2/(2*sigma*sigma));weights/=sum(weights)
        padded=np.pad(image,((0,0),(4,4)),mode='edge');image=sum(w*padded[:,j:j+800] for j,w in enumerate(weights))
        padded=np.pad(image,((4,4),(0,0)),mode='edge');image=sum(w*padded[j:j+600,:] for j,w in enumerate(weights))
    return image,visible,bool(case.get('occlusion') and 75<=i<85)


def generate(out):
    raster.F=raster.focal_from_fov(60,'diagonal');rays=raster.ray_maps([0.]*5);norm=np.sum(rays*rays,axis=-1)
    k=np.array([[raster.F,0,400],[0,raster.F,300],[0,0,1.]])
    definitions=[dict(name='clean_rgb888_ffv1',rgb888=True),dict(name='clean_rgb565_ffv1'),
        dict(name='clean_rgb565_h264',codec='libx264'),dict(name='stationary',kind='stationary'),
        dict(name='stationary_noise8',kind='stationary',noise=8),dict(name='noise3',noise=3),dict(name='noise8',noise=8),
        dict(name='low_contrast',contrast=.18),dict(name='defocus_1p2',blur_sigma=1.2),
        dict(name='rotating_texture',rotation_rad_s=8),dict(name='glare',glare=True),dict(name='rails',rails=True),
        dict(name='fast_sharp',kind='fast'),dict(name='fast_exposure5ms',kind='fast',exposure_s=.005),
        dict(name='fast_exposure15ms',kind='fast',exposure_s=.015),dict(name='fast_exposure30ms',kind='fast',exposure_s=.030),
        dict(name='fast_rolling20ms',kind='fast',exposure_s=.005,readout_s=.020),
        dict(name='occlusion',occlusion=True),dict(name='similar_ball_replacement',replacement=True),
        dict(name='abrupt_reversal',kind='reversal')]
    manifest=[]
    for case in definitions:
        target=out/case['name'];target.mkdir(parents=True,exist_ok=True)
        path=target/('input.mp4' if case.get('codec') else 'input.mkv')
        settings=target/'render-settings.json';expected=dict(case=case,exposure_sampling='five_equal_interval_midpoints_v2')
        cached_settings=json.loads(settings.read_text()) if settings.exists() else None
        compatible=cached_settings==expected or (cached_settings is None and not case.get('exposure_s'))
        if (target/'truth.json').exists() and path.exists() and compatible:
            settings.write_text(json.dumps(expected,indent=2))
            manifest.append(dict(**case,video=str(path.relative_to(out))));continue
        rng=np.random.default_rng(73193);truth=[]
        writer=ff.write_frames(str(path),(800,600),fps=30,codec=case.get('codec','ffv1'),
            quality=9 if case.get('codec') else None,macro_block_size=1,pix_fmt_out='yuv420p' if case.get('codec') else 'bgr0')
        writer.send(None)
        for i in range(120):
            t=i/30;image,visible,partial=render(t,case,rays,norm,k)
            if case.get('noise'):image+=rng.normal(0,case['noise'],image.shape).astype(np.float32)
            gray=np.clip(image,0,255).astype(np.uint8)
            rgb=np.stack([gray]*3,-1) if case.get('rgb888') else np.stack([(gray>>3)*8,(gray>>2)*4,(gray>>3)*8],-1)
            writer.send(rgb.tobytes());c,v,a=state(t,case.get('kind','normal'));nc,_,_=state(t+1/30,case.get('kind','normal'))
            truth.append(dict(frame=i,time_s=t,visible=int(visible),partial=int(partial),
                derivative_valid=int(not(case.get('kind')=='reversal' and i==60)),
                **{f'camera_{axis}_m':float(c[j]) for j,axis in enumerate('xyz')},
                **{f'camera_v{axis}_m_s':float(v[j]) for j,axis in enumerate('xyz')},
                **{f'camera_a{axis}_m_s2':float(a[j]) for j,axis in enumerate('xyz')},
                **{f'next_camera_{axis}_m':float(nc[j]) for j,axis in enumerate('xyz')}))
        writer.close();(target/'truth.json').write_text(json.dumps(truth))
        settings.write_text(json.dumps(expected,indent=2))
        manifest.append(dict(**case,video=str(path.relative_to(out))));print('Generated',case['name'],flush=True)
    (out/'manifest.json').write_text(json.dumps(dict(format_version=1,synthetic_only=True,
        renderer='independent 16-subpixel ray/surface intersections; 5 equal-interval exposure midpoints; exact per-row midpoint model',
        note='Illustrative image formation, not measured OV2640 noise/shutter/readout. Initial seed is given once; no per-frame truth enters tracker.',cases=manifest),indent=2))
    return manifest


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);root=Path(__file__).resolve().parents[1]
    progress=out/'progress.json'
    progress.write_text(json.dumps(dict(status='generating',started_utc=time.time())))
    manifest=generate(out/'fixtures');exe=root/'build/Release/ball_tracker_sphere.exe'
    fingerprint={str(path.relative_to(out/'fixtures')):hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (out/'fixtures').rglob('*') if path.is_file()}
    (out/'fixture-fingerprints.json').write_text(json.dumps(fingerprint,indent=2))
    env=os.environ.copy();env['PATH']='E:/opencv-cuda-4.13.0/x64/vc17/bin'+os.pathsep+env['PATH']
    profile=json.loads((root/'configs/sphere-synthetic-dfov60-camera-xyz.json').read_text())
    selected=out/'profile.json';selected.write_text(json.dumps(profile,indent=2))
    ticks=out/'uniform-timestamps.csv';timing=out/'timing.json'
    with ticks.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['frame_index','frame_id','timestamp_ticks'])
        for i in range(120):w.writerow([i,100+i,18000000000000000000+i*3000])
    timing.write_text(json.dumps(dict(format_version=1,profile_id='synthetic-uniform-frame-reference',tick_hz=90000,
        nominal_fps=30,event='vsync_rising',exposure_mapping_status='unknown',synthetic_only=1),indent=2))
    a=profile['assumed_intrinsics'];k=np.array([[a['fx_px'],0,a['cx_px']],[0,a['fy_px'],a['cy_px']],[0,0,1.]])
    results={};checks=[]
    for case in manifest:
        name=case['name'];progress.write_text(json.dumps(dict(status='running',current=name,completed=len(results))))
        target=out/'runs'/name;truth=json.loads((out/'fixtures'/name/'truth.json').read_text())
        c=np.array([truth[0][f'camera_{axis}_m'] for axis in 'xyz']);_,h,r=projection(c,k,.02)
        command=[str(exe),'--input',str(out/'fixtures'/case['video']),'--profile',str(selected),'--output',str(target),
            '--no-video','--seed',str(h[0]),str(h[1]),str(r),'--diagnostics','--timestamps',str(ticks),'--timing-profile',str(timing)]
        result=subprocess.run(command,env=env,capture_output=True,text=True,errors='replace')
        target.mkdir(parents=True,exist_ok=True);(target/'native.log').write_text(result.stdout+result.stderr)
        if result.returncode:raise RuntimeError((name,result.stderr))
        results[name]=evaluate(target,truth,profile)
        (out/'results.json').write_text(json.dumps(dict(synthetic_only=True,executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),cases=results),indent=2),encoding='utf-8')
        print(name,'coverage',results[name]['full_accurate_rate_2mm'],'hidden accepted',results[name]['hidden_accepted'],flush=True)
        if name=='clean_rgb565_ffv1':
            control=out/'runs/diagnostics-off';command[command.index('--output')+1]=str(control);command.remove('--diagnostics')
            plain=subprocess.run(command,env=env,capture_output=True,text=True,errors='replace');assert plain.returncode==0,plain.stderr
            left=list(csv.DictReader((target/'sphere_track.csv').open()));right=list(csv.DictReader((control/'sphere_track.csv').open()))
            assert len(left)==len(right)
            for x,y in zip(left,right):
                for key in x:
                    if not key.endswith('_ms'):assert x[key]==y[key],(key,x[key],y[key])
            checks.append('diagnostics on/off: every non-timing output identical')
    assert results['clean_rgb565_ffv1']['full_accurate_rate_2mm']==1
    assert results['clean_rgb565_ffv1']['posterior_position_m']['p95']<.001
    assert results['clean_rgb565_ffv1']['frame_only_position_m']['p95']<.001
    assert results['occlusion']['hidden_accepted']==0 and results['occlusion']['partial_accepted']==0
    # Identical lossless video, deliberately falling back to its millisecond-quantized container PTS.
    fixture=out/'fixtures/clean_rgb565_ffv1';truth=json.loads((fixture/'truth.json').read_text())
    c=np.array([truth[0][f'camera_{axis}_m'] for axis in 'xyz']);_,h,r=projection(c,k,.02)
    target=out/'runs/video_pts_control'
    command=[str(exe),'--input',str(fixture/'input.mkv'),'--profile',str(selected),'--output',str(target),
        '--no-video','--seed',str(h[0]),str(h[1]),str(r),'--diagnostics']
    result=subprocess.run(command,env=env,capture_output=True,text=True,errors='replace');assert result.returncode==0,result.stderr
    results['video_pts_control']=evaluate(target,truth,profile,max_timestamp_error_s=.001)
    (out/'results.json').write_text(json.dumps(dict(synthetic_only=True,
        executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),cases=results),indent=2),encoding='utf-8')
    checks+=['clean baseline coverage and frame-only precision','unobservable target rejection without distractor']
    (out/'checks.json').write_text(json.dumps(dict(checks='PASS',items=checks,
        interpretation='Stress failures are measured results, not silently discarded or gated to pass.'),indent=2))
    progress.write_text(json.dumps(dict(status='finished',completed=len(results))))


if __name__=='__main__':main()
