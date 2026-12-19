"""Compare CPU outline hot path and reacquisition on 1080p60 fixtures."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from benchmark_outline_radius_limit import K, DIST
from comparison_metrics import describe

SIZE = (1920, 1080)
FPS = 60
FRAMES = 120
RADII_MM = (10, 2, 1)


def render(out, track):
    w, h = SIZE
    k = K.copy()
    k[0, 0] *= w/800
    k[1, 1] *= w/800
    k[0, 2], k[1, 2] = (w-1)/2, (h-1)/2
    t = np.arange(FRAMES)/FPS
    theta = np.round((-.48+.22*np.sin(2*np.pi*.53*t))*4000/(2*np.pi))*2*np.pi/4000
    s = .065*np.sin(2*np.pi*.43*t+.47)
    u = np.column_stack((np.cos(theta), np.sin(theta)))
    n = np.column_stack((-u[:, 1], u[:, 0]))
    xz = np.asarray(track['pivot_m'])-track['camera_m']+track['normal_offset_m']*n+s[:,None]*u
    center = np.column_stack((xz[:,0], np.zeros(len(t)), -xz[:,1]))
    pixels = cv2.projectPoints(center,np.zeros(3),np.zeros(3),k,DIST)[0].reshape(-1,2)
    with (out/'truth.csv').open('w',newline='') as f:
        csv_out=csv.writer(f)
        csv_out.writerow(['frame','s_m','theta_rad'])
        csv_out.writerows(zip(range(FRAMES),s,theta))
    codec=cv2.VideoWriter_fourcc(*'FFV1')
    writers=[]
    for radius in RADII_MM:
        case=out/f'r{radius:g}'
        case.mkdir(exist_ok=True)
        (case/'rig.json').write_text(json.dumps(dict(width=w,height=h,radius=radius/1000,
                                                     k=k.tolist(),distortion=DIST.tolist())))
        writer=cv2.VideoWriter(str(case/'input.mkv'),codec,FPS,SIZE)
        if not writer.isOpened():
            raise RuntimeError('Cannot open FFV1 writer')
        writers.append(writer)
    rng=np.random.default_rng(258)
    bg=np.full((h,w),31,dtype=np.uint8)
    bg[415:419]=49
    bg[659:663]=49
    xx,yy=np.meshgrid(np.arange(-120,121),np.arange(-120,121))
    ox,oy=np.meshgrid(np.array([-.25,.25]),np.array([-.25,.25]))
    uv_offsets=np.stack((xx[...,None]+ox.ravel(),yy[...,None]+oy.ravel()),axis=-1)
    for c,(x,y) in zip(center,pixels):
        x,y=int(x),int(y)
        uv=(uv_offsets+np.array([x,y])).reshape(-1,1,2)
        xy=cv2.undistortPoints(uv,k,DIST).reshape(241,241,4,2)
        ray=np.concatenate((xy,np.ones((241,241,4,1))),axis=-1)
        ray/=np.linalg.norm(ray,axis=-1,keepdims=True)
        distance_sq=np.maximum(0,c@c-(ray@c)**2)
        band=slice(394,686)
        background=bg.copy()
        background[band]=np.clip(np.rint(bg[band]+rng.standard_normal(bg[band].shape,dtype=np.float32)*1.5),
                                 0,255).astype(np.uint8)
        for radius,writer in zip(RADII_MM,writers):
            img=background.copy()
            alpha=(distance_sq<(radius/1000)**2).mean(axis=-1).astype(np.float32)
            roi=img[y-120:y+121,x-120:x+121]
            roi[:]=np.rint(roi+24*cv2.GaussianBlur(alpha,(5,5),.65)).astype(np.uint8)
            rb,g=img>>3,img>>2
            writer.write(np.stack(((rb<<3)|(rb>>2),(g<<2)|(g>>4),(rb<<3)|(rb>>2)),axis=-1))
    for writer in writers:
        writer.release()


def summarize(path,radius):
    with path.open(newline='') as f:
        records=list(csv.DictReader(f))
    assert len(records)==FRAMES and all(None not in row for row in records)
    diam=np.array([float(r['diameter_px']) for r in records])
    result=dict(radius_mm=radius,diameter_px=dict(min=float(min(diam)),median=float(np.median(diam)),max=float(max(diam))))
    for mode,field in [('global','global_ms'),('local','local_ms'),('coarse','coarse_ms'),('refined','total_two_stage_ms')]:
        accepted=[r for r in records if r[mode+'_status']=='accepted']
        result[mode]=dict(accepted=len(accepted),status=dict(Counter(r[mode+'_status'] for r in records)),
            error_mm=describe([abs(float(r[mode+'_s_m'])-float(r['truth_s_m']))*1000 for r in accepted]),
            milliseconds=describe([float(r[field]) for r in records]),
            accepted_milliseconds=describe([float(r[field]) for r in accepted]))
    return result


def verify_tracker(exe, track, out):
    """No glint or image seed enters the standalone outline matcher."""
    with (out/'truth.csv').open(newline='') as f:
        truth=list(csv.DictReader(f))
    s=[float(r['s_m']) for r in truth]
    ticks=[100000+i*1500 for i in range(FRAMES)]
    for name,header,data in [
        ('timestamps.csv',['frame_index','frame_id','timestamp_ticks'],[(i,i,t) for i,t in enumerate(ticks)]),
        ('encoder.csv',['timestamp_ticks','count','homed','direction_valid'],
            [(t,round(float(r['theta_rad'])*4000/(2*np.pi)),1,1) for t,r in zip(ticks,truth)]),
    ]:
        with (out/name).open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(header)
            w.writerows(data)
    timing=out/'timing.json'
    timing.write_text(json.dumps(dict(format_version=1,profile_id='outline-1080p60',tick_hz=90000,
        nominal_fps=60,event='vsync_rising',exposure_mapping_status='unknown',synthetic_only=1)))
    results=[]
    for radius in RADII_MM:
        case=out/f'r{radius:g}'
        rig=json.loads((case/'rig.json').read_text())
        rig.update(lights=[[0,.25,0],[0,-.25,0]],seed=[[959.5,570],[959.5,510]])
        profile=case/'tracker-rig.json'
        profile.write_text(json.dumps(rig))
        dest=case/'tracker'
        subprocess.run([str(exe),'--input',str(case/'input.mkv'),'--rig',str(profile),'--output',str(dest),
            '--track-rig',str(track),'--timestamps',str(out/'timestamps.csv'),'--timing-profile',str(timing),
            '--encoder',str(out/'encoder.csv'),'--outline-standalone','--glint-color','green'],check=True)
        with (dest/'rail_state.csv').open(newline='') as f:
            trace=list(csv.DictReader(f))
        assert len(trace)==FRAMES and all(r['observation_source']!='glint' for r in trace)
        used=[i for i,r in enumerate(trace) if r['observation_used']=='1']
        assert used and used[0]==2 and len(used)>=115, (radius,used)
        results.append(dict(radius_mm=radius,first_outline=used[0],updates=len(used),
            valid_states=sum(r['state']=='valid' for r in trace),
            error_mm=describe([abs(float(trace[i]['s_observed_m'])-s[i])*1000 for i in used])))
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('probe','track','output'):
        p.add_argument('--'+name,type=lambda v:Path(v).resolve(),required=True)
    p.add_argument('--reuse-inputs',action='store_true')
    p.add_argument('--cv-threads',type=int)
    p.add_argument('--verify-adaptive',action='store_true')
    p.add_argument('--tracker',type=lambda v:Path(v).resolve())
    a=p.parse_args()
    if a.verify_adaptive and not a.cv_threads:
        p.error('--verify-adaptive requires an explicit --cv-threads')
    a.output.mkdir(parents=True,exist_ok=True)
    if not a.reuse_inputs:
        render(a.output,json.loads(a.track.read_text()))
    result=[]
    for radius in RADII_MM:
        case=a.output/f'r{radius:g}'
        subprocess.run([str(a.probe),str(case/'input.mkv'),str(a.track),str(case/'rig.json'),
                        str(a.output/'truth.csv'),str(case/'metrics.csv'),
                        *([str(a.cv_threads)] if a.cv_threads else []),
                        *(['verify-gray'] if a.verify_adaptive else [])],check=True)
        item=summarize(case/'metrics.csv',radius)
        if a.verify_adaptive:
            assert item['global']['accepted']==FRAMES and item['global']['error_mm']['p95']<.08, item
        result.append(item)
    (a.output/'summary.json').write_text(json.dumps(dict(size=SIZE,fps=FPS,frames_per_case=FRAMES,
        contrast=24,opencv_threads=a.cv_threads,qualification='Synthetic fixed horizontal FOV, CPU-only on PC, timings exclude decode; '
        'two-stage timing includes software resize; local benchmark starts at the true position.',
        cases=result,grayscale_equivalence_verified=a.verify_adaptive,
        tracker=verify_tracker(a.tracker,a.track,a.output) if a.tracker else []),indent=2)+'\n')


if __name__=='__main__':
    main()
