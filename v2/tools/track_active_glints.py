"""Initialized active-glint reference tracker; CPU study, not deployment latency code.

Inputs are video, physical rig parameters and an explicitly declared first-frame
glint pair. Subsequent truth positions are read only after tracking completes.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import time
import cv2
import numpy as np
from glint_geometry import forward,solve,projection_jacobian,project


def rig_from_metadata(folder,radius=.01):
    text=(folder/'camera_params.txt').read_text(encoding='utf-8-sig')
    def vector(name):return np.array([float(v) for v in re.search(r'^'+name+r'\s*=\s*([^\r\n]+)',text,re.M)[1].split(',')])
    origin,target,up=vector('origin'),vector('target'),vector('up');z=target-origin;z/=np.linalg.norm(z)
    x=np.cross(z,up);x/=np.linalg.norm(x);y=np.cross(z,x);rotation=np.stack([x,y,z])
    lights=np.array([rotation@(vector(name)-origin) for name in ['light1_pos','light2_pos']])
    width,height=map(int,re.search(r'film_px\s*=\s*(\d+)\s*x\s*(\d+)',text).groups())
    fov=float(re.search(r'fov_deg\s*=\s*([\d.]+)',text)[1]);f=math.hypot(width,height)/2/math.tan(math.radians(fov/2))
    k=np.array([[f,0,(width-1)/2],[0,f,(height-1)/2],[0,0,1.]])
    seed_text=re.search(r'glints_frame0\s*=([^\r\n]+)',text)[1].split('symmetric')[0]
    numbers=[float(v) for v in re.findall(r'[-+]?\d*\.?\d+',seed_text)];seed=np.array(numbers[:4]).reshape(2,2)
    axis=lights[0,:2]-lights[1,:2];seed=seed[np.argsort(seed@axis)[::-1]]
    return dict(radius=radius,k=k,lights=lights,seed=seed,origin=origin,rotation=rotation,width=width,height=height)


def local_glints(gray,predicted,halfwidth=10):
    x,y=predicted;x0=max(0,int(round(x))-halfwidth);x1=min(gray.shape[1],int(round(x))+halfwidth+1)
    y0=max(0,int(round(y))-halfwidth);y1=min(gray.shape[0],int(round(y))+halfwidth+1)
    if x1-x0<5 or y1-y0<5:return []
    window=gray[y0:y1,x0:x1].astype(float);background=float(np.percentile(window,25));peak=float(window.max())
    if peak-background<30 or peak<100:return []
    threshold=background+.60*(peak-background);mask=(window>=threshold).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    candidates=[]
    for i in range(1,n):
        sx,sy,w,h,area=stats[i]
        if not 2<=area<=45 or max(w,h)>10:continue
        ys,xs=np.where(labels==i);weights=np.maximum(0,window[ys,xs]-background);total=weights.sum()
        center=np.array([x0+float(xs@weights/total),y0+float(ys@weights/total)])
        distance=float(np.linalg.norm(center-predicted))
        if distance>halfwidth:continue
        candidates.append(dict(point=center,area=int(area),contrast=peak-background,
            saturated_fraction=float(np.mean(window[ys,xs]>=250)),distance=distance))
    return sorted(candidates,key=lambda value:value['distance'])[:8]


def track(video,rig,output,limit=100000):
    output.mkdir(parents=True,exist_ok=True);capture=cv2.VideoCapture(str(video))
    if not capture.isOpened():raise RuntimeError('Cannot decode '+str(video))
    fps=capture.get(cv2.CAP_PROP_FPS)
    if not fps>0:raise ValueError('Missing FPS; hardware timestamps not implemented in this reference')
    predicted=rig['seed'].copy();pixel_velocity=np.zeros((2,2));center=None;previous_points=None;previous_index=None;velocity_initialized=False;missed=0;rows=[]
    for frame in range(limit):
        ok,image=capture.read()
        if not ok:break
        begin=time.perf_counter();gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        halfwidth=32 if frame>0 and not velocity_initialized else max(10,min(44,10+missed*8))
        lists=[local_glints(gray,p,halfwidth) for p in predicted];accepted=False;fitted=None;blobs=[None,None]
        expected_separation=predicted[0]-predicted[1];pairs=[]
        for pair in itertools.product(*lists):
            separation=pair[0]['point']-pair[1]['point']
            if np.linalg.norm(separation)<3 or np.linalg.norm(separation-expected_separation)>max(2.,.15*np.linalg.norm(expected_separation)):continue
            pairs.append((sum(b['distance']**2 for b in pair),pair))
        for _,pair in sorted(pairs,key=lambda value:value[0])[:8]:
            points=np.array([b['point'] for b in pair])
            if np.linalg.norm(points[0]-points[1])>3:
                try:
                    trial=solve(points,rig['radius'],rig['lights'],rig['k'],center)
                    if trial['accepted']:fitted=trial;blobs=pair;accepted=True;break
                except (ValueError,np.linalg.LinAlgError):pass
        if accepted:
            center=fitted['center'];missed=0
            if previous_points is not None:
                observed_velocity=(points-previous_points)/(frame-previous_index)
                pixel_velocity=.4*pixel_velocity+.6*observed_velocity if velocity_initialized else observed_velocity
                velocity_initialized=True
            previous_points=points.copy();previous_index=frame;predicted=points+pixel_velocity
        if not accepted:
            missed+=1
            if missed<10:predicted=predicted+pixel_velocity
            else:pixel_velocity*=.5
        row=dict(frame=frame,time_s=frame/fps,accepted=int(accepted),missed=missed,process_ms=(time.perf_counter()-begin)*1000,
            camera_x_m=None,camera_y_m=None,camera_z_m=None,fit_rms_px=None,depth_sigma_m=None,midpoint_x=None,midpoint_y=None,gap_px=None,
            p1x=None,p1y=None,p2x=None,p2y=None,saturated_fraction=None)
        if all(b is not None for b in blobs):
            points=np.array([b['point'] for b in blobs]);mid=points.mean(0)
            row.update(p1x=points[0,0],p1y=points[0,1],p2x=points[1,0],p2y=points[1,1],midpoint_x=mid[0],midpoint_y=mid[1],gap_px=np.linalg.norm(points[0]-points[1]),saturated_fraction=max(b['saturated_fraction'] for b in blobs))
        if accepted:row.update(**{f'camera_{axis}_m':float(center[j]) for j,axis in enumerate('xyz')},fit_rms_px=fitted['rms_px'],depth_sigma_m=float(np.sqrt(fitted['covariance'][2,2])))
        rows.append(row)
    capture.release()
    with (output/'glints.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return rows


def evaluate_trace(rows,rig,folder,video,backend='python'):
    # Ground truth is intentionally read only after all frame processing.
    truth=np.loadtxt(folder/'ball_track.txt',encoding='utf-8-sig');assert len(rows)==len(truth)
    errors=[];depth=[];midpoint_errors=[];pixel_errors=[]
    for row,g in zip(rows,truth):
        assert int(g[0])==row['frame'] and abs(g[1]-row['time_s'])<.0001
        actual=rig['rotation']@(g[2:5]-rig['origin'])
        if row['accepted']:
            estimated=np.array([row[f'camera_{axis}_m'] for axis in 'xyz']);errors.append(np.linalg.norm(estimated-actual));depth.append(abs(estimated[2]-actual[2]))
            midpoint_errors.append(np.linalg.norm([row['midpoint_x'],row['midpoint_y']]-project(actual,rig['k'])))
            predicted=forward(actual,rig['radius'],rig['lights'],rig['k']);observed=np.array([[row['p1x'],row['p1y']],[row['p2x'],row['p2y']]])
            pixel_errors.extend(np.linalg.norm(observed-predicted,axis=1))
    def stats(values):return None if not values else dict(count=len(values),rmse=float(np.sqrt(np.mean(np.square(values)))),p95=float(np.quantile(values,.95)),max=float(np.max(values)))
    report=dict(frames=len(rows),accepted=sum(r['accepted'] for r in rows),accurate_frames_2mm=sum(bool(e<=.002) for e in errors),position_error_m=stats(errors),depth_error_m=stats(depth),
        midpoint_error_px=stats(midpoint_errors),point_model_glint_error_px=stats(pixel_errors),first_seed=rig['seed'].tolist(),
        input_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
        backend=backend,qualification='Initialized feasibility study; point-light fit to finite-source rendered glints; array pixel centers 399.5/299.5. Not hardware accuracy or latency acceptance. No truth after frame 0 enters tracking.')
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--video',default='V01_np_clean.mp4')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--radius',type=float,default=.01);a=p.parse_args()
    rig=rig_from_metadata(a.folder,a.radius);video=a.folder/a.video;rows=track(video,rig,a.output)
    report=evaluate_trace(rows,rig,a.folder,video)
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'evaluation.json').write_text(json.dumps(report,indent=2))
    (a.output/'rig.json').write_text(json.dumps({key:value.tolist() if isinstance(value,np.ndarray) else value for key,value in rig.items()},indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
