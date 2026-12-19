"""Paired Python/native-circle replay; keeps Python ellipse and independent gates."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import av
import cv2
import numpy as np
from audit_tracking_polarity import geometry,sha,stats
from scale_guided_boundary import refine_scale_guided
from tracking_cpu_native import NativeTrackingCircle,NativeTrackingFrame
from track_video_bearing import proposals
from trough_strip_reference import detect_trough_strip


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['video','coarse','model','library','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--dll-dir',type=Path,action='append',default=[])
    p.add_argument('--frame',action='store_true',help='Compare full native multi-seed circle/ellipse search')
    p.add_argument('--baseline-dir',type=Path);a=p.parse_args();cv2.setNumThreads(1)
    native=(NativeTrackingFrame if a.frame else NativeTrackingCircle)(a.library,a.dll_dir)
    native_name='native_frame' if a.frame else 'native_circle'
    coarse=json.loads(a.coarse.read_text(encoding='utf-8'));model=json.loads(a.model.read_text())
    if sha(a.video)!=coarse['video_sha256']:raise ValueError('Video/coarse mismatch')
    by={}
    for row in coarse['frames']:by.setdefault(row['frame'],[]).append(row)
    baseline=None
    if a.baseline_dir:
        if json.loads((a.baseline_dir/'summary.json').read_text())['source_sha256']!=coarse['video_sha256']:raise ValueError('Baseline source differs')
        baseline=json.loads((a.baseline_dir/'observations.json').read_text())
    a.output.mkdir(parents=True,exist_ok=False)
    timings={'python':[],native_name:[]};records=[];mismatches=[];changes=[];shifts=[]
    for fn in [None,native]:
        gray=np.full((260,320),220,np.uint8);cv2.circle(gray,(158,130),45,70,-1)
        ref=dict(valid=True,top=dict(coefficients=[0.,80.]),bottom=dict(coefficients=[0.,180.]),x_coverage=[0,320])
        m=dict(normalized_diameter_median=[.9,.9],normalized_diameter_intervals=[[.88,.92],[.88,.92]],center_x_coverage=[80.,260.])
        if fn is not None and a.frame:fn(gray,[158.,130.],ref,m)
        else:refine_scale_guided(gray,[158.,130.],ref,m,circle_refiner=fn)
    with av.open(str(a.video)) as source:
        for i,f in enumerate(source.decode(video=0)):
            entries=by[i];tb=[f.time_base.numerator,f.time_base.denominator]
            if (f.pts,tb)!=(entries[0]['pts'],entries[0]['time_base']):raise ValueError('Source PTS mismatch')
            if baseline and (f.pts,tb)!=(baseline[i]['pts'],baseline[i]['time_base']):raise ValueError('Baseline PTS mismatch')
            image=f.to_ndarray(format='bgr24');gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            ref=baseline[i]['reference'] if baseline else detect_trough_strip(gray)
            cs=proposals(entries,[350,420,1370,230]);results={}
            for name in (['python',native_name] if i%2==0 else [native_name,'python']):
                start=time.perf_counter()
                if len(cs)!=1:fit,diag=None,dict(reason='no_unique_coarse_candidate')
                elif name==native_name and a.frame:fit,diag=native(gray,cs[0]['center'],ref,model)
                else:fit,diag=refine_scale_guided(gray,cs[0]['center'],ref,model,circle_refiner=native if name==native_name else None)
                elapsed=(time.perf_counter()-start)*1000
                if len(cs)==1:timings[name].append(elapsed)
                results[name]=geometry(fit,diag)
            old,new=results['python'],results[native_name]
            if baseline and any(old[k]!=baseline[i][k] for k in old):mismatches.append(i)
            if old['center'] and new['center']:
                delta=float(np.linalg.norm(np.asarray(old['center'])-new['center']));shifts.append(delta)
            else:delta=None
            if old['reason']!=new['reason'] or old['geometry_family']!=new['geometry_family'] or delta is not None and delta>.05:
                changes.append(dict(frame=i,time_s=entries[0]['time_s'],python=old,**{native_name:new},center_difference_px=delta))
                if len(changes)<=30:
                    canvas=[]
                    center=old['center'] or new['center'] or cs[0]['center'];cx,cy=np.rint(center).astype(int)
                    for name in ['python',native_name]:
                        marked=image.copy();r=results[name]
                        if r['ellipse']:
                            e=r['ellipse'];cv2.ellipse(marked,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),(0,255,255),1,cv2.LINE_AA)
                        tile=cv2.resize(marked[max(0,cy-90):cy+90,max(0,cx-90):cx+90],(300,300))
                        cv2.putText(tile,f'F{i} {name}',(4,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1,cv2.LINE_AA)
                        canvas.append(tile)
                    cv2.imwrite(str(a.output/f'difference-F{i:04d}.jpg'),np.hstack(canvas))
            records.append(dict(frame=i,time_s=entries[0]['time_s'],pts=f.pts,time_base=tb,results=results,center_difference_px=delta,measurement_valid=False))
            if i%100==0:print('native replay',i,'material differences',len(changes),flush=True)
    if len(records)!=len(by) or baseline and len(records)!=len(baseline):raise ValueError('Incomplete replay')
    summary=dict(frames=len(records),candidate_counts={k:sum(r['results'][k]['center'] is not None for r in records) for k in timings},
        reasons={k:dict(Counter(r['results'][k]['reason'] for r in records)) for k in timings},
        shared_center_difference_px=stats(shifts)|dict(max=max(shifts) if shifts else None),
        material_difference_rule='reason/family changes or center displacement >0.05px; tolerance is a regression diagnostic, not accuracy qualification',
        material_differences=changes,frozen_python_baseline_mismatches=mismatches,
        fine_search_ms={k:stats(v) for k,v in timings.items()},
        timing_scope=('Full native multi-seed circle/ellipse search and gates' if a.frame else 'Native circle plus Python ellipse/gates')+'; same frame/reference/seed; one CPU thread; alternating variants; excludes acquisition, YOLO, decode, reference extraction and rendering',
        python_opencv=cv2.__version__,native_opencv=native.opencv_version,native_library_sha256=sha(a.library),
        source_sha256=coarse['video_sha256'],coarse_sha256=sha(a.coarse),model_sha256=sha(a.model),
        native_backend_promoted=False,measurement_valid=False,board_deployment_changed=False,
        algorithm_sha256={name:sha(Path(__file__).parent/name) for name in ['tracking_cpu_native.py','scale_guided_boundary.py','audit_tracking_native.py']},
        native_source_sha256=sha(Path(__file__).resolve().parents[1]/'native/circle_refiner.cpp'))
    summary['backend']=native_name
    summary['native_sources_sha256']={name:sha(Path(__file__).resolve().parents[1]/'native'/name) for name in ['circle_refiner.cpp','search_core.cpp','tracking_cpu.h']}
    for name,data in [('summary.json',summary),('observations.json',records)]:
        (a.output/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['material_differences','algorithm_sha256']},indent=2),flush=True)
    if mismatches:raise ValueError('Python default regression')


if __name__=='__main__':main()
