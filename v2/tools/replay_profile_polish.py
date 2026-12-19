"""Frozen observation post-refinement replay; no acquisition or missing fill."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import cv2
import numpy as np
import av
from edge_profile_polish import ProfileRidge
from profile_polish_pipeline import guarded_profile_polish
from track_video_bearing import proposals
from replay_bearing_output import sha
from render_boundary_comparisons import Video
from audit_tracking_lattice import render


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['video','coarse','upstream','profile-model','profile-scope','scale-model','coverage-model','output']:
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();cv2.setNumThreads(1)
    upstream=read(a.upstream/'observations.json');summary=read(a.upstream/'summary.json');coarse=read(a.coarse)
    source_sha=sha(a.video)
    if source_sha!=summary['source_sha256'] or source_sha!=coarse['video_sha256'] or len(upstream)!=summary['frames']:
        raise ValueError('Source/baseline mismatch')
    regressor=ProfileRidge.load(a.profile_model);scope=read(a.profile_scope);scale=read(a.scale_model);coverage=read(a.coverage_model)
    by=defaultdict(list)
    for r in coarse['frames']:by[r['frame']].append(r)
    a.output.mkdir(parents=True,exist_ok=False);writer=Video(a.output/'comparison.mp4');records=[];details=[];last=np.array([960.,540.])
    with av.open(str(a.video)) as video:
        for i,f in enumerate(video.decode(video=0)):
            base=upstream[i]
            if (base['frame'],base['pts'],base['time_base'])!=(i,f.pts,[f.time_base.numerator,f.time_base.denominator]):
                raise ValueError('Source PTS mismatch')
            cs=proposals(by[i],[350,420,1370,230]);seed=cs[0]['center'] if len(cs)==1 else None
            if seed is not None:last=np.asarray(seed)
            image=f.to_ndarray(format='bgr24');gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            result,detail=guarded_profile_polish(gray,base,seed,scale,coverage,regressor,scope)
            if (result['center'] is None)!=(base['center'] is None) or result['reason']!=base['reason']:
                raise ValueError('Post-refinement changed observation mask or status')
            if any(result[k]!=base[k] for k in ['frame','pts','time_base','time_s']):raise ValueError('Post-refinement changed timestamp')
            records.append(result);details.append(dict(frame=i,**detail))
            canvas=render(image,i,base['time_s'],last,dict(optimized=base,lattice=result))
            for x,label in [(0,'Reference: reviewed position coverage'),(960,'Trial: scoped local edge-profile polish')]:
                cv2.rectangle(canvas,(x,40),(x+959,84),(20,20,20),-1)
                cv2.putText(canvas,label,(x+20,70),cv2.FONT_HERSHEY_SIMPLEX,.65,(235,235,235),1,cv2.LINE_AA)
            if detail['applied']:cv2.putText(canvas,f'CURRENT PIXELS | shift {detail["center_shift_px"]:.2f}px',(1325,670),cv2.FONT_HERSHEY_SIMPLEX,.6,(80,200,255),1,cv2.LINE_AA)
            writer.push(canvas,base['time_s'],'full_source_clip')
            if i in [110,207,441,663,971]:cv2.imwrite(str(a.output/f'comparison-F{i:04d}.jpg'),canvas)
            if i%200==0:print('profile replay',i,'applied',sum(r['applied'] for r in details),flush=True)
    if len(records)!=len(upstream) or len(records)!=len(by):raise ValueError('Incomplete replay')
    export=writer.close();shifts=[d['center_shift_px'] for d in details if d['applied']]
    meta=dict(frames=len(records),candidate_frames=sum(r['center'] is not None for r in records),
        profile_applied_frames=len(shifts),application_reasons=dict(Counter(d['reason'] for d in details)),
        center_shift_px=dict(p50=float(np.median(shifts)),p95=float(np.quantile(shifts,.95)),max=max(shifts)) if shifts else {},
        postprocess_p95_ms=float(np.quantile([d['milliseconds'] for d in details if upstream[d['frame']]['center'] is not None],.95)),
        timing_scope='PC post-refinement including current independent reference; excludes original tracking, YOLO, decode, camera and rendering',
        source_sha256=source_sha,upstream_observation_mask_and_status_unchanged=True,timestamps_unchanged=True,
        full_video_center_accuracy_known=False,physical_accuracy_known=False,measurement_valid=False,default_backend_changed=False,
        export=export,input_sha256={str(path):sha(path) for path in [a.video,a.coarse,a.upstream/'observations.json',a.profile_model,a.profile_scope,a.scale_model,a.coverage_model]},
        algorithm_sha256={name:sha(Path(__file__).parent/name) for name in ['edge_profile_polish.py','profile_polish_pipeline.py','replay_profile_polish.py']})
    for name,value in [('observations.json',records),('polish-details.json',details),('summary.json',meta)]:
        (a.output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:meta[key] for key in ['frames','candidate_frames','profile_applied_frames','center_shift_px','postprocess_p95_ms']}),flush=True)


if __name__=='__main__':main()
