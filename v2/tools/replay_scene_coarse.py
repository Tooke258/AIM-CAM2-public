"""Show detector proposals independently of precise-center status; no stale fill."""
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
import json
from pathlib import Path
import av
import cv2
import numpy as np
from scene_coarse_association import filter_to_current_strip,associate_scene_candidates
from trough_strip_reference import detect_trough_strip
from track_video_bearing import proposals
from replay_bearing_output import sha
from render_boundary_comparisons import Video
from audit_tracking_lattice import render


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['video','coarse','upstream','scale-model','coverage-model','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--preserve-existing',action='store_true')
    p.add_argument('--render',action='store_true')
    a=p.parse_args();cv2.setNumThreads(1)
    base=read(a.upstream/'observations.json');upstream=read(a.upstream/'summary.json');coarse=read(a.coarse)
    source_sha=sha(a.video)
    if source_sha!=coarse['video_sha256'] or source_sha!=upstream['source_sha256'] or len(base)!=upstream['frames']:
        raise ValueError('Source/coarse/upstream mismatch')
    by=defaultdict(list)
    for row in coarse['frames']:by[row['frame']].append(row)
    scale=read(a.scale_model);coverage=read(a.coverage_model)
    a.output.mkdir(parents=True,exist_ok=False);rows=[];audits=[];last=np.array([960.,540.])
    writer=Video(a.output/'comparison.mp4') if a.render else None
    with av.open(str(a.video)) as source:
        for i,f in enumerate(source.decode(video=0)):
            old=base[i]
            if (i,f.pts,[f.time_base.numerator,f.time_base.denominator])!=(old['frame'],old['pts'],old['time_base']):
                raise ValueError('PTS mismatch')
            entries=by[i]
            if any((r['pts'],r['time_base'])!=(old['pts'],old['time_base']) for r in entries):raise ValueError('Detector PTS mismatch')
            image=f.to_ndarray(format='bgr24');gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);ref=detect_trough_strip(gray)
            cs=proposals(entries,[350,420,1370,230]);kept,gate=filter_to_current_strip(cs,ref)
            if kept:last=np.asarray(kept[0]['center'])
            elif cs:last=np.asarray(cs[0]['center'])
            chosen=deepcopy(old);detail=dict(reason='existing_output_preserved',scene_gate=gate)
            preserved=a.preserve_existing and old['center'] is not None
            unresolved=a.preserve_existing and 'ambiguous' in old['reason']
            if not preserved and not unresolved:
                fit,detail=associate_scene_candidates(gray,cs,ref,scale,coverage)
                chosen.update(center=fit['center'] if fit else None,ellipse=fit['ellipse'] if fit else None,
                    geometry_family=fit['geometry_family'] if fit else None,reason=detail['reason'],
                    tracking_source='experimental_scene_coarse_association',measurement_valid=False,prediction_used=False)
            elif unresolved:detail['reason']='original_fine_ambiguity_preserved'
            rows.append(chosen)
            audits.append(dict(frame=i,raw_eligible_candidates=cs,kept_candidates=kept,scene_gate=gate,
                stage_reason=detail['reason'],fine_available=chosen['center'] is not None,preserved=preserved,
                coarse_attempts=detail.get('coarse_attempts',[]),registered_attempts=detail.get('registered_attempts',[])))
            if writer or i in [640,647,650,651,652,658,661]:
                canvas=render(image,i,old['time_s'],last,dict(optimized=old,lattice=chosen))
                for x,title in [(0,'Reference: current stable observations'),(960,'Trial: scene-gated detector + fine consensus')]:
                    cv2.rectangle(canvas,(x,40),(x+959,84),(20,20,20),-1)
                    cv2.putText(canvas,title,(x+20,70),cv2.FONT_HERSHEY_SIMPLEX,.62,(235,235,235),1,cv2.LINE_AA)
                for c,color in [(r['candidate'],(60,70,245)) for r in gate['rejected']]+[(r,(255,150,50)) for r in kept]:
                    x0,y0,x1,y1=c['box'];start=(960+round(x0/2),85+round(y0/2));end=(960+round(x1/2),85+round(y1/2))
                    cv2.rectangle(canvas,start,end,color,1);cv2.putText(canvas,f'{c["confidence"]:.2f}',(start[0],start[1]-3),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1,cv2.LINE_AA)
                cv2.putText(canvas,f'DETECTOR {len(cs)} | IN-STRIP {len(kept)} | FINE {int(chosen["center"] is not None)}',(990,650),cv2.FONT_HERSHEY_SIMPLEX,.65,(235,235,235),1,cv2.LINE_AA)
                if writer:writer.push(canvas,old['time_s'],'full_source_clip')
                if i in [640,647,650,651,652,658,661]:cv2.imwrite(str(a.output/f'comparison-F{i:04d}.jpg'),canvas)
            if i%200==0:print('scene replay',i,'outputs',sum(r['center'] is not None for r in rows),flush=True)
    if len(rows)!=len(base) or len(rows)!=len(by):raise ValueError('Incomplete replay')
    new_ids=[i for i,(old,new) in enumerate(zip(base,rows)) if old['center'] is None and new['center'] is not None]
    lost=[i for i,(old,new) in enumerate(zip(base,rows)) if old['center'] is not None and new['center'] is None]
    shifts=[float(np.linalg.norm(np.asarray(old['center'])-new['center'])) for old,new in zip(base,rows) if old['center'] is not None and new['center'] is not None]
    summary=dict(frames=len(rows),source_sha256=source_sha,weights_sha256=coarse['weights_sha256'],preserve_existing=a.preserve_existing,
        upstream_candidates=sum(r['center'] is not None for r in base),candidate_frames=sum(r['center'] is not None for r in rows),
        new_frames=new_ids,lost_frames=lost,common_center_shift_max_px=max(shifts) if shifts else None,
        raw_coarse_multiple_frames=sum(len(r['raw_eligible_candidates'])>1 for r in audits),
        frames_with_rejected_foreign_coarse=sum(bool(r['scene_gate']['rejected']) for r in audits),
        fine_reasons=dict(Counter(r['reason'] for r in rows)),export=writer.close() if writer else None,
        full_video_accuracy_unknown=True,measurement_valid=False,source_exposure_timestamps_available=False,
        input_sha256={str(path):sha(path) for path in [a.video,a.coarse,a.upstream/'observations.json',a.scale_model,a.coverage_model]},
        algorithm_sha256={name:sha(Path(__file__).parent/name) for name in ['scene_coarse_association.py','observation_association.py','scale_guided_boundary.py','replay_scene_coarse.py']})
    for name,value in [('observations.json',rows),('coarse-audit.json',audits),('summary.json',summary)]:
        (a.output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:summary[key] for key in ['frames','upstream_candidates','candidate_frames','new_frames','lost_frames','common_center_shift_max_px']}),flush=True)


if __name__=='__main__':main()
