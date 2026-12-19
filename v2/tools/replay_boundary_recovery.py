"""Frozen-baseline recovery experiments with complete sequence status rendering."""
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
import json
from pathlib import Path
import shutil
import av
import cv2
import numpy as np
from profile_boundary_continuation import ProfileBoundaryContinuation
from trough_strip_reference import detect_trough_strip
from trough_end_reference import detect_trough_ends
from image_chart_coverage import ImageChartFrameCoverage
from scene_coarse_association import filter_to_current_strip
from track_video_bearing import proposals
from target_lock import TargetLock
from tracking_status_dashboard import StatusDashboard,longest_false_run
from render_boundary_comparisons import Video
from replay_bearing_output import sha


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['video','upstream','coarse','scale-model','coverage-model','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--method',choices=['profile','polar','weak','hough'],default='profile');p.add_argument('--render',action='store_true');a=p.parse_args()
    cv2.setNumThreads(1);base=read(a.upstream/'observations.json');meta=read(a.upstream/'summary.json');coarse=read(a.coarse)
    if sha(a.video)!=meta['source_sha256'] or coarse['video_sha256']!=meta['source_sha256']:raise ValueError('Source mismatch')
    by=defaultdict(list)
    for r in coarse['frames']:by[r['frame']].append(r)
    scale=read(a.scale_model);coverage=read(a.coverage_model);history=ProfileBoundaryContinuation();tracker=TargetLock()
    if a.method=='polar':
        from polar_boundary_proposals import refine_polar_boundary as refine
    elif a.method=='weak':
        from weak_boundary_recovery import refine_weak_boundary as refine
    elif a.method=='hough':
        from hough_boundary_recovery import refine_hough_boundary as refine
    a.output.mkdir(parents=True,exist_ok=False);rows=[];details=[];fine_missing=target_missing=0
    source_names=['replay_boundary_recovery.py','profile_boundary_continuation.py','polar_boundary_proposals.py','weak_boundary_recovery.py','hough_boundary_recovery.py','refine_support_circle.py','refine_support_ellipse.py','scale_guided_boundary.py','target_lock.py','tracking_status_dashboard.py']
    frozen_hashes={n:sha(Path(__file__).parent/n) for n in source_names}
    (a.output/'sources').mkdir()
    for n in source_names:shutil.copyfile(Path(__file__).parent/n,a.output/'sources'/n)
    (a.output/'frozen-before-run.json').write_text(json.dumps(dict(method=a.method,algorithm_sha256=frozen_hashes),indent=2)+'\n',encoding='utf-8')
    with av.open(str(a.video)) as source:
        for i,f in enumerate(source.decode(video=0)):
            old=base[i]
            if (i,f.pts,[f.time_base.numerator,f.time_base.denominator])!=(old['frame'],old['pts'],old['time_base']):raise ValueError('Source PTS mismatch')
            if any((r['pts'],r['time_base'])!=(f.pts,old['time_base']) for r in by[i]):raise ValueError('Detector PTS mismatch')
            image=f.to_ndarray(format='bgr24');gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);ref=detect_trough_strip(gray)
            cs=proposals(by[i],[350,420,1370,230]);kept,gate=filter_to_current_strip(cs,ref)
            if 'lock' in old:lock=deepcopy(old['lock']);chosen=old['chosen_coarse']
            else:
                lock=tracker.step(old['time_s'],kept,old['center'],geometry_known=ref.get('valid',False) and gate['geometry_unknown_candidates']==0)
                chosen=min(kept,key=lambda c:np.linalg.norm(np.asarray(c['center'])-lock['coarse_center'])) if lock['coarse_center'] is not None else None
            row=deepcopy(old);detail=dict(reason='baseline_preserved')
            if old['center'] is not None:
                # Do not bootstrap the template lifetime from last round's
                # newly recovered shapes, or from this experiment's outputs.
                if chosen and old.get('tracking_source')!='experimental_current_edge_continuation':
                    history.remember(old['time_s'],gray,old,chosen,ref)
            elif 'ambigu' in old['reason'] or 'multiple_supported' in old['reason']:
                detail=dict(reason='baseline_ambiguity_preserved')
            elif chosen is None:detail=dict(reason='no_current_associated_detection')
            else:
                ends=detect_trough_ends(gray,ref);cov=ImageChartFrameCoverage(coverage,ends) if ends['valid'] else None
                if a.method=='profile':fit,detail=history.recover(old['time_s'],gray,chosen,ref,scale,cov)
                else:fit,detail=refine(gray,chosen['center'],ref,scale,cov)
                if fit:
                    row.update(center=fit['center'],ellipse=fit['ellipse'],geometry_family=fit['geometry_family'],reason=detail['reason'],
                        tracking_source='experimental_'+a.method+'_recovery',measurement_valid=False,prediction_used=False)
                    lock.update(state='FINE',precise_center_available=True,precise_center=fit['center'])
            fine_missing=0 if row['center'] is not None else fine_missing+1
            target_missing=0 if lock['current_target_observed'] else target_missing+1
            row.update(lock=lock,chosen_coarse=chosen,raw_coarse_count=len(cs),kept_coarse_count=len(kept),recovery_reason=detail['reason'],fine_missing_run=fine_missing,target_missing_run=target_missing)
            rows.append(row);details.append(dict(frame=i,recovery=detail))
            if i%200==0:print(a.method,i,'fine',sum(r['center'] is not None for r in rows),flush=True)
    if len(rows)!=len(base):raise ValueError('Incomplete replay')
    if frozen_hashes!={n:sha(Path(__file__).parent/n) for n in source_names}:raise ValueError('Algorithm changed during replay; do not use this run')
    added=[i for i,(old,new) in enumerate(zip(base,rows)) if old['center'] is None and new['center'] is not None]
    changed=[i for i,(old,new) in enumerate(zip(base,rows)) if old['center'] is not None and any(old[k]!=new[k] for k in ['center','ellipse','reason'])]
    summary=dict(method=a.method,frames=len(rows),source_sha256=meta['source_sha256'],weights_sha256=coarse['weights_sha256'],baseline_fine=sum(r['center'] is not None for r in base),trial_fine=sum(r['center'] is not None for r in rows),new_fine_frames=added,changed_existing_fine_frames=changed,
        longest_baseline_fine_gap_frames=longest_false_run([r['center'] is not None for r in base]),longest_trial_fine_gap_frames=longest_false_run([r['center'] is not None for r in rows]),
        states=dict(Counter(r['lock']['state'] for r in rows)),recovery_reasons=dict(Counter(r['recovery']['reason'] for r in details)),
        new_candidates_independently_reviewed=False,measurement_valid=False,angle_valid=False,
        input_sha256={str(q):sha(q) for q in [a.video,a.upstream/'observations.json',a.upstream/'summary.json',a.coarse,a.scale_model,a.coverage_model]},
        algorithm_sha256=frozen_hashes)
    for n,v in [('observations.json',rows),('recovery-audit.json',details),('summary.json',summary)]: (a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    if a.render:
        dashboard=StatusDashboard(base,rows);writer=Video(a.output/'status-comparison.mp4')
        with av.open(str(a.video)) as source:
            for i,f in enumerate(source.decode(video=0)):
                canvas=dashboard.render(f.to_ndarray(format='bgr24'),i)
                writer.push(canvas,rows[i]['time_s'],'full_source_clip')
                if i in [647,648,650,651,652,658,663,670,675,700,971]:cv2.imwrite(str(a.output/f'status-F{i:04d}.jpg'),canvas)
        summary['export']=writer.close();(a.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['input_sha256','algorithm_sha256','export']}),flush=True)
    if changed:raise ValueError('Existing geometry changed')


if __name__=='__main__':main()
