"""Causal shape recovery and honest target-lock status with full sequence charts."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import av
import cv2
import numpy as np
from boundary_continuation import BoundaryContinuation
from target_lock import TargetLock
from trough_strip_reference import detect_trough_strip
from trough_end_reference import detect_trough_ends
from image_chart_coverage import ImageChartFrameCoverage
from tracking_status_dashboard import StatusDashboard,longest_false_run
from render_boundary_comparisons import Video
from replay_bearing_output import sha


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['video','upstream','scale-model','coverage-model','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--render',action='store_true');a=p.parse_args();cv2.setNumThreads(1)
    base=read(a.upstream/'observations.json');audits=read(a.upstream/'coarse-audit.json');meta=read(a.upstream/'summary.json')
    if sha(a.video)!=meta['source_sha256'] or len(base)!=len(audits):raise ValueError('Source mismatch')
    a.output.mkdir(parents=True,exist_ok=False)
    scale=read(a.scale_model);coverage=read(a.coverage_model);continuation=BoundaryContinuation();tracker=TargetLock()
    rows=[];details=[];fine_missing=target_missing=0
    with av.open(str(a.video)) as source:
        for i,f in enumerate(source.decode(video=0)):
            old=base[i];audit=audits[i]
            if (i,f.pts,[f.time_base.numerator,f.time_base.denominator])!=(old['frame'],old['pts'],old['time_base']):raise ValueError('PTS mismatch')
            if audit['frame']!=i:raise ValueError('Audit frame mismatch')
            image=f.to_ndarray(format='bgr24');gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);ref=detect_trough_strip(gray)
            candidates=audit['kept_candidates'];row=deepcopy(old);recovery=dict(reason='baseline_preserved')
            nearest=min(candidates,key=lambda c:np.linalg.norm(np.asarray(c['center'])-old['center'])) if old['center'] is not None and candidates else None
            if old['center'] is not None and nearest and np.linalg.norm(np.asarray(nearest['center'])-old['center'])<=12:
                continuation.remember(old['time_s'],old,nearest,ref)
            elif old['center'] is None:
                if 'ambigu' in old['reason'] or 'multiple_supported' in old['reason']:
                    recovery=dict(reason='baseline_ambiguity_preserved')
                elif len(candidates)!=1:recovery=dict(reason='no_unique_scene_coarse_for_recovery')
                else:
                    ends=detect_trough_ends(gray,ref)
                    cov=ImageChartFrameCoverage(coverage,ends) if ends['valid'] else None
                    fit,recovery=continuation.recover(gray,old['time_s'],candidates[0],ref,scale,cov)
                    if fit:
                        row.update(center=fit['center'],ellipse=fit['ellipse'],geometry_family=fit['geometry_family'],reason=recovery['reason'],
                            tracking_source='experimental_current_edge_continuation',measurement_valid=False,prediction_used=False)
            lock=tracker.step(old['time_s'],candidates,row['center'],geometry_known=ref.get('valid',False) and audit['scene_gate']['geometry_unknown_candidates']==0)
            chosen=min(candidates,key=lambda c:np.linalg.norm(np.asarray(c['center'])-lock['coarse_center'])) if lock['coarse_center'] is not None else None
            fine_missing=0 if row['center'] is not None else fine_missing+1
            target_missing=0 if lock['current_target_observed'] else target_missing+1
            row.update(lock=lock,chosen_coarse=chosen,raw_coarse_count=len(audit['raw_eligible_candidates']),kept_coarse_count=len(candidates),recovery_reason=recovery['reason'],fine_missing_run=fine_missing,target_missing_run=target_missing)
            rows.append(row);details.append(dict(frame=i,recovery=recovery))
            if i%200==0:print('lock replay',i,'fine',sum(r['center'] is not None for r in rows),'states',dict(Counter(r['lock']['state'] for r in rows)),flush=True)
    if len(rows)!=len(base):raise ValueError('Incomplete inference')
    added=[i for i,(old,new) in enumerate(zip(base,rows)) if old['center'] is None and new['center'] is not None]
    changed=[i for i,(old,new) in enumerate(zip(base,rows)) if old['center'] is not None and any(old[k]!=new[k] for k in ['center','ellipse','reason'])]
    summary=dict(frames=len(rows),source_sha256=meta['source_sha256'],weights_sha256=meta['weights_sha256'],baseline_fine=sum(r['center'] is not None for r in base),trial_fine=sum(r['center'] is not None for r in rows),new_fine_frames=added,changed_existing_fine_frames=changed,
        states=dict(Counter(r['lock']['state'] for r in rows)),current_target_observed_frames=sum(r['lock']['current_target_observed'] for r in rows),target_locked_frames=sum(r['lock']['target_locked'] for r in rows),
        longest_baseline_fine_gap_frames=longest_false_run([r['center'] is not None for r in base]),longest_trial_fine_gap_frames=longest_false_run([r['center'] is not None for r in rows]),longest_target_observation_gap_frames=longest_false_run([r['lock']['current_target_observed'] for r in rows]),
        lock_quality_is_not_precise_center_quality=True,new_fine_candidates_independently_reviewed=False,measurement_valid=False,angle_valid=False,
        input_sha256={str(path):sha(path) for path in [a.video,a.upstream/'observations.json',a.upstream/'coarse-audit.json',a.scale_model,a.coverage_model]},
        algorithm_sha256={name:sha(Path(__file__).parent/name) for name in ['boundary_continuation.py','target_lock.py','replay_lock_recovery.py','tracking_status_dashboard.py']})
    for name,value in [('observations.json',rows),('recovery-audit.json',details),('summary.json',summary)]: (a.output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    if a.render:
        dashboard=StatusDashboard(base,rows);writer=Video(a.output/'status-comparison.mp4')
        with av.open(str(a.video)) as source:
            for i,f in enumerate(source.decode(video=0)):
                if (f.pts,[f.time_base.numerator,f.time_base.denominator])!=(rows[i]['pts'],rows[i]['time_base']):raise ValueError('Render PTS mismatch')
                canvas=dashboard.render(f.to_ndarray(format='bgr24'),i)
                writer.push(canvas,rows[i]['time_s'],'full_source_clip')
                if i in [0,314,364,647,651,658,663,700,971]:cv2.imwrite(str(a.output/f'status-F{i:04d}.jpg'),canvas)
        summary['export']=writer.close();(a.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['input_sha256','algorithm_sha256','export']}),flush=True)
    if changed:raise ValueError('Recovery changed original observations')


if __name__=='__main__':main()
