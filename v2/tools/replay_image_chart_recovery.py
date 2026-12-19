"""Opt-in coverage recovery trial; preserves all original accepted observations."""
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
import json
from pathlib import Path

import av
import cv2
import numpy as np

from image_chart_coverage import make_image_chart_coverage,ImageChartFrameCoverage
from replay_bearing_output import sha
from scale_guided_boundary import refine_scale_guided
from track_video_bearing import proposals
from trough_strip_reference import detect_trough_strip
from trough_end_reference import detect_trough_ends


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def dump(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['video','coarse','baseline-dir','scale-model','worksheet','output']:
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();cv2.setNumThreads(1)
    coarse=read(a.coarse);baseline=read(a.baseline_dir/'observations.json');upstream=read(a.baseline_dir/'summary.json')
    model=read(a.scale_model);coverage=make_image_chart_coverage(read(a.worksheet),model)
    source_sha=sha(a.video)
    if source_sha!=coarse['video_sha256'] or source_sha!=upstream['source_sha256'] or len(baseline)!=upstream['frames']:
        raise ValueError('Source/baseline mismatch')
    if sha(a.scale_model)!=upstream['model_sha256']:raise ValueError('Frozen scale changed')
    by=defaultdict(list)
    for row in coarse['frames']:by[row['frame']].append(row)
    a.output.mkdir(parents=True,exist_ok=False);dump(a.output/'coverage-model.json',coverage)
    records=[];audit=[];panels=[];reason_counts=Counter();new_ids=[];reproduced=0
    with av.open(str(a.video)) as video:
        for i,frame in enumerate(video.decode(video=0)):
            old=baseline[i];expected=old['results']['python']
            tb=[frame.time_base.numerator,frame.time_base.denominator]
            if (i,frame.pts,tb)!=(old['frame'],old['pts'],old['time_base']):raise ValueError('PTS mismatch')
            entries=by[i];cs=proposals(entries,[350,420,1370,230])
            image=frame.to_ndarray(format='bgr24');gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            reference=detect_trough_strip(gray)
            if len(cs)==1:fit,diag=refine_scale_guided(gray,cs[0]['center'],reference,model)
            else:fit,diag=None,dict(reason='no_unique_coarse_candidate')
            if diag['reason']!=expected['reason'] or (fit is not None)!=(expected['center'] is not None):
                raise ValueError('Default acceptance changed before recovery')
            if fit and (fit['geometry_family']!=expected['geometry_family'] or np.linalg.norm(np.asarray(fit['center'])-expected['center'])>1e-8):
                raise ValueError('Default fitted geometry changed')
            reproduced+=1;chosen=deepcopy(expected);path='frozen_baseline'
            attempts=diag.get('attempts',[])
            outside=any(item.get('scale_check',{}).get('reason')=='outside_reviewed_scale_coverage' for item in attempts)
            trial=None;detail=None;ends=None
            if fit is None and diag['reason']=='no_scale_supported_current_boundary' and outside:
                ends=detect_trough_ends(gray,reference)
                if not ends['valid']:detail=dict(reason='current_endcap_pair_unavailable',attempts=[])
                else:trial,detail=refine_scale_guided(gray,cs[0]['center'],reference,model,
                    coverage_reference=ImageChartFrameCoverage(coverage,ends))
                reason_counts[detail['reason']]+=1
                if trial:
                    chosen=dict(center=trial['center'],ellipse=trial['ellipse'],geometry_family=trial['geometry_family'],reason='provisional_current_boundary')
                    path='experimental_current_image_chart_recovery';new_ids.append(i)
                    cx,cy=np.rint(trial['center']).astype(int);x0,y0=max(0,cx-100),max(0,cy-100)
                    raw=image[y0:cy+100,x0:cx+100].copy();marked=image.copy();e=trial['ellipse']
                    cv2.ellipse(marked,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),(255,220,60),1,cv2.LINE_AA)
                    cv2.drawMarker(marked,tuple(map(round,e['center'])),(255,220,60),cv2.MARKER_CROSS,12,1)
                    tile=np.hstack([cv2.resize(raw,(240,240)),cv2.resize(marked[y0:cy+100,x0:cx+100],(240,240))])
                    tile=cv2.copyMakeBorder(tile,42,0,0,0,cv2.BORDER_CONSTANT,value=(17,22,30))
                    cv2.putText(tile,f'F{i} {old["time_s"]:.3f}s | RAW / TRIAL',(5,18),cv2.FONT_HERSHEY_SIMPLEX,.47,(230,230,230),1,cv2.LINE_AA)
                    cv2.putText(tile,'UNREVIEWED; not angle qualified',(5,36),cv2.FONT_HERSHEY_SIMPLEX,.45,(80,200,255),1,cv2.LINE_AA)
                    cv2.imwrite(str(a.output/f'new-F{i:04d}.jpg'),tile)
                    panels.append(tile)
                audit.append(dict(frame=i,baseline_reason=expected['reason'],ends=ends,trial=chosen if trial else None,
                    trial_reason=detail['reason'],position_rejection_reasons=dict(Counter(item.get('scale_check',{}).get('reason') for item in detail['attempts'] if item.get('scale_check')))))
            records.append(dict(frame=i,time_s=old['time_s'],pts=frame.pts,time_base=tb,**chosen,
                baseline_reason=expected['reason'],tracking_source=path,measurement_valid=False,prediction_used=False))
            if i%200==0:print('processed',i,'added unreviewed candidates',len(new_ids),flush=True)
    if len(records)!=len(baseline) or len(records)!=len(by):raise ValueError('Incomplete replay')
    for start in range(0,len(panels),12):
        group=panels[start:start+12];group+= [np.zeros_like(group[0])]*(12-len(group))
        cv2.imwrite(str(a.output/f'new-contact-{start//12+1:02d}.jpg'),np.vstack([np.hstack(group[k:k+3]) for k in range(0,12,3)]))
    summary=dict(frames=len(records),source_sha256=source_sha,
        baseline_candidate_frames=sum(r['results']['python']['center'] is not None for r in baseline),
        candidate_frames=sum(r['center'] is not None for r in records),new_candidate_frames=new_ids,
        recovery_attempted_frames=len(audit),recovery_reasons=dict(reason_counts),all_default_frames_reproduced=reproduced,
        existing_outputs_preserved=True,coverage_worksheet_calibration_only=True,
        normalized_scale_intervals_unchanged=True,position_extrapolation=False,position_margin=0.,
        measurement_valid=False,default_backend_changed=False,new_candidates_independently_reviewed=False,
        source_exposure_timestamps_available=False,model_sha256=sha(a.scale_model),
        input_sha256={str(path):sha(path) for path in [a.video,a.coarse,a.baseline_dir/'observations.json',a.baseline_dir/'summary.json',a.worksheet]},
        algorithm_sha256={name:sha(Path(__file__).parent/name) for name in ['scale_guided_boundary.py','image_chart_coverage.py','trough_end_reference.py','trough_strip_reference.py','replay_image_chart_recovery.py']})
    for name,value in [('observations.json',records),('recovery-audit.json',audit),('summary.json',summary)]:dump(a.output/name,value)
    print(json.dumps({key:summary[key] for key in ['frames','baseline_candidate_frames','candidate_frames','new_candidate_frames','recovery_attempted_frames','recovery_reasons']}),flush=True)


if __name__=='__main__':main()
