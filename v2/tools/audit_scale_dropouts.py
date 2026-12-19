"""Audit missing observation runs without changing tracking or filling positions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import av
import cv2
import numpy as np
from track_video_bearing import proposals
from scale_guided_boundary import refine_scale_guided


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--replay',type=Path,required=True);p.add_argument('--coarse',type=Path,required=True)
    p.add_argument('--video',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1)
    rows=json.loads((a.replay/'observations.json').read_text());summary=json.loads((a.replay/'summary.json').read_text());coarse=json.loads(a.coarse.read_text(encoding='utf-8'))
    model=json.loads(a.model.read_text(encoding='utf-8'));by={}
    if summary['source_sha256']!=coarse['video_sha256']:raise ValueError('Different coarse and replay source')
    for r in coarse['frames']:by.setdefault(r['frame'],[]).append(r)
    candidates={i:proposals(by[i],[350,420,1370,230]) for i in range(len(rows))}
    details=[]
    with av.open(str(a.video)) as source:
        for i,f in enumerate(source.decode(video=0)):
            r=rows[i]
            if (f.pts,[f.time_base.numerator,f.time_base.denominator])!=(r['pts'],r['time_base']):raise ValueError('Source PTS mismatch')
            if r['reason']!='no_scale_supported_current_boundary':continue
            cs=candidates[i]
            if len(cs)!=1:raise ValueError('Unexpected coarse-candidate multiplicity')
            fit,diag=refine_scale_guided(cv2.cvtColor(f.to_ndarray(format='bgr24'),cv2.COLOR_BGR2GRAY),cs[0]['center'],r['reference'],model)
            if fit is not None or diag['reason']!=r['reason']:raise ValueError('Diagnostic rerun changed original decision')
            checks=[x['scale_check']['reason'] for x in diag['attempts'] if 'scale_check' in x]
            if 'provisional_scale_consistent' in checks:primary='supported_scale_but_coarse_offset_gate'
            elif 'outside_reviewed_scale_coverage' in checks:primary='outside_reviewed_position_coverage'
            elif 'scale_mismatch' in checks:primary='supported_image_candidate_wrong_scale'
            else:primary='no_supported_current_image_geometry'
            details.append(dict(frame=i,time_s=r['time_s'],primary=primary,attempt_reasons=dict(Counter(x['reason'] for x in diag['attempts'])),scale_check_reasons=dict(Counter(checks))))
    runs=[];i=0;median_dt=float(np.median(np.diff([r['time_s'] for r in rows])))
    while i<len(rows):
        if rows[i]['center'] is not None:i+=1;continue
        start=i
        while i<len(rows) and rows[i]['center'] is None:i+=1
        end=i-1
        runs.append(dict(start_frame=start,end_frame=end,frames=i-start,start_s=rows[start]['time_s'],end_s=rows[end]['time_s'],
            display_missing_duration_s=(rows[i]['time_s'] if i<len(rows) else rows[end]['time_s']+median_dt)-rows[start]['time_s'],
            neighboring_observation_gap_s=rows[i]['time_s']-rows[start-1]['time_s'] if start>0 and i<len(rows) else None,
            reasons=dict(Counter(r['reason'] for r in rows[start:i]))))
    missing=[r for r in rows if r['center'] is None];coarse_missing=[r for r in missing if r['reason']=='no_unique_coarse_candidate']
    result=dict(frames=len(rows),observed_frames=len(rows)-len(missing),missing_frames=len(missing),missing_runs=len(runs),
        longest_run_frames=max(r['frames'] for r in runs),longest_display_missing_s=max(r['display_missing_duration_s'] for r in runs),
        run_length_histogram=dict(Counter(str(r['frames']) for r in runs)),
        single_frame_runs=sum(r['frames']==1 for r in runs),one_or_two_frame_runs=sum(r['frames']<=2 for r in runs),
        coarse_no_candidate_frames=sum(len(candidates[r['frame']])==0 for r in coarse_missing),
        coarse_multiple_candidate_frames=sum(len(candidates[r['frame']])>1 for r in coarse_missing),
        current_image_rejection_breakdown=dict(Counter(d['primary'] for d in details)),
        reasons=dict(Counter(r['reason'] for r in missing)),
        no_predictions_inserted=True,not_a_measure_of_correct_tracking_rate=True)
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');(a.output/'runs.json').write_text(json.dumps(runs,indent=2)+'\n');(a.output/'edge-diagnostics.json').write_text(json.dumps(details,indent=2)+'\n')
    longest=sorted(runs,key=lambda r:-r['display_missing_duration_s'])[:12]
    text=['# 第 5 段缺测片段审计','',f'共 {len(rows)} 帧，缺测 {len(missing)} 帧，分为 {len(runs)} 个连续片段。以下不是错误跟踪率。','',
          '| 起止帧 | 源片时间 | 缺测帧数 | 缺测显示窗口 | 原因分布 |','| --- | --- | ---: | ---: | --- |']
    for r in longest:text.append(f'| {r["start_frame"]}–{r["end_frame"]} | {r["start_s"]:.3f}–{r["end_s"]:.3f} s | {r["frames"]} | {r["display_missing_duration_s"]:.3f} s | {r["reasons"]} |')
    (a.output/'README.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
