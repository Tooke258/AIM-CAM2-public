"""Discrete accuracy/latency trade-off: matched labels, missing counts, tails."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from tracking_cpu_native import SAMPLING_PROFILES

def read(p):return json.loads(p.read_text())
def stats(v):return dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(np.max(v))) if v else dict(n=0)

def errors(rows,labels):
    return {key:(float(np.linalg.norm(np.asarray(rows[key]['center'])-l['center'])) if rows[key]['center'] is not None else None) for key,l in labels.items()}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--profiles',nargs='+',choices=list(SAMPLING_PROFILES),default=list(SAMPLING_PROFILES));p.add_argument('--output',type=Path);p.add_argument('--replay-prefix',default='replay');a=p.parse_args();root=a.root
    labels={r['id']:r for r in read(root/'manual-labels.json')};profiles=a.profiles;board={};latency={};pc={};all_manual={}
    for name in ['oldbaseline']+profiles:
        manual=read(root/f'aim-quality-20261121-manual-{name}.json');selected={r['id']:r for r in manual['rows'] if r['repeat']==0};assert set(selected)==set(labels)
        assert all(not r['angle_valid'] and not r['measurement_valid'] for r in selected.values());all_manual[name]=selected;board[name]=errors(selected,labels)
        runs=[read(root/f'aim-quality-20261121-latency-{name}{i}.json') for i in [1,2]]
        for d in runs:
            assert not d['fake_npu'];assert [r['frame_id'] for r in d['rows']]==list(range(90))
            source={r['frame_id']:r for r in d['source_rows']}
            assert all(r['npu_signature']==source[r['frame_id']]['npu_signature'] and r['npu_count']==source[r['frame_id']]['npu_count'] for r in d['rows'])
            assert all(not any(r[k] for k in ['angle_valid','measurement_valid','prediction_used']) for r in d['rows'])
        assert all(all(x[k]==y[k] for k in ['source','center','attempt_reasons','alpha_rad']) for x,y in zip(runs[0]['rows'],runs[1]['rows']))
        rows=[r for d in runs for r in d['rows']];wall=sum(d['wall_ms'] for d in runs)
        latency[name]=dict(processing_ms=stats([r['reference_ms']+r['fine_ms']+r['crc_and_bookkeeping_ms']+r['join_wait_ms'] for r in rows]),without_crc_ms=stats([r['reference_ms']+r['fine_ms']+r['join_wait_ms'] for r in rows]),fine_ms=stats([r['fine_ms'] for r in rows]),age_ms=stats([r['age_ms'] for r in rows]),sources=dict(Counter(r['source'] for r in rows)),candidate_frames=sum(r['center'] is not None for r in rows),throughput_hz=len(rows)*1000/wall,repeat_matches=True)
    assert all(all_manual['oldbaseline'][k]['center']==all_manual['baseline'][k]['center'] and all_manual['oldbaseline'][k]['source']==all_manual['baseline'][k]['source'] for k in labels)
    common_board=[k for k in labels if all(board[n][k] is not None for n in profiles)]
    baseline_clips={c:read(root/f'{a.replay_prefix}-baseline/clip{c}/observations.json') for c in [2,3,5]}
    for name in profiles:
        clips={c:read(root/f'{a.replay_prefix}-{name}/clip{c}/observations.json') for c in [2,3,5]};rows=[r for v in clips.values() for r in v]
        error=errors({k:clips[l['clip']][l['frame']] for k,l in labels.items()},labels)
        deltas=[];lost=[];added=[]
        for c in [2,3,5]:
            for i,(b,r) in enumerate(zip(baseline_clips[c],clips[c])):
                assert b['pts']==r['pts'] and b['time_base']==r['time_base']
                if b['center'] is not None and r['center'] is None:lost.append([c,i])
                if b['center'] is None and r['center'] is not None:added.append([c,i])
                if b['center'] is not None and r['center'] is not None:deltas.append(float(np.linalg.norm(np.asarray(b['center'])-r['center'])))
        pc[name]=dict(errors=error,outputs=sum(r['center'] is not None for r in rows),sources=dict(Counter(r['source'] for r in rows)),full_calls=sum('full' in r['attempts'] for r in rows),lost_old=lost,added=added,shared_center_delta_px=stats(deltas))
    common_pc=[k for k in labels if all(pc[n]['errors'][k] is not None for n in profiles)]
    result=dict(scope='CAM2 conditional same frozen baseline initializations for 30 manual images; latency from separate chronological 90-frame NPU co-load repeated twice. PC full-rollout audit is separate. Pixel manual-reference error is not metric accuracy.',pc_replay_prefix=a.replay_prefix,common_board_ids=common_board,common_pc_ids=common_pc,profiles={})
    for name in profiles:
        e=board[name];paired=[k for k in labels if e[k] is not None and board['baseline'][k] is not None]
        delta=[e[k]-board['baseline'][k] for k in paired]
        records=[dict(id=k,role=labels[k]['role'],error_px=e[k],baseline_error_px=board['baseline'][k],source=all_manual[name][k]['source']) for k in labels]
        result['profiles'][name]=dict(parameters=dict(angles=128//SAMPLING_PROFILES[name][0],radial_samples=20//SAMPLING_PROFILES[name][1]+1,maximum_iterations=SAMPLING_PROFILES[name][2],coordinate_sampling='OpenCV 1/32 grid' if name=='fixed32' else 'float bilinear',local_verification_seeds=1 if name=='local1' else 3),latency=latency[name],board_manual=dict(available=sum(v is not None for v in e.values()),missing=[k for k,v in e.items() if v is None],matched_common_error_px=stats([e[k] for k in common_board]),all_available_error_px=stats([v for v in e.values() if v is not None]),paired_count=len(paired),paired_error_increase_px=stats(delta),maximum_positive_error_increase_px=max([0.]+delta),records=records),pc_chronological=dict(candidate_frames=pc[name]['outputs'],sources=pc[name]['sources'],full_calls=pc[name]['full_calls'],manual_available=sum(v is not None for v in pc[name]['errors'].values()),matched_common_error_px=stats([pc[name]['errors'][k] for k in common_pc]),all_available_error_px=stats([v for v in pc[name]['errors'].values() if v is not None]),manual_records=[dict(id=k,error_px=v) for k,v in pc[name]['errors'].items()]))
        paired_pc=[(v-pc['baseline']['errors'][k],k,v,pc['baseline']['errors'][k]) for k,v in pc[name]['errors'].items() if v is not None and pc['baseline']['errors'][k] is not None]
        result['profiles'][name]['pc_chronological'].update(maximum_positive_error_increase_px=max([0.]+[v[0] for v in paired_pc]),worst_extra_error_case=max(paired_pc,default=None),lost_old_outputs=pc[name]['lost_old'],new_outputs=pc[name]['added'],shared_center_delta_px=pc[name]['shared_center_delta_px'])
    result['old_library_control']=dict(same_manual_centers_and_sources=True,latency=latency['oldbaseline'])
    result['additional_controls']={}
    for name in ['baselinev2','baselinev3']:
        if not (root/f'aim-quality-20261121-latency-{name}2.json').exists():continue
        m=read(root/f'aim-quality-20261121-manual-{name}.json');selected={r['id']:r for r in m['rows'] if r['repeat']==0}
        assert all(selected[k]['source']==all_manual['baseline'][k]['source'] and selected[k]['center']==all_manual['baseline'][k]['center'] for k in labels)
        d=[read(root/f'aim-quality-20261121-latency-{name}{i}.json') for i in [1,2]];rr=[r for x in d for r in x['rows']]
        assert all(all(x[k]==y[k] for k in ['source','center','attempt_reasons','alpha_rad']) for x,y in zip(d[0]['rows'],d[1]['rows']))
        result['additional_controls'][name]=dict(same_manual_centers_and_sources=True,processing_ms=stats([r['reference_ms']+r['fine_ms']+r['crc_and_bookkeeping_ms']+r['join_wait_ms'] for r in rr]),throughput_hz=len(rr)*1000/sum(x['wall_ms'] for x in d))
    (a.output or root/'quality-latency.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(common_board=len(common_board),common_pc=len(common_pc),profiles={n:dict(processing=v['latency']['processing_ms'],board_error=v['board_manual']['matched_common_error_px'],max_extra=v['board_manual']['maximum_positive_error_increase_px'],manual_available=v['board_manual']['available'],pc_outputs=v['pc_chronological']['candidate_frames']) for n,v in result['profiles'].items()}),indent=2))

if __name__=='__main__':main()
