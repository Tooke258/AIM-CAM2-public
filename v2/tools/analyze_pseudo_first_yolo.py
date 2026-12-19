"""Separate current YOLO box-center availability from refined-center accuracy."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from analyze_direct_pseudo import read,sha,stats

POLICIES=['baseline','pseudo-first','pseudo-first-trusted']
def fine(row):return row['center'] is not None and row['source']!='YOLO_CENTER'
def longest(rows,test):
    run=longest=0
    for r in rows:run=run+1 if test(r) else 0;longest=max(run,longest)
    return longest
def error(row,label):return float(np.linalg.norm(np.asarray(row['center'])-label['center'])) if row['center'] is not None else None

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--board',action='store_true');a=p.parse_args();root=a.root
    labels=read(root.parent/'cam2-quality-latency-20261120/manual-labels.json');data={}
    policies=POLICIES+(['pseudo-local-first'] if (root/'replay-pseudo-local-first/summary.json').exists() else [])
    controls=['compat']+(['compat-v2'] if (root/'replay-compat-v2/summary.json').exists() else [])
    for policy in policies+controls:
        folder=root/f'replay-{policy}';manifest=read(folder/'frozen-before-run.json')
        assert not manifest['independent_control_executed']
        assert all(sha(folder/'sources'/n)==v for n,v in manifest['algorithm_sha256'].items())
        data[policy]={c:read(folder/f'clip{c}/observations.json') for c in [2,3,5]}
    for c in [2,3,5]:
        prior=read(root.parent/f'cam2-direct-pseudo-20261121/replay-baseline/clip{c}/observations.json')
        for before,compat,baseline in zip(prior,data['compat'][c],data['baseline'][c]):
            assert before['source']==compat['source'] and before['center']==compat['center']
            assert fine(compat)==fine(baseline)
            if fine(compat):assert baseline['source']==compat['source'] and baseline['center']==compat['center']
        if 'compat-v2' in data:assert all(x['center']==y['center'] and x['source']==y['source'] for x,y in zip(prior,data['compat-v2'][c]))
    result=dict(scope=__doc__,adopted=False,pc={},board={},legacy_default_reproduced=True)
    common_fine=[l['id'] for l in labels if all(fine(data[n][l['clip']][l['frame']]) for n in policies)]
    common_any=[l['id'] for l in labels if all(data[n][l['clip']][l['frame']]['center'] is not None for n in policies)]
    for policy in policies:
        clips=data[policy];rows=[r for rr in clips.values() for r in rr];manual=[];lost=[];added=[]
        for c,rr in clips.items():
            for i,r in enumerate(rr):
                b=data['baseline'][c][i];assert (b['pts'],b['time_base'])==(r['pts'],r['time_base'])
                assert not any(r[k] for k in ['measurement_valid','angle_valid','prediction_used'])
                if r['source']=='YOLO_CENTER':
                    assert r['chosen_coarse'] is not None and r['observation_quality']=='coarse_yolo'
                    box=np.asarray(r['chosen_coarse']['box']);assert np.array_equal(r['center'],(box[:2]+box[2:])/2)
                    assert r['fit']['geometry_family']=='detector_box_center'
                if policy=='pseudo-first-trusted':assert not (r['source']=='PSEUDO_MAPPED' and r['fit']['mapping_outside_empirical_box'])
                if fine(b) and not fine(r):lost.append([c,i])
                if not fine(b) and fine(r):added.append([c,i])
        for l in labels:
            r=clips[l['clip']][l['frame']];manual.append(dict(**l,source=r['source'],quality=r['observation_quality'],error_px=error(r,l)))
        result['pc'][policy]=dict(frames=len(rows),sources=dict(Counter(r['source'] for r in rows)),available=sum(r['center'] is not None for r in rows),refined=sum(fine(r) for r in rows),yolo=sum(r['source']=='YOLO_CENTER' for r in rows),
            full_calls=sum('full' in r['attempts'] for r in rows),pseudo_calls=sum(any(k in r['attempts'] for k in ['pseudo','pseudo_local']) for r in rows),early_pseudo_local_calls=sum('pseudo_local' in r['attempts'] for r in rows),recovery_calls=sum('recovery' in r['attempts'] for r in rows),
            rejected_extrapolations=sum('rejected_for_output' in r['attempts'].get('pseudo',{}) for r in rows),mapped_extrapolated=sum(bool(r['fit'] and r['fit'].get('mapping_outside_empirical_box')) for r in rows),
            lost_baseline_refined=lost,added_refined=added,manual_records=manual,
            common_all_ids=common_any,common_all_error_px=stats([r['error_px'] for r in manual if r['id'] in common_any]),
            common_refined_ids=common_fine,common_refined_error_px=stats([r['error_px'] for r in manual if r['id'] in common_fine]),
            labeled_error_by_source={s:stats([r['error_px'] for r in manual if r['source']==s and r['error_px'] is not None]) for s in sorted(set(r['source'] for r in manual))},
            per_clip={c:dict(frames=len(rr),available=sum(r['center'] is not None for r in rr),refined=sum(fine(r) for r in rr),longest_no_output=longest(rr,lambda r:r['center'] is None),longest_no_refined=longest(rr,lambda r:not fine(r))) for c,rr in clips.items()})
    if a.board:
        board_policies=[(n,n) for n in POLICIES]+([('baseline-v2','baseline'),('pseudo-local-first','pseudo-local-first')] if (root/'aim-pseudo-first-yolo-20261121-latency-pseudo-local-first2.json').exists() else [])
        for output_name,policy in board_policies:
            runs=[read(root/f'aim-pseudo-first-yolo-20261121-latency-{output_name}{i}.json') for i in [1,2]]
            for d in runs:
                assert d['outer_policy']==policy and d['yolo_center_fallback'] and not d['fake_npu']
                assert [r['frame_id'] for r in d['rows']]==list(range(90))
                sources={r['frame_id']:r for r in d['source_rows']}
                assert all(all(r[k]==sources[r['frame_id']][k] for k in ['npu_signature','npu_count']) for r in d['rows'])
            assert all(all(x[k]==y[k] for k in ['center','source','attempt_reasons','observation_quality']) for x,y in zip(runs[0]['rows'],runs[1]['rows']))
            rows=[r for d in runs for r in d['rows']]
            m=read(root/f'aim-pseudo-first-yolo-20261121-manual-{output_name}.json');first={r['id']:r for r in m['rows'] if r['repeat']==0};second={r['id']:r for r in m['rows'] if r['repeat']==1}
            assert all(all(first[k][v]==second[k][v] for v in ['center','source','reasons']) for k in first)
            assert set(first)=={l['id'] for l in labels}
            manual=[dict(id=l['id'],source=first[l['id']]['source'],error_px=error(first[l['id']],l)) for l in labels]
            result['board'][output_name]=dict(processing_ms=stats([r['reference_ms']+r['fine_ms']+r['join_wait_ms']+r['crc_and_bookkeeping_ms'] for r in rows]),
                throughput_hz=len(rows)*1000/sum(d['wall_ms'] for d in runs),sources=dict(Counter(r['source'] for r in rows)),
                stages_ms={k:stats([r['algorithm_times_ms'][k] for r in rows]) for k in ['local_ms','full_ms','recovery_ms','pseudo_ms']},
                conditional_manual_records=manual,conditional_all_error_px=stats([r['error_px'] for r in manual if r['error_px'] is not None]),repeats_identical=True)
    (root/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(pc={n:{k:v[k] for k in ['available','refined','yolo','full_calls','mapped_extrapolated','common_all_error_px','common_refined_error_px']} for n,v in result['pc'].items()},board={n:{k:v[k] for k in ['processing_ms','throughput_hz','sources']} for n,v in result['board'].items()}),indent=2))

if __name__=='__main__':main()
