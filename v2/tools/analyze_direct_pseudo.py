"""Score direct-pseudo bypass without hiding missing or extrapolated outputs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

POLICIES=['baseline','local-pseudo','pseudo-only']
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(v):
    return dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(np.max(v))) if v else dict(n=0)
def longest_missing(rows):
    longest=run=0
    for r in rows:
        run=run+1 if r['center'] is None else 0;longest=max(longest,run)
    return longest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--board',action='store_true');a=p.parse_args();root=a.root
    prior=root.parent/'cam2-quality-latency-20261120'
    labels=read(prior/'manual-labels.json');clips={};errors={};result=dict(scope=__doc__,adopted=False,pc_chronological={},board={})
    for policy in POLICIES:
        folder=root/f'replay-{policy}';manifest=read(folder/'frozen-before-run.json')
        assert manifest['outer_policy']==policy and not manifest['independent_control_executed']
        assert all(sha(folder/'sources'/n)==h for n,h in manifest['algorithm_sha256'].items())
        clips[policy]={c:read(folder/f'clip{c}/observations.json') for c in [2,3,5]}
        errors[policy]={r['id']:(float(np.linalg.norm(np.asarray(clips[policy][r['clip']][r['frame']]['center'])-r['center'])) if clips[policy][r['clip']][r['frame']]['center'] is not None else None) for r in labels}
    common=[r['id'] for r in labels if all(errors[n][r['id']] is not None for n in POLICIES)]
    for c in [2,3,5]:
        old=read(prior/f'clean-replay-local1/clip{c}/observations.json');new=clips['baseline'][c]
        assert len(old)==len(new) and all(x['source']==y['source'] and x['center']==y['center'] for x,y in zip(old,new))
    for policy in POLICIES:
        rows=[r for rr in clips[policy].values() for r in rr];e=errors[policy];lost=[];added=[];deltas=[]
        for c in [2,3,5]:
            for i,(b,r) in enumerate(zip(clips['baseline'][c],clips[policy][c])):
                assert (b['pts'],b['time_base'])==(r['pts'],r['time_base'])
                assert not any(r[k] for k in ['angle_valid','measurement_valid','prediction_used'])
                if b['center'] is not None and r['center'] is None:lost.append([c,i])
                if b['center'] is None and r['center'] is not None:added.append([c,i])
                if b['center'] is not None and r['center'] is not None:deltas.append(float(np.linalg.norm(np.asarray(b['center'])-r['center'])))
        paired=[(e[k]-errors['baseline'][k],k) for k in e if e[k] is not None and errors['baseline'][k] is not None]
        result['pc_chronological'][policy]=dict(
            frames=len(rows),sources=dict(Counter(r['source'] for r in rows)),candidate_frames=sum(r['center'] is not None for r in rows),
            full_calls=sum('full' in r['attempts'] for r in rows),recovery_calls=sum('recovery' in r['attempts'] for r in rows),pseudo_calls=sum('pseudo' in r['attempts'] for r in rows),
            pseudo_local=sum(r['attempts'].get('pseudo',{}).get('search_source')=='pseudo_local' for r in rows),pseudo_full=sum(r['attempts'].get('pseudo',{}).get('search_source')=='pseudo_full' for r in rows),
            mapped_extrapolated=sum(bool(r['fit'] and r['fit'].get('mapping_outside_empirical_box')) for r in rows),
            local_failures=dict(Counter(r['attempts']['local']['reason'] for r in rows if 'local' in r['attempts'] and r['source']!='OUTER_LOCAL')),
            per_clip={c:dict(frames=len(rr),candidates=sum(r['center'] is not None for r in rr),longest_missing_frames=longest_missing(rr),full_call_frames=[r['frame'] for r in rr if 'full' in r['attempts']]) for c,rr in clips[policy].items()},
            lost_old_outputs=lost,new_outputs=added,shared_center_delta_px=stats(deltas),
            manual_available=sum(v is not None for v in e.values()),common_ids=common,common_error_px=stats([e[k] for k in common]),
            paired_maximum_positive_extra_px=max([0.]+[v for v,k in paired]),worst_paired_extra=max(paired,default=None),
            manual_records=[dict(**r,error_px=e[r['id']],source=clips[policy][r['clip']][r['frame']]['source']) for r in labels],
            baseline_reproduced_unchanged=policy=='baseline')
    if a.board:
        all_manual={};lat={}
        for policy in POLICIES:
            files=[root/f'aim-direct-pseudo-20261121-latency-{policy}{i}.json' for i in [1,2]];runs=[read(f) for f in files]
            for d in runs:
                assert not d['fake_npu'] and d['outer_policy']==policy
                assert [r['frame_id'] for r in d['rows']]==list(range(90))
                source={r['frame_id']:r for r in d['source_rows']}
                assert all(all(r[k]==source[r['frame_id']][k] for k in ['npu_signature','npu_count']) for r in d['rows'])
                assert all(not any(r[k] for k in ['measurement_valid','angle_valid','prediction_used']) for r in d['rows'])
            assert all(all(x[k]==y[k] for k in ['source','center','attempt_reasons']) for x,y in zip(runs[0]['rows'],runs[1]['rows']))
            rows=[r for d in runs for r in d['rows']]
            lat[policy]=dict(processing_ms=stats([r['reference_ms']+r['fine_ms']+r['join_wait_ms']+r['crc_and_bookkeeping_ms'] for r in rows]),
                parts_ms={k:stats([r[k] for r in rows]) for k in ['reference_ms','fine_ms','join_wait_ms','crc_and_bookkeeping_ms']},
                stages_ms={k:stats([r['algorithm_times_ms'][k] for r in rows]) for k in ['local_ms','full_ms','recovery_ms','pseudo_ms']},
                throughput_hz=len(rows)*1000/sum(d['wall_ms'] for d in runs),sources=dict(Counter(r['source'] for r in rows)),repeat_matches=True)
            m=read(root/f'aim-direct-pseudo-20261121-manual-{policy}.json');first={r['id']:r for r in m['rows'] if r['repeat']==0};second={r['id']:r for r in m['rows'] if r['repeat']==1}
            assert set(first)==set(second)=={r['id'] for r in labels}
            assert all(all(first[k][v]==second[k][v] for v in ['center','source','reasons']) for k in first)
            all_manual[policy]={l['id']:float(np.linalg.norm(np.asarray(first[l['id']]['center'])-l['center'])) if first[l['id']]['center'] is not None else None for l in labels}
        board_common=[r['id'] for r in labels if all(all_manual[n][r['id']] is not None for n in POLICIES)]
        for policy in POLICIES:
            result['board'][policy]=dict(latency=lat[policy],conditional_manual=dict(common_ids=board_common,common_error_px=stats([all_manual[policy][k] for k in board_common]),available=sum(v is not None for v in all_manual[policy].values()),records=all_manual[policy]))
    (root/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(pc={n:dict(outputs=v['candidate_frames'],full=v['full_calls'],manual=v['manual_available'],common=v['common_error_px'],lost=len(v['lost_old_outputs']),added=len(v['new_outputs']),extrapolated=v['mapped_extrapolated']) for n,v in result['pc_chronological'].items()},board=result['board']),indent=2))

if __name__=='__main__':main()
