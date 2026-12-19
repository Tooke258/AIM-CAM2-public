"""Audit research search budgets: latency, coverage loss and changed geometry."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

def read(p):return json.loads(p.read_text())
def stats(v):return dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(np.max(v))) if v else dict(n=0)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root;out=dict(board={},replays={},adopted=False)
    old_board=read(root.parent/'cam2-balanced-pipeline-20261120/aim-balanced-20261120-batch1.json')['rows']
    for mode in ['baseline','tiered','bounded']:
        runs=[read(root/f'aim-budget-20261120-{mode}{i}.json') for i in [1,2]];rows=[r for d in runs for r in d['rows']]
        assert all(d['search_budget']==mode and not d['fake_npu'] and d['limited_seed_quorum']==1 for d in runs)
        for d in runs:
            assert [r['frame_id'] for r in d['rows']]==list(range(90));src={r['frame_id']:r for r in d['source_rows']}
            assert all(r['npu_signature']==src[r['frame_id']]['npu_signature'] and r['npu_count']==src[r['frame_id']]['npu_count'] for r in d['rows'])
            assert all(not any(r[k] for k in ['angle_valid','measurement_valid','prediction_used']) for r in d['rows'])
        assert all(all(x[k]==y[k] for k in ['center','source','attempt_reasons','alpha_rad']) for x,y in zip(runs[0]['rows'],runs[1]['rows']))
        if mode=='baseline':assert all(all(x[k]==y[k] for k in ['center','source','attempt_reasons','alpha_rad']) for x,y in zip(runs[0]['rows'],old_board))
        wall=sum(d['wall_ms'] for d in runs)
        out['board'][mode]=dict(frames=len(rows),throughput_hz=len(rows)*1000/wall,sources=dict(Counter(r['source'] for r in rows)),candidate_frames=sum(r['center'] is not None for r in rows),fine_ms=stats([r['fine_ms'] for r in rows]),processing_ms=stats([r['reference_ms']+r['fine_ms']+r['join_wait_ms']+r['crc_and_bookkeeping_ms'] for r in rows]),age_ms=stats([r['age_ms'] for r in rows]),heavy_escalations=sum('full' in r['attempt_reasons'] and r['source']!='OUTER_LIMITED' for r in rows) if mode=='tiered' else sum('full' in r['attempt_reasons'] for r in rows) if mode=='baseline' else 0,repeat_matches=True)
    for mode in ['tiered','bounded','q1-tiered','q1-bounded']:
        counts=Counter();lost=[];added=[];deltas=[];heavy=0;partial_anchors=0;available=0;baseline_available=0;partial_chain_count=0;circ_calls=0;cache_hits=0
        for clip in [2,3,5]:
            rows=read(root/mode/f'clip{clip}/observations.json');old=read(root.parent/f'cam2-outer-first-20261120-v4/clip{clip}/observations.json');counts.update(r['source'] for r in rows);partial_chain=False
            assert len(rows)==len(old)
            for i,(r,b) in enumerate(zip(rows,old)):
                assert r['pts']==b['pts'] and r['time_base']==b['time_base'];assert not any(r[k] for k in ['angle_valid','measurement_valid','prediction_used'])
                full=r['attempts'].get('full',{});heavy+=full.get('search_scope')=='full';circ_calls+=full.get('native_circle_calls',0);cache_hits+=full.get('circle_cache_hits',0)
                if r['source']=='OUTER_LIMITED':
                    assert not r['fit']['search_complete'] and not r['fit']['unsearched_competitors_excluded'];partial_chain=True;partial_anchors+=1
                if r['source']=='OUTER_FULL':partial_chain=False
                if r['source']=='OUTER_LOCAL' and partial_chain:partial_chain_count+=1
                available+=r['center'] is not None;baseline_available+=b['center'] is not None
                if b['center'] is not None and r['center'] is None:lost.append([clip,i])
                if b['center'] is None and r['center'] is not None:added.append([clip,i])
                if b['center'] is not None and r['center'] is not None:
                    delta=float(np.linalg.norm(np.asarray(b['center'])-r['center']))
                    if delta>1e-8:deltas.append(dict(clip=clip,frame=i,delta_px=delta,before=b['source'],after=r['source']))
        out['replays'][mode]=dict(frames=2357,sources=dict(counts),baseline_candidate_frames=baseline_available,candidate_frames=available,lost_old_outputs=lost,new_outputs=added,heavy_escalations=heavy,cached_circle_calls=circ_calls,cache_hits=cache_hits,partial_anchor_initializations=partial_anchors,local_after_partial_anchor=partial_chain_count,changed_centers=len(deltas),center_delta_px=stats([d['delta_px'] for d in deltas]),largest_changes=sorted(deltas,key=lambda d:-d['delta_px'])[:16])
    (root/'verification.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(board=out['board'],replay={m:{k:v for k,v in x.items() if k not in ['largest_changes','lost_old_outputs','new_outputs']} for m,x in out['replays'].items()}),indent=2))

if __name__=='__main__':main()
