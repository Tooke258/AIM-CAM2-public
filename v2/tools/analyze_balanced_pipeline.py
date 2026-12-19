"""Audit saved-frame CPU/NPU pipeline outputs and application load accounting."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(v):return dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(np.max(v))) if v else dict(n=0)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--ellipse-experiment',action='store_true');a=p.parse_args();root=a.root
    names=['circle1','all1','all2','circle2'] if a.ellipse_experiment else ['original1','batch1','batch2','original2','latest']
    prefix='aim-balanced-v2-20261120' if a.ellipse_experiment else 'aim-balanced-20261120'
    runs={n:read(root/f'{prefix}-{n}.json') for n in names};base=runs[names[0]];checks={}
    for name,r in runs.items():
        assert not r['fake_npu'] and r['source_sha256']==base['source_sha256'] and r['fixture_sha256']==base['fixture_sha256']
        rows=r['rows'];ids=[x['frame_id'] for x in rows];sources={x['frame_id']:x for x in r['source_rows']}
        assert ids==sorted(set(ids));assert all(not any(x[k] for k in ['angle_valid','measurement_valid','prediction_used']) for x in rows)
        assert all(x['npu_signature']==sources[x['frame_id']]['npu_signature'] and x['npu_count']==sources[x['frame_id']]['npu_count'] for x in rows)
        if name!='latest':
            assert ids==list(range(90))
            assert all(all(x[k]==y[k] for k in ['center','source','attempt_reasons','alpha_rad']) for x,y in zip(rows,base['rows']))
        else:
            assert r['same_subsequence_verification']['match']
            ledger=ids+r['dropped_ids']+r['schedule_skipped_ids'];assert sorted(ledger)==list(range(90))
        batches=r['circle_batches'];wall=r['wall_ms']/1000;consumer=r['worker_cpu_seconds']['1'];producer=r['worker_cpu_seconds']['0'];helper=sum(b['helper']['cpu_ms'] for b in batches)/1000
        assert helper<=consumer
        assert all(b['main']['thread_id']!=b['helper']['thread_id'] and b['main']['count']+b['helper']['count']==b['seed_count'] for b in batches)
        checks[name]=dict(summary=r['summary'],frame_ids=ids,batches=len(batches),batch_overlap_ms=stats([b['overlap_ms'] for b in batches]),batch_join_wait_ms=stats([b['join_wait_ms'] for b in batches]),cpu_seconds=dict(consumer_process_including_helper=consumer,main_lane_estimate=consumer-helper,helper_batch_work=helper,producer=producer),average_application_cores=(consumer+producer)/wall,npu_call_wall_fraction=sum(x['npu_ms'] for x in r['source_rows'])/1000/wall,
            # This is CPU time of the application's threads/processes, not a
            # per-physical-core utilization measurement. Inference call wall
            # includes driver/wait and is not hardware NPU utilization.
            full_frame_fine_ms=stats([x['fine_ms'] for x in rows if x['source']=='OUTER_FULL']),normal_frame_fine_ms=stats([x['fine_ms'] for x in rows if x['source']=='OUTER_LOCAL']))
    aggregate={}
    groups=[('circle',['circle1','circle2']),('all',['all1','all2'])] if a.ellipse_experiment else [('original',['original1','original2']),('batch',['batch1','batch2'])]
    for label,names in groups:
        selected=[runs[n] for n in names];rows=[r for x in selected for r in x['rows']];wall=sum(x['wall_ms'] for x in selected)
        aggregate[label]=dict(frames=len(rows),throughput_hz=len(rows)*1000/wall,age_ms=stats([r['age_ms'] for r in rows]),fine_ms=stats([r['fine_ms'] for r in rows]),reference_ms=stats([r['reference_ms'] for r in rows]),queue_wait_ms=stats([r['queue_wait_ms'] for r in rows]),normal_fine_ms=stats([r['fine_ms'] for r in rows if r['source']=='OUTER_LOCAL']),full_fine_ms=stats([r['fine_ms'] for r in rows if r['source']=='OUTER_FULL']),average_application_cores=sum(x['worker_cpu_seconds']['0']+x['worker_cpu_seconds']['1'] for x in selected)/(wall/1000))
    result=dict(scope='Saved gray plus synthetic local color reference; real NPU co-load, frozen same-frame coarse boxes; no camera or new identity accuracy claim',runs=checks,aggregate=aggregate,throughput_gain_fraction=aggregate[groups[1][0]]['throughput_hz']/aggregate[groups[0][0]]['throughput_hz']-1,all_pairs_match=True,hardware_npu_utilization_measured=False,physical_core_utilization_measured=False,adopted_in_installed_app=False)
    (root/('ellipse-verification.json' if a.ellipse_experiment else 'verification.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(aggregate=aggregate,throughput_gain_fraction=result['throughput_gain_fraction'],loads={n:dict(cores=v['average_application_cores'],cpu=v['cpu_seconds'],npu_call_fraction=v['npu_call_wall_fraction']) for n,v in checks.items()}),indent=2))

if __name__=='__main__':main()
