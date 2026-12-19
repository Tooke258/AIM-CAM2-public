"""Opt-in local gate sweep; frozen coarse inputs, no camera or default changes.

Chronological saved color-anchor fixture and separate manual cases evaluated
under frozen baseline history. The latter are counterfactuals, not a full replay.
Manual labels are used for scoring only, never as seeds or scale references.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from collections import Counter
from copy import deepcopy
from copy import copy
from dataclasses import asdict
from functools import partial
import hashlib
import json
from pathlib import Path
import re
import time
import av
import cv2
import numpy as np
from benchmark_local_pipeline import Processor,read,stats
from outer_first_tracking import LocalGatePolicy,OuterLocalRefiner
from tracking_cpu_native import NativeTrackingCircle
from trough_strip_reference import detect_trough_strip
from trough_reference_batch import robust_edge_batch
from trough_width_reference import local_trough_width


POLICIES={
    'baseline':dict(strength=None,gates=LocalGatePolicy()),
    'spread3':dict(strength=None,gates=LocalGatePolicy(center_spread_px=3)),
    'two_of_three':dict(strength=None,gates=LocalGatePolicy(minimum_seed_successes=2)),
    'circle_difference4':dict(strength=None,gates=LocalGatePolicy(circle_diameter_difference_px=4)),
    'strength22':dict(strength=22.,gates=LocalGatePolicy()),
    'strength18':dict(strength=18.,gates=LocalGatePolicy()),
}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def configure(processor,policy):
    processor.reset();local=processor.tracker.local
    local.gates=policy['gates']
    # Local only: full searches/recovery/pseudo retain the default native kernel.
    local.circle=NativeTrackingCircle(processor.args.circle_library,processor.args.dll_dir,minimum_strength=policy['strength'])
    return local

def labels(repo,base):
    result={}
    for p in [repo/'v2/docs/data/cam2-reviewed-scale-20261119/manual-fits.json',repo/'v2/docs/data/cam2-endpoint-reviewed-20261119/manual-fits.json']:
        for row in read(p)['records']:
            m=re.search(r'C([235])-F([0-9]+)',row['id'])
            if m and row['fit_valid']:result[(int(m[1]),int(m[2]))]=row
    for row in read(base/'cam2-paired-calibration-20261120/reviewed/manual-pairs.json')['records']:
        key=(row['clip'],row['frame'])
        if row['pair_available'] and key[0] in [2,3,5] and key not in result:result[key]=dict(id=row['id'],role=row['role'],ellipse=row['outer_ellipse'])
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['base','bundle','output','circle-library','numerics-library','mandatory-library','old-circle-library']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--dll-dir',action='append',type=Path,default=[]);a=p.parse_args()
    cv2.setNumThreads(1);a.output.mkdir(parents=True,exist_ok=False)
    repo=Path(__file__).resolve().parents[2];fixture=read(a.bundle/'fixture.json');proc=Processor(a,fixture)
    old_circle=NativeTrackingCircle(a.old_circle_library,a.dll_dir)
    source_paths=[Path(__file__),Path(__file__).with_name('outer_first_tracking.py'),Path(__file__).with_name('tracking_cpu_native.py')]
    manifests={str(f):sha(f) for f in source_paths}
    write(a.output/'frozen-before-run.json',dict(source_sha256=manifests,fixture_sha256=sha(a.bundle/'fixture.json'),library_sha256={str(f):sha(f) for f in [a.circle_library,a.old_circle_library,a.numerics_library,a.mandatory_library]},policies={n:dict(strength=v['strength'],gates=asdict(v['gates'])) for n,v in POLICIES.items()},adopted=False))
    payloads=[np.fromfile(a.bundle/s['payload'],np.uint8) for s in fixture['samples']]
    for data,s in zip(payloads,fixture['samples']):
        if hashlib.sha256(data.tobytes()).hexdigest()!=s['payload_sha256']:raise ValueError('Payload changed')
    refs=[proc.reference_step(data) for data in payloads]
    chronological={}
    for name,policy in POLICIES.items():
        configure(proc,policy);rows=[]
        for (gray,ref),sample in zip(refs,fixture['samples']):
            rows.append(proc.fine_step(gray,ref,sample))
        chronological[name]=dict(sources=dict(Counter(r['source'] for r in rows)),full_calls=sum('full' in r['attempt_reasons'] for r in rows),local_reasons=dict(Counter(r['attempt_reasons'].get('local') for r in rows)),fine_ms=stats([r['algorithm_times_ms']['step_ms'] for r in rows]),rows=rows)
        write(a.output/f'chronological-{name}.json',chronological[name]);print('chronological',name,chronological[name]['sources'],flush=True)
    baseline=chronological['baseline']['rows']
    old_args=copy(a);old_args.circle_library=a.old_circle_library;old_proc=Processor(old_args,fixture)
    old_rows=[old_proc.fine_step(gray,ref,sample) for (gray,ref),sample in zip(refs,fixture['samples'])]
    write(a.output/'old-build-control.json',dict(sources=dict(Counter(r['source'] for r in old_rows)),rows=old_rows,changed_frames=[dict(frame_id=b['frame_id'],old_source=o['source'],new_source=b['source'],center_delta_px=float(np.linalg.norm(np.asarray(b['center'])-o['center'])) if b['center'] is not None and o['center'] is not None else None) for o,b in zip(old_rows,baseline) if o['source']!=b['source'] or o['center']!=b['center']]))
    for name,result in chronological.items():
        result['changed_frames']=[dict(frame_id=r['frame_id'],before=b['source'],after=r['source'],center_delta_px=float(np.linalg.norm(np.asarray(r['center'])-b['center'])) if r['center'] is not None and b['center'] is not None else None) for b,r in zip(baseline,result['rows']) if b['source']!=r['source'] or b['center']!=r['center']]
    # Thirty historical manual cases, with the last full anchor reconstructed
    # from automatic baseline fits. No manual center enters this state.
    manual=labels(repo,a.base);manual_results={n:[] for n in POLICIES};parity=[]
    reference_fitter=partial(robust_edge_batch,proposal_engine=proc.width.proposals)
    for clip in [2,3,5]:
        recorded=read(a.base/f'cam2-outer-first-20261120-v4/clip{clip}/observations.json');keys=[k for k in manual if k[0]==clip]
        anchor_index={i:next((j for j in range(i-1,-1,-1) if recorded[j]['source']=='OUTER_FULL'),None) for _,i in keys}
        wanted={i for _,i in keys}|{j for j in anchor_index.values() if j is not None};images={}
        video=a.base/f'cam2-motion-batch-20261118-2110/clip_{clip}/source.mp4'
        with av.open(str(video)) as stream:
            for i,frame in enumerate(stream.decode(video=0)):
                if i in wanted:images[i]=cv2.cvtColor(frame.to_ndarray(format='bgr24'),cv2.COLOR_BGR2GRAY)
        references={i:detect_trough_strip(gray,edge_refiner=reference_fitter,column_sampler=proc.width.columns) for i,gray in images.items()}
        for _,i in keys:
            row=recorded[i];coarse=row['chosen_coarse'];ref=references[i];label=manual[(clip,i)];truth=np.asarray(label['ellipse']['center']);j=anchor_index[i];anchor=None
            if j is not None:
                previous=recorded[j];width=local_trough_width(references[j],previous['center'])
                if width is not None:anchor=dict(t=previous['time_s'],ellipse=deepcopy(previous['fit']['ellipse']),coarse=previous['chosen_coarse']['center'],width=width)
            proc.full.begin_frame(images[i],ref)
            for name,policy in POLICIES.items():
                local=configure(proc,policy);local.previous=deepcopy(anchor);proc.full.begin_frame(images[i],ref)
                fit,detail=local.recover(images[i],row['time_s'],coarse,ref,proc.full.coverage_provider) if coarse and ref['valid'] else (None,dict(reason='no_current_reference_or_coarse'))
                final=fit['center'] if fit else row['center']
                manual_results[name].append(dict(id=label['id'],clip=clip,frame=i,role=label['role'],local_success=fit is not None,local_reason=detail['reason'],local_error_px=float(np.linalg.norm(np.asarray(fit['center'])-truth)) if fit else None,baseline_error_px=float(np.linalg.norm(np.asarray(row['center'])-truth)) if row['center'] else None,counterfactual_error_px=float(np.linalg.norm(np.asarray(final)-truth)) if final else None,center=final,baseline_center=row['center']))
                if name=='baseline':
                    control=OuterLocalRefiner(proc.scale,old_circle,proc.numerics,width_numerics=proc.width);control.previous=deepcopy(anchor)
                    f,d=control.recover(images[i],row['time_s'],coarse,ref,proc.full.coverage_provider) if coarse and ref['valid'] else (None,dict(reason='no_current_reference_or_coarse'))
                    parity.append(dict(id=label['id'],same_reason=d['reason']==detail['reason'],same_center=(f['center'] if f else None)==(fit['center'] if fit else None)))
        print('manual clip',clip,len(keys),flush=True)
    summary={}
    for name in POLICIES:
        r=chronological[name];manual_rows=manual_results[name]
        summary[name]={k:v for k,v in r.items() if k!='rows'}
        summary[name]['manual_frozen_history']=dict(labels=len(manual_rows),local_successes=sum(x['local_success'] for x in manual_rows),new_local_successes=[x for b,x in zip(manual_results['baseline'],manual_rows) if x['local_success'] and not b['local_success']],max_counterfactual_error_increase_px=max((x['counterfactual_error_px']-x['baseline_error_px'] for x in manual_rows if x['baseline_error_px'] is not None and x['counterfactual_error_px'] is not None),default=None),counterfactual_error=stats([x['counterfactual_error_px'] for x in manual_rows if x['counterfactual_error_px'] is not None]))
        write(a.output/f'manual-{name}.json',manual_rows)
    assert all(r['same_reason'] and r['same_center'] for r in parity),'Default kernel changed'
    assert manifests=={str(f):sha(f) for f in source_paths},'Sources changed during sweep'
    write(a.output/'default-native-parity.json',parity);write(a.output/'summary.json',summary)
    print(json.dumps({n:dict(full=s['full_calls'],sources=s['sources'],manual=s['manual_frozen_history']) for n,s in summary.items()},indent=2),flush=True)

if __name__=='__main__':main()
