"""Saved-frame CPU-only ABBA comparison. No camera, display or NPU claims."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from collections import Counter
from pathlib import Path
import json
import time
import cv2
import numpy as np
from benchmark_local_pipeline import Processor,read,stats,sha
from outer_first_tracking import LocalGatePolicy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['bundle','output','circle-library','numerics-library','mandatory-library']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--dll-dir',type=Path,action='append',default=[]);a=p.parse_args()
    fixture=read(a.bundle/'fixture.json');payloads=[np.fromfile(a.bundle/s['payload'],np.uint8) for s in fixture['samples']]
    for data,s in zip(payloads,fixture['samples']):
        import hashlib
        if hashlib.sha256(data.tobytes()).hexdigest()!=s['payload_sha256']:raise ValueError('Payload changed')
    proc=Processor(a,fixture);proc.warm(payloads[0],fixture['samples'][0]);runs=[]
    for quorum in [3,2,2,3]:
        proc.reset();cv2.setRNGSeed(0);proc.tracker.local.gates=LocalGatePolicy(minimum_seed_successes=quorum);rows=[];start=time.perf_counter();cpu=time.process_time()
        for data,sample in zip(payloads,fixture['samples']):
            tick=time.perf_counter();gray,ref=proc.reference_step(data);middle=time.perf_counter();r=proc.fine_step(gray,ref,sample);end=time.perf_counter()
            r.update(reference_ms=(middle-tick)*1000,cpu_total_ms=(end-tick)*1000);rows.append(r)
        wall=time.perf_counter()-start;run=dict(quorum=quorum,wall_s=wall,cpu_s=time.process_time()-cpu,sources=dict(Counter(r['source'] for r in rows)),full_calls=sum('full' in r['attempt_reasons'] for r in rows),total_ms=stats([r['cpu_total_ms'] for r in rows]),rows=rows);runs.append(run)
        a.output.with_suffix('.partial.json').write_text(json.dumps(runs,indent=2,allow_nan=False)+'\n')
        print(json.dumps({k:v for k,v in run.items() if k!='rows'}),flush=True)
    repeat=[]
    for x,y in [(runs[0],runs[3]),(runs[1],runs[2])]:
        mismatches=[];deltas=[]
        for arow,brow in zip(x['rows'],y['rows']):
            if any(arow[k]!=brow[k] for k in ['frame_id','source','attempt_reasons']) or (arow['center'] is None)!=(brow['center'] is None):mismatches.append(arow['frame_id'])
            if arow['center'] is not None and brow['center'] is not None:deltas.append(float(np.linalg.norm(np.asarray(arow['center'])-brow['center'])))
        repeat.append(dict(quorum=x['quorum'],state_mismatches=mismatches,center_delta_px=stats(deltas),passed=not mismatches and max(deltas,default=0)<=1e-6))
    result=dict(scope=__doc__,fixture_sha256=sha(a.bundle/'fixture.json'),opencv_rng_seed=0,sources={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('outer_first_tracking.py'),Path(__file__).with_name('benchmark_local_pipeline.py')]},runs=runs,repetition=repeat,flags_qualified=False)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
