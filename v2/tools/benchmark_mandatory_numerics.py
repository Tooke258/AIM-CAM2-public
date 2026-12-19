"""Paired preloaded-image CPU benchmark; excludes camera, NPU, I/O and gray conversion.

Reference extraction uses the same OpenCV mask in both paths. Local cases are
the first four successful v4 cases, not a representative whole-stream sample.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from copy import deepcopy
from functools import partial
import hashlib
import json
from pathlib import Path
import platform
import time
import cv2
import numpy as np
from mandatory_numerics_native import NativeMandatoryNumerics
from trough_strip_reference import detect_trough_strip
from trough_reference_batch import robust_edge_batch
from outer_first_tracking import OuterLocalRefiner,FullOuterSearch
from tracking_cpu_native import NativeTrackingCircle


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(v):return dict(n=len(v),mean_ms=float(np.mean(v)),p50_ms=float(np.median(v)),p95_ms=float(np.quantile(v,.95)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['reference-bundle','local-bundle','circle-library','mandatory-library','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--dll-dir',type=Path,action='append',default=[]);p.add_argument('--repeats',type=int,default=5)
    a=p.parse_args();cv2.setNumThreads(1)
    if a.output.exists() or a.repeats<1:raise ValueError('Invalid output/repeats')
    native=NativeMandatoryNumerics(a.mandatory_library);circle=NativeTrackingCircle(a.circle_library,a.dll_dir)
    refmeta=read(a.reference_bundle/'benchmark.json')
    references=[(s,cv2.cvtColor(cv2.imread(str(a.reference_bundle/s['image'])),cv2.COLOR_BGR2GRAY)) for s in refmeta['samples']]
    scale=read(a.local_bundle/'scale.json');coverage=read(a.local_bundle/'coverage.json')
    cases=[(c,cv2.imread(str(a.local_bundle/c['image']),0)) for c in read(a.local_bundle/'cases.json') if c['source']=='OUTER_LOCAL']
    fitter=partial(robust_edge_batch,proposal_engine=native.proposals)
    def reference(gray,enabled):
        return detect_trough_strip(gray,edge_refiner=fitter if enabled else robust_edge_batch,column_sampler=native.columns if enabled else None)
    def local(c,gray,enabled):
        refiner=OuterLocalRefiner(scale,circle_refiner=circle,width_numerics=native if enabled else None)
        refiner.previous=deepcopy(c['state_before']['outer']);full=FullOuterSearch(scale,coverage,circle);full.begin_frame(gray,c['reference'])
        start=time.perf_counter_ns();fit,detail=refiner.recover(gray,c['time_s'],c['coarse'],c['reference'],full.coverage_provider)
        elapsed=(time.perf_counter_ns()-start)/1e6
        return fit,detail,elapsed
    reference_rows=[];local_rows=[];max_delta=0.
    for repeat in range(-1,a.repeats):
        order=[False,True] if repeat%2==0 else [True,False]
        for sample,gray in references:
            values={};times={}
            for enabled in order:
                start=time.perf_counter_ns();values[enabled]=reference(gray,enabled);times[enabled]=(time.perf_counter_ns()-start)/1e6
            if values[False]!=values[True]:raise AssertionError('Reference output changed: '+sample['id'])
            if repeat>=0:reference_rows.append(dict(id=sample['id'],repeat=repeat,baseline_ms=times[False],native_ms=times[True]))
        for c,gray in cases:
            values={enabled:local(c,gray,enabled) for enabled in order}
            b,bd,bt=values[False];n,nd,nt=values[True]
            if b is None or n is None or bd['reason']!=nd['reason']:raise AssertionError('Local acceptance changed')
            delta=float(np.linalg.norm(np.asarray(n['center'])-b['center']));max_delta=max(max_delta,delta)
            if delta>1e-9:raise AssertionError('Local center changed')
            if repeat>=0:local_rows.append(dict(frame=c['frame'],repeat=repeat,baseline_ms=bt,native_ms=nt,center_delta_px=delta))
    report=dict(scope=__doc__,platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,python_opencv=cv2.__version__,native_opencv=circle.opencv_version,repeats=a.repeats,reference_outputs_exact=True,local_max_center_delta_px=max_delta,reference_rows=reference_rows,local_rows=local_rows,reference={},local={},libraries={str(p):sha(p) for p in [a.circle_library,a.mandatory_library]},input_sha256={str(p):sha(p) for p in [a.reference_bundle/'benchmark.json',a.local_bundle/'cases.json',a.local_bundle/'scale.json',a.local_bundle/'coverage.json']},source_sha256={n:sha(Path(__file__).parent/n) for n in ['benchmark_mandatory_numerics.py','mandatory_numerics_native.py','trough_reference_batch.py','trough_strip_reference.py','trough_width_reference.py','outer_first_tracking.py','scale_guided_boundary.py']})
    for name,rows in [('reference',reference_rows),('local',local_rows)]:
        report[name]={k:stats([r[k+'_ms'] for r in rows]) for k in ['baseline','native']}
        report[name]['p50_speedup']=report[name]['baseline']['p50_ms']/report[name]['native']['p50_ms']
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({k:report[k] for k in ['reference','local','reference_outputs_exact','local_max_center_delta_px']}),flush=True)


if __name__=='__main__':main()
