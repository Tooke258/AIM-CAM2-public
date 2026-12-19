"""Preloaded CPU reference benchmark, original gray versus painted ROI color.

Excludes camera, full-buffer copy, NPU, file I/O and display. Includes six local
NV21->BGR/HSV conversions in color-NV21 time. Different marker inputs mean this
is a controlled synthetic-method comparison, not proof that color alone speeds up.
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
from color_anchor_reference import LocalAnchorReference
from color_anchor_continuation import ColorAnchorContinuation
from trough_strip_reference import detect_trough_strip
from trough_reference_batch import robust_edge_batch
from mandatory_numerics_native import NativeMandatoryNumerics


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(v):return dict(n=len(v),mean_ms=float(np.mean(v)),p50_ms=float(np.median(v)),p95_ms=float(np.quantile(v,.95)),max_ms=float(np.max(v)))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--mandatory-library',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--repeats',type=int,default=3);a=p.parse_args();cv2.setNumThreads(1)
    if a.output.exists():p.error('Output already exists')
    detector=LocalAnchorReference(read(a.bundle/'model.json'));native=NativeMandatoryNumerics(a.mandatory_library);fitter=partial(robust_edge_batch,proposal_engine=native.proposals)
    inputs=[];definitions=read(a.bundle/'samples.json')
    for s in definitions:
        image=cv2.imread(str(a.bundle/s['image']));gray=cv2.imread(str(a.bundle/s['control']),0);raw=np.fromfile(a.bundle/s['nv21'],np.uint8)
        n=1920*1080
        if len(raw)!=n*3//2:raise ValueError('Invalid NV21 fixture')
        inputs.append((s,image,gray,raw[:n].reshape(1080,1920),raw[n:].reshape(540,960,2)))
    rows=[]
    for repeat in range(-1,a.repeats):
        for s,image,gray,y,vu in inputs:
            adaptive=ColorAnchorContinuation(detector.model);adaptive.previous=deepcopy(s['adaptive_state_before'])
            calls=dict(full_gray=lambda:detect_trough_strip(gray,edge_refiner=fitter,column_sampler=native.columns),local_gray=lambda:detector.infer_gray(gray),local_color_rgb=lambda:detector.infer_color(image),local_color_nv21=lambda:detector.infer_nv21(y,vu),adaptive_color_nv21=lambda:adaptive.infer_nv21(y,vu))
            order=list(calls) if repeat%2==0 else list(reversed(calls))
            for name in order:
                before=time.perf_counter_ns();value=calls[name]();ms=(time.perf_counter_ns()-before)/1e6
                if repeat>=0:rows.append(dict(id=s['id'],repeat=repeat,path=name,milliseconds=ms,valid=value['valid'],reason=value['reason'],local_path=value.get('local_path'),expected_nv21_valid=s['adaptive_expected_valid'] if name=='adaptive_color_nv21' else s['expected_valid'],expected_nv21_reason=s['adaptive_expected_reason'] if name=='adaptive_color_nv21' else s['expected_reason']))
    report=dict(scope=__doc__,platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__,warmup_passes=1,repeats=a.repeats,rows=rows,paths={},model_sha256=sha(a.bundle/'model.json'),samples_sha256=sha(a.bundle/'samples.json'),library_sha256=sha(a.mandatory_library),source_sha256={n:sha(Path(__file__).parent/n) for n in ['benchmark_color_anchor_reference.py','color_anchor_reference.py','color_anchor_continuation.py','trough_strip_reference.py','trough_reference_batch.py','mandatory_numerics_native.py']})
    for name in calls:
        selected=[r for r in rows if r['path']==name];successful=[r for r in selected if r['valid']]
        report['paths'][name]=dict(timing=stats([r['milliseconds'] for r in selected]),valid_calls=len(successful),successful_timing=stats([r['milliseconds'] for r in successful]) if successful else None,accept_reject_differences_from_pc=sum(r['valid']!=r['expected_nv21_valid'] or r['reason']!=r['expected_nv21_reason'] for r in selected) if name in ['local_color_nv21','adaptive_color_nv21'] else None)
    common=[s['id'] for s in definitions if all(r['valid'] for r in rows if r['id']==s['id'])]
    report['matched_success_case_ids']=common
    report['matched_success_timing']={name:stats([r['milliseconds'] for r in rows if r['path']==name and r['id'] in common]) for name in calls} if common else {}
    report['adaptive_states']={state:stats([r['milliseconds'] for r in rows if r['path']=='adaptive_color_nv21' and r['local_path']==state]) for state in ['local','reacquire','missing'] if any(r['path']=='adaptive_color_nv21' and r['local_path']==state for r in rows)}
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(paths=report['paths'],matched_success_timing=report['matched_success_timing'],matched_success_case_ids=common)),flush=True)


if __name__=='__main__':main()
