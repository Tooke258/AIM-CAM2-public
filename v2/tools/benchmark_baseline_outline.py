"""Frozen scale-guided outer-contour baseline; cached coarse/reference, no pseudo.

Preloaded images exclude decode and conversion. This measures native baseline
circle-first multi-seed search, including its ellipse fallback and gates. NPU,
camera, reference extraction, angle output and display are outside this timer.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import cv2
import numpy as np
from tracking_cpu_native import NativeTrackingFrame


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(v):return dict(n=len(v),p50_ms=float(np.median(v)),p95_ms=float(np.quantile(v,.95)),mean_ms=float(np.mean(v)),max_ms=float(np.max(v))) if v else dict(n=0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['bundle','images','library','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--dll-dir',type=Path,action='append',default=[]);p.add_argument('--repeats',type=int,default=3)
    a=p.parse_args();cv2.setNumThreads(1)
    if a.output.exists() or a.repeats<1:raise ValueError('Invalid benchmark output or repeat count')
    cases=json.loads((a.bundle/'cases.json').read_text());model=json.loads((a.bundle/'scale-model.json').read_text())
    native=NativeTrackingFrame(a.library,a.dll_dir);inputs=[]
    for c in cases:
        path=a.images/c['image']
        if sha(path)!=c['image_sha256']:raise ValueError('Input image changed')
        inputs.append((c,cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2GRAY)))
    def infer(item):
        c,gray=item;start=time.perf_counter_ns();fit,info=native(gray,c['coarse']['center'],c['reference'],model,circle_gradient='absolute',seed_policy='coarse')
        elapsed=(time.perf_counter_ns()-start)/1e6
        return dict(id=c['id'],available=fit is not None,center=fit['center'] if fit else None,family=fit['geometry_family'] if fit else None,reason=info['reason'],milliseconds=elapsed,circle_attempts=info.get('native_circle_attempts'),ellipse_attempts=info.get('native_ellipse_attempts'))
    for item in inputs:infer(item)
    rows=[]
    for i in range(a.repeats):
        rows.extend(dict(repeat=i,**infer(item)) for item in inputs);print('pass',i+1,flush=True)
    report=dict(scope=__doc__,platform=platform.platform(),python=platform.python_version(),python_opencv=cv2.__version__,native_opencv=native.opencv_version,numpy=np.__version__,case_sha256=sha(a.bundle/'cases.json'),model_sha256=sha(a.bundle/'scale-model.json'),library_sha256=sha(a.library),warmup_passes=1,repeats=a.repeats,rows=rows,all=stats([r['milliseconds'] for r in rows]),successful=stats([r['milliseconds'] for r in rows if r['available']]),circle_success=stats([r['milliseconds'] for r in rows if r['family']=='circle']),ellipse_success=stats([r['milliseconds'] for r in rows if r['family']=='ellipse']),rejected=stats([r['milliseconds'] for r in rows if not r['available']]))
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['rows','scope']}),flush=True)


if __name__=='__main__':main()
