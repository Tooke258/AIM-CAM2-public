"""Board/PC conditional warm-path replay of automatically acquired pseudo anchors.

Cases are the first four successful continuations per method per source clip.
They do not measure failures, reacquisition, camera, YOLO or trough detection.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import platform
import time
import cv2
import numpy as np
from pseudo_boundary_continuation import PseudoBoundaryContinuation
from ellipse_numerics_native import NativeEllipseNumerics


def stats(v):return dict(n=len(v),p50_ms=float(np.median(v)),p95_ms=float(np.quantile(v,.95)),max_ms=float(np.max(v)),mean_ms=float(np.mean(v)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['cases','envelope','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--repeats',type=int,default=10);p.add_argument('--numerics-library',type=Path);a=p.parse_args();cv2.setNumThreads(1)
    numerics=NativeEllipseNumerics(a.numerics_library) if a.numerics_library else None
    if a.output.exists() or a.repeats<1:raise ValueError('Invalid benchmark output/repeats')
    cases=json.loads(a.cases.read_text());envelope=json.loads(a.envelope.read_text());inputs=[]
    for case in cases:
        tracker=PseudoBoundaryContinuation(case['method'],numerics=numerics);tracker.previous=deepcopy(case['anchor'])
        if case['method']=='profile':
            tracker.profile.previous=deepcopy(case['profile_anchor']);tracker.profile.previous['profiles']=np.asarray(tracker.profile.previous['profiles'],np.float32)
        gray=cv2.imread(str(a.cases.parent/case['image']),cv2.IMREAD_GRAYSCALE)
        inputs.append((case,tracker,gray))
    def infer(item):
        case,tracker,gray=item;start=time.perf_counter_ns();fit,info=tracker.recover(case['time_s'],gray,case['coarse'],case['reference'],envelope);elapsed=(time.perf_counter_ns()-start)/1e6
        return dict(method=case['method'],frame=case['frame'],milliseconds=elapsed,reason=info['reason'],available=fit is not None,center=fit['center'] if fit else None,pc_center_delta_px=float(np.linalg.norm(np.asarray(fit['center'])-case['expected_center'])) if fit else None)
    for item in inputs:infer(item)
    rows=[dict(repeat=i,**infer(item)) for i in range(a.repeats) for item in inputs]
    source_dir=Path(__file__).resolve().parent
    result=dict(platform=platform.platform(),python=platform.python_version(),opencv=cv2.__version__,numpy=np.__version__,opencv_threads=cv2.getNumThreads(),case_sha256=hashlib.sha256(a.cases.read_bytes()).hexdigest(),image_sha256={c['image']:hashlib.sha256((a.cases.parent/c['image']).read_bytes()).hexdigest() for c in cases},algorithm_sha256={name:hashlib.sha256((source_dir/name).read_bytes()).hexdigest() for name in ['benchmark_pseudo_continuation.py','pseudo_boundary_continuation.py','profile_boundary_continuation.py','refine_support_ellipse.py','scale_guided_boundary.py','trough_width_reference.py']},scope=__doc__,warmup_passes=1,repeats=a.repeats,rows=rows,methods={})
    result['native_library_sha256']=hashlib.sha256(a.numerics_library.read_bytes()).hexdigest() if a.numerics_library else None
    result['algorithm_sha256']['ellipse_numerics_native.py']=hashlib.sha256((source_dir/'ellipse_numerics_native.py').read_bytes()).hexdigest()
    for method in ['gradient','profile']:
        subset=[r for r in rows if r['method']==method];result['methods'][method]=dict(timing=stats([r['milliseconds'] for r in subset]),outputs=sum(r['available'] for r in subset),max_pc_center_delta_px=max((r['pc_center_delta_px'] for r in subset if r['available']),default=None))
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result['methods']),flush=True)


if __name__=='__main__':main()
