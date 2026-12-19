"""Saved-case staged CPU replay; no camera, NPU, grayscale/reference extraction.

Each case restores causal pre-frame state. Cases are the first four outputs per
path, so these are conditional path timings, not representative online FPS.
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
from outer_first_tracking import OuterFirstTracker,OuterLocalRefiner,PseudoMappedFallback,FullOuterSearch
from tracking_cpu_native import NativeTrackingCircle
from ellipse_numerics_native import NativeEllipseNumerics
from mandatory_numerics_native import NativeMandatoryNumerics
from paired_boundary_calibration import PairGeometry


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(v):return dict(n=len(v),p50_ms=float(np.median(v)),p95_ms=float(np.quantile(v,.95)),mean_ms=float(np.mean(v)),max_ms=float(np.max(v))) if v else dict(n=0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['bundle','circle-library','numerics-library','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--mandatory-library',type=Path)
    p.add_argument('--dll-dir',type=Path,action='append',default=[]);p.add_argument('--repeats',type=int,default=3);a=p.parse_args();cv2.setNumThreads(1)
    if a.output.exists() or a.repeats<1:raise ValueError('Invalid output/repeats')
    cases=read(a.bundle/'cases.json');scale=read(a.bundle/'scale.json');coverage=read(a.bundle/'coverage.json');envelope=read(a.bundle/'envelope.json');mapping=read(a.bundle/'mapping.json');geometry=PairGeometry(read(a.bundle/'camera.json'))
    if mapping['camera_model_fingerprint']!=geometry.fingerprint:raise ValueError('Mapping mismatch')
    circle=NativeTrackingCircle(a.circle_library,a.dll_dir);numerics=NativeEllipseNumerics(a.numerics_library)
    mandatory=NativeMandatoryNumerics(a.mandatory_library) if a.mandatory_library else None
    inputs=[(c,cv2.imread(str(a.bundle/c['image']),cv2.IMREAD_GRAYSCALE)) for c in cases]
    def infer(item):
        c,gray=item;full=FullOuterSearch(scale,coverage,circle,numerics);pseudo=PseudoMappedFallback(envelope,mapping,geometry,numerics)
        tracker=OuterFirstTracker(OuterLocalRefiner(scale,circle,numerics,width_numerics=mandatory),full,pseudo,full.recover)
        tracker.local.previous=deepcopy(c['state_before']['outer']);pseudo.local.previous=deepcopy(c['state_before']['pseudo']);tracker.was_pseudo=c['state_before']['was_pseudo'];full.begin_frame(gray,c['reference'])
        start=time.perf_counter_ns();row=tracker.step(gray,c['time_s'],c['coarse'],c['reference'],full.coverage_provider);elapsed=(time.perf_counter_ns()-start)/1e6
        return dict(frame=c['frame'],expected_source=c['source'],source=row['source'],milliseconds=elapsed,times_ms=row['times_ms'],center=row['center'],pc_center_delta_px=float(np.linalg.norm(np.asarray(row['center'])-c['expected_center'])) if row['center'] is not None else None,pseudo_called='pseudo' in row['attempts'],full_called='full' in row['attempts'])
    for item in inputs:infer(item)
    rows=[]
    for repeat in range(a.repeats):
        rows.extend(dict(repeat=repeat,**infer(item)) for item in inputs);print('pass',repeat+1,flush=True)
    sources=['benchmark_outer_first.py','outer_first_tracking.py','boundary_continuation.py','refine_support_circle.py','refine_support_ellipse.py','scale_guided_boundary.py','pseudo_boundary_detector.py','pseudo_boundary_continuation.py','tracking_cpu_native.py','ellipse_numerics_native.py','mandatory_numerics_native.py']
    root=Path(__file__).resolve().parent
    report=dict(scope=__doc__,platform=platform.platform(),python=platform.python_version(),python_opencv=cv2.__version__,native_opencv=circle.opencv_version,numpy=np.__version__,warmup_passes=1,repeats=a.repeats,case_sha256=sha(a.bundle/'cases.json'),image_sha256={c['image']:sha(a.bundle/c['image']) for c in cases},algorithm_sha256={n:sha(root/n) for n in sources},model_sha256={n:sha(a.bundle/(n+'.json')) for n in ['scale','coverage','envelope','mapping','camera']},circle_library_sha256=sha(a.circle_library),numerics_library_sha256=sha(a.numerics_library),rows=rows,paths={})
    report['mandatory_library_sha256']=sha(a.mandatory_library) if mandatory else None
    for source in sorted(set(c['source'] for c in cases)):
        selected=[r for r in rows if r['expected_source']==source]
        report['paths'][source]=dict(timing=stats([r['milliseconds'] for r in selected]),source_changes=sum(r['source']!=source for r in selected),pseudo_calls=sum(r['pseudo_called'] for r in selected),full_calls=sum(r['full_called'] for r in selected),max_pc_center_delta_px=max((r['pc_center_delta_px'] for r in selected if r['pc_center_delta_px'] is not None),default=None))
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(report['paths']),flush=True)


if __name__=='__main__':main()
