"""Board one-step profile audit from the SAME frozen automatic initial states.

Manual centers are deliberately absent from inference inputs. Labels are scored
later on PC. This is a conditional saved-case test, not board online history.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time
import cv2
from benchmark_local_pipeline import Processor,read,sha
from tracking_cpu_native import SAMPLING_PROFILES
from outer_first_tracking import OUTER_POLICIES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['bundle','output','circle-library','numerics-library','mandatory-library']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--circle-profile',choices=list(SAMPLING_PROFILES),default='baseline');p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--outer-policy',choices=OUTER_POLICIES,default='baseline')
    p.add_argument('--yolo-fallback',action='store_true')
    p.add_argument('--dll-dir',type=Path,action='append',default=[]);a=p.parse_args()
    if a.output.exists() or a.repeats<1:raise ValueError('Invalid output/repeats')
    a.parallel_circle_batches=True;a.parallel_ellipse_batches=False;a.search_budget='baseline'
    fixture=read(a.bundle/'fixture.json');cases=read(a.bundle/'manual-cases.json');proc=Processor(a,fixture)
    if sha(a.bundle/'manual-cases.json')!=fixture['manual_cases_sha256']:raise ValueError('Manual case manifest changed')
    if any(sha(a.bundle/n)!=h for n,h in fixture['manual_image_sha256'].items()):raise ValueError('Manual case image changed')
    inputs=[(c,cv2.imread(str(a.bundle/c['image']),cv2.IMREAD_GRAYSCALE)) for c in cases]
    if len(inputs)!=30 or any(g is None for c,g in inputs):raise ValueError('Incomplete saved cases')
    def infer(item):
        c,gray=item;proc.reset();cv2.setRNGSeed(0)
        proc.tracker.local.previous=deepcopy(c['state_before']['outer']);proc.pseudo.local.previous=deepcopy(c['state_before']['pseudo']);proc.tracker.was_pseudo=c['state_before']['was_pseudo']
        proc.full.begin_frame(gray,c['reference']);proc.circle.frame_id=c['frame']
        start=time.perf_counter_ns();r=proc.tracker.step(gray,c['time_s'],c['coarse'],c['reference'],proc.full.coverage_provider)
        return dict(id=c['id'],clip=c['clip'],frame=c['frame'],source=r['source'],center=r['center'],milliseconds=(time.perf_counter_ns()-start)/1e6,reasons={k:v['reason'] for k,v in r['attempts'].items()},measurement_valid=False,angle_valid=False)
    try:
        infer(inputs[0]);rows=[]
        for repeat in range(a.repeats):rows.extend(dict(repeat=repeat,**infer(item)) for item in inputs)
        for i in range(30):
            for j in range(1,a.repeats):
                x,y=rows[i],rows[i+j*30]
                if any(x[k]!=y[k] for k in ['id','source','center','reasons']):raise AssertionError('Saved-case repetition changed '+x['id'])
        result=dict(scope=__doc__,circle_profile=a.circle_profile,outer_policy=a.outer_policy,yolo_center_fallback=a.yolo_fallback,manual_cases_sha256=sha(a.bundle/'manual-cases.json'),image_sha256={c['image']:sha(a.bundle/c['image']) for c in cases},native_library_sha256=sha(a.circle_library),opencv=cv2.__version__,repeats=a.repeats,rows=rows)
        a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(profile=a.circle_profile,records=len(rows),outputs=sum(r['center'] is not None for r in rows),repeats_identical=True)),flush=True)
    finally:proc.close()

if __name__=='__main__':main()
