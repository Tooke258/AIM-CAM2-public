"""Saved-NV21 ABBA parity and timing; no camera, motor or network access."""
import argparse,hashlib,json,math,os,time
from pathlib import Path
from collections import Counter
import cv2
from direct_glint_nv21 import Nv21DirectGlint
from direct_white_glint import DirectGlintConfig
from direct_white_native import NativeDirectWhite
from glint_priority_tracker import GlintPriorityTracker
from nv21_front_native import Nv21Front
from replay_dataset import ReplayDataset,statistics
from roi_geometry import scene_for_roi


def compare(a,b,path='',maximum=None):
    if isinstance(a,dict):
        if not isinstance(b,dict) or a.keys()!=b.keys():raise AssertionError('Keys differ: '+path)
        for k in a:compare(a[k],b[k],path+'.'+k,maximum)
    elif isinstance(a,(list,tuple)):
        if len(a)!=len(b):raise AssertionError('Length differs: '+path)
        for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+f'[{i}]',maximum)
    elif isinstance(a,float):
        if not isinstance(b,(int,float)) or not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-9):
            raise AssertionError(f'Numeric result differs: {path}: {a} != {b}')
        if maximum is not None and abs(a-b)>maximum.get('absolute',0):maximum.update(absolute=abs(a-b),path=path)
    elif a!=b or type(a)!=type(b):raise AssertionError(f'Decision differs: {path}: {a} != {b}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['dataset','front-library','component-library','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--cache-queries',type=Path)
    p.add_argument('--micro-repeats',type=int,default=120)
    p.add_argument('--dll-dir',type=Path,action='append',default=[])
    a=p.parse_args()
    if a.micro_repeats<1:raise ValueError('Positive repeat count required')
    dirs=[os.add_dll_directory(str(x.resolve())) for x in a.dll_dir] if os.name=='nt' else []
    a.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1)
    queries={}
    if a.cache_queries:
        for q in json.loads(a.cache_queries.read_text(encoding='utf-8')):
            queries.setdefault((q['query_frame'],q['query_read_ns']),[]).append(q['snapshot'])
    cfg=DirectGlintConfig(maximum_area=256,minimum_mean_excess=12.,batch_component_filter=True)
    with ReplayDataset(a.dataset) as source,NativeDirectWhite(a.component_library) as native:
        w,h=source.roi[2:];front=Nv21Front(a.front_library,w,h);scene=scene_for_roi(source.roi)
        corridor=[scene[0]-source.roi[0],scene[1]-source.roi[1],scene[2]-source.roi[0],scene[3]-source.roi[1]]
        variants=[('A1',False),('B1',True),('B2',True),('A2',False)]
        for use in [False,True]:
            detector=Nv21DirectGlint(front,white_native=True,component_detector=native if use else None)
            for _ in range(12):detector(source.raw[0],corridor,cfg)
        baseline=None;runs=[];maximum={};micro=[]
        for label,use in variants:
            tracker=GlintPriorityTracker(corridor,detector=Nv21DirectGlint(front,white_native=True,component_detector=native if use else None),detector_config=cfg)
            rows=[];elapsed=[];cpu=[];calls=Counter();used=0
            def lookup(f,p):
                nonlocal used
                key=(f,p);i=calls[key];calls[key]+=1;values=queries.get(key,[])
                if i>=len(values):return dict(status='empty',result=None)
                used+=1;return values[i]
            for sample,raw in source.frames():
                start=time.perf_counter_ns();cpu_start=time.thread_time_ns()
                result=tracker.step(raw,sample['frame_id'],sample['read_return_ns'],async_yolo=lookup if queries else None)
                cpu.append((time.thread_time_ns()-cpu_start)/1e6);elapsed.append((time.perf_counter_ns()-start)/1e6);rows.append(result)
            if baseline is None:baseline=rows
            else:compare(baseline,rows,maximum=maximum)
            runs.append(dict(label=label,backend='cpp' if use else 'python',frames=len(rows),
                current=sum(r['current_observed'] for r in rows),states=dict(Counter(r['state'] for r in rows)),
                stages=dict(Counter(r['stage'] for r in rows)),searches=dict(Counter(s['stage'] for r in rows for s in r['searches'])),
                frozen_cache_queries_used=used,wall_ms=statistics(elapsed),thread_cpu_ms=statistics(cpu),decisions_equal=True))
            with (a.output/(label+'.jsonl')).open('w',encoding='utf-8') as f:
                for result,wall,thread in zip(rows,elapsed,cpu):f.write(json.dumps(dict(result=result,wall_ms=wall,thread_cpu_ms=thread),allow_nan=False)+'\n')
        for name,rect in [('local',[max(0,w//2-48),max(0,h//2-24),min(w,w//2+49),min(h,h//2+25)]),('corridor',corridor)]:
            reference=None
            for label,use in variants:
                detector=Nv21DirectGlint(front,white_native=True,component_detector=native if use else None)
                times=[];results=[]
                for i in range(a.micro_repeats):
                    begin=time.perf_counter_ns();results.append(detector(source.raw[i%source.count],rect,cfg));times.append((time.perf_counter_ns()-begin)/1e6)
                if reference is None:reference=results
                else:compare(reference,results,maximum=maximum)
                micro.append(dict(workload=name,label=label,backend='cpp' if use else 'python',wall_ms=statistics(times),decisions_equal=True))
        source.verify_unchanged()
        value=dict(scope='saved pixels only, no running camera/NPU/USB/motor',input=source.manifest(),runs=runs,micro=micro,
            thresholds_changed=False,default_backend_changed=False,numeric_comparison=dict(relative_tolerance=1e-10,absolute_tolerance=1e-9,maximum_difference=maximum),
            component_library_sha256=hashlib.sha256(a.component_library.read_bytes()).hexdigest(),
            front_library_sha256=hashlib.sha256(a.front_library.read_bytes()).hexdigest(),native_opencv=native.opencv_version,
            python_opencv=cv2.__version__,cache_queries_sha256=hashlib.sha256(a.cache_queries.read_bytes()).hexdigest() if a.cache_queries else None)
        (a.output/'summary.json').write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        print(json.dumps(dict(runs=runs,micro=micro,numeric_comparison=value['numeric_comparison'])),flush=True)


if __name__=='__main__':main()
