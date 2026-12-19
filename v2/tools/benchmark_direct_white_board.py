"""Saved-frame ARM ABBA benchmark. No camera, SDK, NPU or motor imports.

Source timestamps and frozen cache snapshots are retained. Optional pacing
recreates read-return intervals, not exposure or live inference scheduling.
Only this benchmark process's affinity/priority are changed and restored.
"""
import argparse,hashlib,json,os,time,gc
from dataclasses import replace
from pathlib import Path
from collections import Counter
import cv2,numpy as np
from direct_glint_nv21 import Nv21DirectGlint
from direct_white_glint import DirectGlintConfig
from glint_priority_tracker import GlintPriorityTracker
from nv21_front_native import Nv21Front


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def stats(values):
    a=np.asarray(values,float)
    return dict(n=len(a),mean=float(a.mean()),p50=float(np.median(a)),p95=float(np.percentile(a,95)),maximum=float(a.max())) if len(a) else None

def system():
    paths=['/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq','/sys/devices/system/cpu/cpu1/cpufreq/scaling_cur_freq','/sys/class/thermal/thermal_zone0/temp']
    return {p:Path(p).read_text().strip() for p in paths if Path(p).exists()}

def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--queries',type=Path,required=True)
    p.add_argument('--library',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--expected-raw-sha256',required=True);p.add_argument('--expected-index-sha256',required=True)
    p.add_argument('--micro-repeats',type=int,default=100);p.add_argument('--pace',action='store_true')
    p.add_argument('--compare-batch-filter',action='store_true',help='Compare white-native scalar/batched component gates instead of BGR/white')
    p.add_argument('--micro-only',action='store_true',help='Only verify and time matched fixed rectangles; skip tracking sequence')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    if not 1<=a.micro_repeats<=1000:raise ValueError('Bounded microbenchmark required')
    rawfile=a.source/'preview.raw';indexfile=a.source/'preview-samples.jsonl'
    if sha(rawfile)!=a.expected_raw_sha256 or sha(indexfile)!=a.expected_index_sha256:raise ValueError('Saved source hash mismatch')
    samples=[json.loads(s) for s in indexfile.read_text().splitlines() if s.strip()]
    if len(samples)!=433 or rawfile.stat().st_size!=433*390*1920:raise ValueError('Expected frozen 433-frame NV21 source')
    for i,s in enumerate(samples):
        if s['frame']!=i or s['preview_index']!=i or (i and s['source_ns']<=samples[i-1]['source_ns']):raise ValueError('Invalid saved time/index')
    queries={}
    for q in json.loads(a.queries.read_text()):
        if not 0<=q['query_frame']<433 or samples[q['query_frame']]['source_ns']!=q['query_read_ns']:raise ValueError('Query/source mismatch')
        queries.setdefault((q['query_frame'],q['query_read_ns']),[]).append(q['snapshot'])
    original_affinity=os.sched_getaffinity(0);original_nice=os.getpriority(os.PRIO_PROCESS,0)
    raw=np.memmap(rawfile,np.uint8,mode='r',shape=(433,390,1920));runs=[];baseline=None;micro=[]
    try:
        os.sched_setaffinity(0,{1});os.setpriority(os.PRIO_PROCESS,0,-10);cv2.setNumThreads(1)
        front=Nv21Front(a.library,1920,260);corridor=[59,20,1905,250];cfg=DirectGlintConfig(maximum_area=256,minimum_mean_excess=12.)
        variants=[('a1',False),('b1',True),('b2',True),('a2',False)]
        for label,variant in ([] if a.micro_only else variants):
            white=True if a.compare_batch_filter else variant
            batch=variant if a.compare_batch_filter else False
            active_config=replace(cfg,batch_component_filter=batch)
            tracker=GlintPriorityTracker(corridor,detector=Nv21DirectGlint(front,white_native=white),detector_config=active_config)
            for s,pixels in zip(samples[:8],raw[:8]):tracker.step(pixels,s['frame'],s['source_ns'])
            gc.collect();rows=[];calls=Counter();used=0;sys_before=system();epoch=time.monotonic_ns();source0=samples[8]['source_ns']
            def lookup(f,p):
                nonlocal used
                key=(f,p);i=calls[key];calls[key]+=1;items=queries.get(key,[])
                if i>=len(items):return dict(status='empty',result=None)
                used+=1;return items[i]
            for s,pixels in zip(samples[8:],raw[8:]):
                due=epoch+s['source_ns']-source0
                if a.pace:
                    remaining=(due-time.monotonic_ns())/1e9
                    if remaining>0:time.sleep(remaining)
                start=time.monotonic_ns();r=tracker.step(pixels,s['frame'],s['source_ns'],async_yolo=lookup);done=time.monotonic_ns()
                rows.append(dict(evidence=r,processing_ms=(done-start)/1e6,dispatch_lateness_ms=max(0.,(start-due)/1e6) if a.pace else None))
            decisions=[r['evidence'] for r in rows]
            if baseline is None:baseline=decisions
            if decisions!=baseline:raise AssertionError('Full result mismatch in '+label)
            write(a.output/(label+'.json'),rows)
            summary=dict(label=label,white_native=white,frames=len(rows),current=sum(r['evidence']['current_observed'] for r in rows),
                batch_component_filter=batch,
                batch_component_min_count=active_config.batch_component_min_count,
                stages=dict(Counter(r['evidence']['stage'] for r in rows)),searches=dict(Counter(v['stage'] for r in rows for v in r['evidence']['searches'])),
                processing_ms=stats([r['processing_ms'] for r in rows]),per_stage_ms={k:stats([r['processing_ms'] for r in rows if r['evidence']['stage']==k]) for k in sorted({r['evidence']['stage'] for r in rows})},
                late_dispatch_ms=stats([r['dispatch_lateness_ms'] for r in rows]) if a.pace else None,
                over_33ms=sum(r['processing_ms']>1000/30 for r in rows),cached_queries_used=used,all_decisions_equal=True,
                system_before=sys_before,system_after=system())
            runs.append(summary);write(a.output/'progress.json',runs);print(json.dumps(summary),flush=True)
        for workload,rect in [('local',[900,100,997,149]),('corridor',corridor)]:
            reference_results=None
            for label,variant in variants:
                white=True if a.compare_batch_filter else variant
                active_config=replace(cfg,batch_component_filter=variant if a.compare_batch_filter else False)
                detector=Nv21DirectGlint(front,white_native=white);times=[];conversions=[];results=[]
                for i in range(a.micro_repeats):
                    start=time.monotonic_ns();r=detector(raw[i%433],rect,active_config);done=time.monotonic_ns()
                    times.append((done-start)/1e6);conversions.append(detector.last_conversion_ms)
                    results.append(r)
                if reference_results is None:reference_results=results
                if results!=reference_results:raise AssertionError('Fixed-rectangle candidates differ: '+workload+'/'+label)
                micro.append(dict(workload=workload,label=label,total_ms=stats(times),conversion_ms=stats(conversions),all_results_equal=True))
        if sha(rawfile)!=a.expected_raw_sha256 or sha(indexfile)!=a.expected_index_sha256:raise ValueError('Source modified')
        result=dict(completed=True,runs=runs,micro=micro,library_sha256=sha(a.library),queries_sha256=sha(a.queries),
            raw_sha256=a.expected_raw_sha256,index_sha256=a.expected_index_sha256,warmup_frames=0 if a.micro_only else 8,formal_frames=0 if a.micro_only else 425,pace=a.pace,
            measurement='saved NV21 available to tracker return; not camera.read to result',cpu=1,nice=-10,opencv_threads=1,
            camera_opened=False,motor_accessed=False,npu_started=False,installed_app_modified=False,exact_result_comparison=True)
        result['comparison']='scalar_vs_batch_component_filter' if a.compare_batch_filter else 'bgr_vs_white_native'
        write(a.output/'summary.json',result)
    finally:
        raw._mmap.close();os.sched_setaffinity(0,original_affinity);os.setpriority(os.PRIO_PROCESS,0,original_nice)
        write(a.output/'restoration.json',dict(affinity=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),only_benchmark_process_changed=True))

if __name__=='__main__':main()
