"""PC-only exact-output ABBA replay. Never imports device SDK or trains a model."""
import argparse,json,time,hashlib
from pathlib import Path
from collections import Counter
import cv2,numpy as np
from direct_glint_nv21 import Nv21DirectGlint
from direct_white_glint import DirectGlintConfig
from glint_priority_tracker import GlintPriorityTracker
from nv21_front_native import Nv21Front
from replay_dataset import ReplayDataset,statistics

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--library',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cache-queries',type=Path,help='Optional frozen NPU snapshots as queried in a prior trial; no inference')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1)
    with ReplayDataset(a.dataset) as source:
        w,h=source.roi[2:];front=Nv21Front(a.library,w,h)
        from roi_geometry import scene_for_roi
        s=scene_for_roi(source.roi);corridor=[s[0]-source.roi[0],s[1]-source.roi[1],s[2]-source.roi[0],s[3]-source.roi[1]]
        baseline=None;summary=[];micro=[];cfg=DirectGlintConfig(maximum_area=256,minimum_mean_excess=12.)
        queries={}
        if a.cache_queries:
            for q in json.loads(a.cache_queries.read_text(encoding='utf-8')):
                queries.setdefault((q['query_frame'],q['query_read_ns']),[]).append(q['snapshot'])
        # Warm both code paths with actual saved pixels, no fabricated observations.
        first=source.raw[0]
        for white in [False,True]:
            detector=Nv21DirectGlint(front,white_native=white)
            for _ in range(12):detector(first,corridor,cfg)
        for label,white in [('a1',False),('b1',True),('b2',True),('a2',False)]:
            detector=Nv21DirectGlint(front,white_native=white);tracker=GlintPriorityTracker(corridor,detector=detector)
            rows=[];times=[];searches=Counter();calls=Counter();cached_used=0
            def lookup(f,p):
                nonlocal cached_used
                key=(f,p);index=calls[key];calls[key]+=1
                values=queries.get(key,[])
                if index>=len(values):return dict(status='empty',result=None)
                cached_used+=1;return values[index]
            for sample,raw in source.frames():
                start=time.perf_counter_ns();r=tracker.step(raw,sample['frame_id'],sample['read_return_ns'],async_yolo=lookup if a.cache_queries else None);done=time.perf_counter_ns()
                elapsed=(done-start)/1e6;times.append(elapsed)
                for scan in r['searches']:searches[scan['stage']]+=1
                rows.append(dict(r,processing_pc_ms=elapsed))
            decision=[{k:v for k,v in row.items() if k!='processing_pc_ms'} for row in rows]
            if baseline is None:baseline=decision
            if decision!=baseline:raise AssertionError('Tracking outputs differ in '+label)
            (a.output/(label+'.jsonl')).write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows),encoding='utf-8')
            summary.append(dict(label=label,white_native=white,frames=len(rows),current=sum(r['current_observed'] for r in rows),
                states=dict(Counter(r['state'] for r in rows)),searches=dict(searches),processing_pc_ms=statistics(times),all_decisions_equal=True,cached_queries_used=cached_used))
        # Exact same frame/rectangle per A/B; local and full recovery workloads.
        for name,rect in [('local',[max(0,w//2-48),max(0,h//2-24),min(w,w//2+49),min(h,h//2+25)]),('corridor',corridor)]:
            for label,white in [('a1',False),('b1',True),('b2',True),('a2',False)]:
                detector=Nv21DirectGlint(front,white_native=white);times=[]
                for index in range(400):
                    raw=source.raw[index%source.count];start=time.perf_counter_ns();detector(raw,rect,cfg);times.append((time.perf_counter_ns()-start)/1e6)
                micro.append(dict(workload=name,label=label,ms=statistics(times)))
        source.verify_unchanged()
        value=dict(input=source.manifest(),library_sha256=hashlib.sha256(a.library.read_bytes()).hexdigest(),
            runs=summary,micro=micro,scope='PC saved-ROI only; optional frozen cache snapshots, no running inference/camera/USB/motor',
            cache_queries_sha256=hashlib.sha256(a.cache_queries.read_bytes()).hexdigest() if a.cache_queries else None,
            real_device_speedup_verified=False,thresholds_changed=False,training_started=False)
        (a.output/'summary.json').write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(dict(runs=summary,micro=micro),ensure_ascii=False))

if __name__=='__main__':main()
