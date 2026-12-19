"""Bounded saved-pixel cProfile diagnostic; no camera, NPU or motor imports."""
from pathlib import Path
import argparse,cProfile,pstats,os,json,time
import numpy as np,cv2
from direct_white_glint import DirectGlintConfig
from direct_glint_nv21 import Nv21DirectGlint
from nv21_front_native import Nv21Front
from benchmark_direct_white_board import sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True);p.add_argument('--library',type=Path,required=True)
    p.add_argument('--expected-sha256',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if sha(a.raw)!=a.expected_sha256:raise ValueError('Saved input changed')
    raw=np.memmap(a.raw,np.uint8,mode='r',shape=(433,390,1920));affinity=os.sched_getaffinity(0);nice=os.getpriority(os.PRIO_PROCESS,0)
    cases=[];ids=[8,50,100,200,280,286,328,330,333,356,360,365,400,432]
    try:
        os.sched_setaffinity(0,{1});os.setpriority(os.PRIO_PROCESS,0,-10);cv2.setNumThreads(1)
        detector=Nv21DirectGlint(Nv21Front(a.library,1920,260),white_native=True)
        cfg=DirectGlintConfig(maximum_area=256,minimum_mean_excess=12.)
        for name,rect in [('local',[900,100,997,149]),('corridor',[59,20,1905,250])]:
            profiler=cProfile.Profile();outputs=[];profiler.enable()
            for i in ids:
                r=detector(raw[i],rect,cfg);outputs.append(dict(frame=i,candidates=len(r['candidates']),reason=r['reason']))
            profiler.disable();stats=pstats.Stats(profiler);rows=[]
            for (filename,line,fn),(primitive,total,self_s,cumulative_s,callers) in stats.stats.items():
                rows.append(dict(function=fn,file=filename,line=line,primitive_calls=primitive,total_calls=total,self_ms=self_s*1000,cumulative_ms=cumulative_s*1000))
            cases.append(dict(workload=name,frames=len(ids),results=outputs,total_profiled_ms=stats.total_tt*1000,
                top_self=sorted(rows,key=lambda r:-r['self_ms'])[:20],top_cumulative=sorted(rows,key=lambda r:-r['cumulative_ms'])[:20]))
        a.output.write_text(json.dumps(dict(cases=cases,scope='cProfile instrumentation; use only for attribution, not uninstrumented latency',
            raw_sha256=a.expected_sha256,library_sha256=sha(a.library),hardware_accessed=False),indent=2)+'\n')
    finally:
        raw._mmap.close();os.sched_setaffinity(0,affinity);os.setpriority(os.PRIO_PROCESS,0,nice)

if __name__=='__main__':main()
