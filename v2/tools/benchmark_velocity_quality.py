"""Compare legacy numerical velocity with observation-qualified feedback."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmark_convergence_velocity import PROFILES, START, make_case
from comparison_metrics import describe

FRESH = {
    'new_slow': ('fresh', 4.2, .42, .40, 5.4, 'noisy'),
    'new_rapid': ('fresh', 10, 1.75, .92, 4.8, 'irregular'),
    'new_switch': ('fresh', 8, .94, .54, 5.0, 'switch'),
}


def write(path, case, extended):
    t, measure, var, valid, source = (case[k] for k in ('t','measure','var','valid','source'))
    with path.open('w',newline='') as f:
        w=csv.writer(f)
        fields=['time_s','s_m','variance_m2','valid','horizon_s']
        w.writerow(fields+(['source','trusted'] if extended else []))
        for i in range(len(t)):
            row=[t[i],measure[i],var[i],int(valid[i]),1/case['fps']]
            w.writerow(row+(['outline' if source[i] else 'glint',1] if extended else []))


def run(exe, config, inp, out):
    subprocess.run([str(exe),str(config),str(inp),str(out)],check=True,capture_output=True)
    with out.open(newline='') as f:
        return list(csv.DictReader(f))


def measure_quality(rows, case):
    t=case['t']
    raw=np.array([float(r['velocity_m_s']) if r['velocity_m_s'] else np.nan for r in rows])
    feedback=np.array([float(r['feedback_velocity_m_s']) if r['feedback_velocity_m_s'] else np.nan for r in rows])
    flags=np.isfinite(feedback)
    used=np.array([r['observed']=='1' for r in rows])
    rejected=np.array([r['observation_rejected']=='1' for r in rows])
    assert all((r['velocity_valid']=='1')==flag for r,flag in zip(rows,flags))
    assert all(r['velocity_quality']=='observed' for r,flag in zip(rows,flags) if flag)
    assert not np.any(flags&(~used|rejected))
    assert np.all(raw[flags]==feedback[flags])
    active=(t>=START)&(t<case['stop'])
    significant=active&(abs(case['v'])>=.004)
    err=abs(raw-case['v'])*1000
    return dict(active=int(active.sum()),significant=int(significant.sum()),
        raw_available=int((active&np.isfinite(raw)).sum()),feedback_available=int((active&flags).sum()),
        raw_significant=int((significant&np.isfinite(raw)).sum()),feedback_significant=int((significant&flags).sum()),
        raw_error_mm_s=describe(err[active&np.isfinite(raw)]),feedback_error_mm_s=describe(err[active&flags]),
        raw_errors_over_50=int((active&(err>50)).sum()),feedback_errors_over_50=int((active&flags&(err>50)).sum()),
        raw_significant_wrong=int((significant&(raw*case['v']<0)).sum()),
        feedback_significant_wrong=int((significant&flags&(raw*case['v']<0)).sum()),
        rejected=int(rejected.sum()),max_consecutive_rejections=max(int(r['consecutive_rejections']) for r in rows),
        quality_counts=dict(Counter(r['velocity_quality'] for r in rows)))


def aggregate(cases):
    total=lambda key:sum(r[key] for r in cases)
    def combine(key):
        valid=[r[key] for r in cases if r[key] is not None]
        n=sum(r['n'] for r in valid)
        return dict(n=n,rmse=(sum(r['rmse']**2*r['n'] for r in valid)/n)**.5,max=max(r['max'] for r in valid))
    return dict(cases=len(cases),active=total('active'),significant=total('significant'),
        raw_coverage=total('raw_available')/total('active'),feedback_coverage=total('feedback_available')/total('active'),
        raw_significant_coverage=total('raw_significant')/total('significant'),
        feedback_significant_coverage=total('feedback_significant')/total('significant'),
        raw_error_mm_s=combine('raw_error_mm_s'),feedback_error_mm_s=combine('feedback_error_mm_s'),
        raw_errors_over_50=total('raw_errors_over_50'),feedback_errors_over_50=total('feedback_errors_over_50'),
        raw_significant_wrong=total('raw_significant_wrong'),feedback_significant_wrong=total('feedback_significant_wrong'),
        rejected=total('rejected'),max_consecutive_rejections=max(r['max_consecutive_rejections'] for r in cases))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('baseline','candidate','track','output'):
        p.add_argument('--'+name,required=True,type=lambda p:Path(p).resolve())
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    batch=[]
    cases=[(name,pf,[258+n*1009+i*41 for i in range(4)]) for n,(name,pf) in enumerate(PROFILES.items()) if pf[0]=='holdout']
    cases += [(name,pf,[10441+n*1009+i*41 for i in range(2)]) for n,(name,pf) in enumerate(FRESH.items())]
    for name,pf,seeds in cases:
        for fps in (30,60):
            for seed in seeds:
                case=make_case(pf,fps,seed)
                d=a.output/f'{name}-{fps}-{seed}'
                d.mkdir(exist_ok=True)
                write(d/'old-input.csv',case,False)
                write(d/'input.csv',case,True)
                old=run(a.baseline,a.track,d/'old-input.csv',d/'legacy.csv')
                new=run(a.candidate,a.track,d/'input.csv',d/'feedback.csv')
                assert len(old)==len(new)==len(case['t'])
                # Byte-equivalent field values, including prediction and state,
                # are required before interpreting the feedback-only change.
                assert all(all(n[k]==v for k,v in o.items()) for o,n in zip(old,new)),(name,fps,seed)
                batch.append(dict(profile=name,split=pf[0],fps=fps,seed=seed,**measure_quality(new,case)))
    result=dict(legacy_values_unchanged=True,raw_and_feedback_metrics_have_different_coverage=True,
        groups={key:aggregate([r for r in batch if r['split']==key]) for key in ('holdout','fresh')},
        per_profile={name:aggregate([r for r in batch if r['profile']==name]) for name,_,_ in cases},
        traces=batch)
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['groups'],indent=2))


if __name__=='__main__':
    main()
