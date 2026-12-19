"""Coverage-aware comparison metrics: rejected frames never become zero errors."""
import numpy as np


def describe(values):
    values=np.asarray(values,dtype=float)
    if not len(values):return None
    if not np.all(np.isfinite(values)) or np.any(values<0):raise ValueError('Finite nonnegative errors required')
    return dict(n=len(values),mean=float(values.mean()),rmse=float(np.sqrt(np.mean(values**2))),p95=float(np.quantile(values,.95)),max=float(values.max()))


def improvement(old,new):
    if old is None or new is None:return dict(reduction_fraction=None,error_ratio=None,reason='no common accepted observations')
    if old==0:return dict(reduction_fraction=None,error_ratio=None,reason='zero baseline error')
    return dict(reduction_fraction=1-new/old,error_ratio=old/new if new>0 else None,reason='conditional on common accepted frames')


def aggregate(records):
    frames=accepted=accurate=0;errors=[]
    for record in records:
        series=record['series'];assert record['frames']==len(series)
        frames+=len(series)
        for row in series:
            if row['accepted']:
                if row['error_mm'] is None:raise ValueError('Accepted observation lacks error')
                accepted+=1;errors.append(row['error_mm']);accurate+=row['error_mm']<=2
    return dict(frames=frames,accepted=accepted,accurate_2mm=int(accurate),observation_rate=accepted/frames if frames else None,
        accurate_observation_rate_2mm=accurate/frames if frames else None,error_mm=describe(errors))


def paired(old_records,new_records):
    new={r['case']:r for r in new_records};old_errors=[];new_errors=[];cases=[]
    for old in old_records:
        other=new[old['case']]
        if old['input_sha256']!=other['input_sha256']:raise ValueError('Different inputs cannot be paired')
        if len(old['series'])!=len(other['series']):raise ValueError('Frame count differs')
        a=[];b=[]
        for x,y in zip(old['series'],other['series']):
            if x['frame']!=y['frame'] or abs(x['time_s']-y['time_s'])>1e-9:raise ValueError('Frame/time mismatch')
            if x['accepted'] and y['accepted']:a.append(x['error_mm']);b.append(y['error_mm'])
        old_errors.extend(a);new_errors.extend(b);cases.append(dict(case=old['case'],common_frames=len(a),old_error_mm=describe(a),new_error_mm=describe(b)))
    a=describe(old_errors);b=describe(new_errors);present=[c for c in cases if c['common_frames']]
    old_macro=float(np.mean([c['old_error_mm']['mean'] for c in present])) if present else None
    new_macro=float(np.mean([c['new_error_mm']['mean'] for c in present])) if present else None
    return dict(common_frames=len(old_errors),cases_with_common_observations=len(present),total_cases=len(cases),old_error_mm=a,new_error_mm=b,
        pooled=improvement(None if a is None else a['mean'],None if b is None else b['mean']),
        case_balanced=dict(old_mean_mm=old_macro,new_mean_mm=new_macro,**improvement(old_macro,new_macro)),cases=cases)
