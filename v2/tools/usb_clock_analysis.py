"""Conditional clock intervals; do not turn midpoint estimates into time truth."""
from collections import deque
import numpy as np
from scipy.optimize import linprog
from glint_result_protocol import clock_offset_bounds

def distribution(values):
    a=np.asarray(values,dtype=float)
    if not len(a):return None
    return dict(n=len(a),min=float(a.min()),mean=float(a.mean()),p50=float(np.quantile(a,.5)),
        p95=float(np.quantile(a,.95)),p99=float(np.quantile(a,.99)),max=float(a.max()))

def verify_exchange(e):
    t0,t1,t2,t3=[e[k] for k in ('t0_host_ns','t1_device_ns','t2_device_ns','t3_host_ns')]
    if any(type(v) is not int for v in (t0,t1,t2,t3)):raise ValueError('Integer timestamps required')
    expected=clock_offset_bounds(t0,t1,t2,t3)
    for key,value in expected.items():
        if e[key]!=value:raise ValueError('Clock interval does not match raw timestamps')
    return expected

def affine_model(exchanges):
    if len(exchanges)<2:return dict(feasible=False,reason='insufficient_exchanges')
    for e in exchanges:verify_exchange(e)
    mid_host=np.array([(e['t0_host_ns']+e['t3_host_ns'])//2 for e in exchanges],np.int64)
    reference=int(mid_host[0]);base=(exchanges[0]['offset_low_ns']+exchanges[0]['offset_high_ns'])//2
    t=(mid_host-reference)/1e9
    if np.ptp(t)<=0:return dict(feasible=False,reason='no_time_span')
    lo=np.array([(e['offset_low_ns']-base)/1e6 for e in exchanges])
    hi=np.array([(e['offset_high_ns']-base)/1e6 for e in exchanges])
    matrix=np.column_stack((np.ones(len(t)),t))
    weights=1/np.maximum(hi-lo,.001)
    wls=np.linalg.lstsq(matrix*weights[:,None],(lo+hi)/2*weights,rcond=None)[0]
    bounds=dict(A_ub=np.vstack((matrix,-matrix)),b_ub=np.r_[hi,-lo],bounds=[(None,None),(None,None)],method='highs')
    minimum=linprog([0,1],**bounds);maximum=linprog([0,-1],**bounds)
    common=dict(host_reference_ns=reference,device_minus_host_base_ns=base,span_s=float(np.ptp(t)),
        midpoint_wls_drift_ppm=float(wls[1]*1000),model='offset_ms = a + b * host_elapsed_seconds',clock_mapping_qualified=False)
    if not minimum.success or not maximum.success:return dict(**common,feasible=False,reason='no_affine_solution_or_unbounded',lp_status=[minimum.status,maximum.status])
    point=(minimum.x+maximum.x)/2
    prediction=matrix@point
    violation=np.maximum(lo-prediction,prediction-hi)
    return dict(**common,feasible=True,drift_ppm_range=[float(minimum.x[1]*1000),float(maximum.x[1]*1000)],
        illustrative_feasible_a_ms=float(point[0]),illustrative_feasible_b_ms_per_s=float(point[1]),
        max_constraint_violation_ns=float(max(0,violation.max())*1e6),offset_low_relative_base_ms=lo.tolist(),offset_high_relative_base_ms=hi.tolist(),host_elapsed_s=t.tolist())

def mapped_ages(events,drift_budget_ppm=100,max_exchange_age_s=5):
    if drift_budget_ppm<0 or max_exchange_age_s<=0:raise ValueError('Invalid clock mapping limits')
    recent=deque();result=[]
    for row in events:
        if row['event']=='clock_exchange':verify_exchange(row);recent.append(row)
        if row['event']!='frame':continue
        received=row['receiver_ns']
        while recent and received-recent[0]['t3_host_ns']>max_exchange_age_s*1e9:recent.popleft()
        candidates=[e for e in recent if 0<=received-e['t3_host_ns']<=max_exchange_age_s*1e9]
        if not candidates:continue
        def margin(e):return drift_budget_ppm*max(0,received-(e['t0_host_ns']+e['t3_host_ns'])//2)/1e6
        best=min(candidates,key=lambda e:e['network_rtt_ns']+2*margin(e))
        extra=margin(best);low=best['offset_low_ns']-extra;high=best['offset_high_ns']+extra
        value=dict(frame_id=row['frame_id'],receiver_ns=received,exchange_index=best.get('index'),
            exchange_age_ms=(received-best['t3_host_ns'])/1e6,assumed_drift_budget_ppm=drift_budget_ppm,clock_mapping_qualified=False)
        for name,key in [('read_receive','read_ns'),('result_receive','result_ns'),('send_receive','send_ns')]:
            value[name+'_ms']=[(received+low-row[key])/1e6,(received+high-row[key])/1e6]
        result.append(value)
    return result
