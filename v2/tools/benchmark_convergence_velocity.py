"""Compare causal rail-speed estimates during damped oscillation and final rest."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from comparison_metrics import describe

DEADBAND = .002
MOVE = .004
HOLD = .25
START = .45
TARGET = .028
# amplitude mm, oscillation frequency Hz, damping s^-1, fade starts s, measurement regime
PROFILES = {
    'train_slow': ('train', 5, .45, .65, 4.8, 'clean'),
    'train_fast': ('train', 12, 1.1, .95, 4.6, 'noisy'),
    'train_small': ('train', 3, .80, .55, 5.1, 'noisy'),
    'low_speed_tail': ('holdout', 3.5, .36, .48, 5.5, 'noisy'),
    'rapid_reversal': ('holdout', 12, 1.55, 1.1, 4.8, 'clean'),
    'persistent_ringing': ('holdout', 7, .85, .36, 5.2, 'irregular'),
    'source_switch': ('holdout', 7, .72, .68, 4.9, 'switch'),
}
CA = (.05, .01, .002, .0005)
CV = (.0002, .0008, .0032, .0128, .0512)
FIT = (.10, .15, .20)


def truth(t, profile):
    _, amp, frequency, damp, fade, _ = profile
    w = 2*np.pi*frequency
    tau = np.maximum(t-START,0)
    x = amp*.001*np.exp(-damp*tau)*(np.cos(w*tau)+damp/w*np.sin(w*tau))
    v = -amp*.001*np.exp(-damp*tau)*(w+damp*damp/w)*np.sin(w*tau)
    q = np.clip((t-fade)/.6,0,1)
    fade_gain = 1-10*q**3+15*q**4-6*q**5
    fade_rate = (-30*q**2+60*q**3-30*q**4)/.6
    return TARGET+x*fade_gain, v*fade_gain+x*fade_rate


def make_case(profile, fps, seed):
    rng = np.random.default_rng(seed)
    regime = profile[-1]
    end = profile[4]+2.6
    t = np.arange(0,end,1/fps)
    if regime in ('irregular','switch'):
        t = np.r_[0,np.cumsum(rng.uniform(.88,1.12,len(t)-1)/fps)]
    t = np.round(t*90000)/90000
    position,v = truth(t,profile)
    if regime=='switch':
        src = ((t>=1.27)&(t<2.09)) | ((t>=3.01)&(t<3.47)) | ((t>=profile[4]+1.25)&(t<profile[4]+1.80))
        noise = np.where(src,.00030,.00008)
        bias = .00060*src
    else:
        src = np.zeros_like(t,dtype=bool)
        noise = np.full_like(t,.00008 if regime=='clean' else .00030)
        bias = np.zeros_like(t)
    z = rng.normal(size=len(t))
    if regime in ('irregular','switch'):
        for i in range(1,len(z)):
            z[i]=.55*z[i-1]+np.sqrt(1-.55**2)*z[i]
    valid = np.ones_like(t,dtype=bool)
    if regime in ('irregular','switch'):
        for gap in (.97,2.19,3.31,4.20):
            i=np.searchsorted(t,gap)
            valid[i:i+3]=False
    return dict(t=t,s=position,v=v,measure=position+noise*z+bias,var=noise**2,valid=valid,
                source=src,bias=bias,fps=fps,stop=profile[4]+.6,profile=profile)


def read_native(exe, configs, case, directory, corrected=False):
    directory.mkdir(exist_ok=True,parents=True)
    measurement = directory/'input.csv'
    with measurement.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['time_s','s_m','variance_m2','valid','horizon_s'])
        measure=case['measure']-case['bias'] if corrected else case['measure']
        w.writerows(zip(case['t'],measure,case['var'],case['valid'].astype(int),
                        np.full_like(case['t'],1/case['fps'])))
    results={}
    for q,path in configs.items():
        out=directory/f'ca-{q:g}.csv'
        subprocess.run([str(exe),str(path),str(measurement),str(out)],check=True,capture_output=True)
        with out.open(newline='') as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==len(case['t'])
        results[f'CA q={q:g}']=tuple(np.array([float(r[key]) if r[key] else np.nan for r in rows])
            for key in ('s_m','velocity_m_s','next_s_m'))
    return results


def cv_filter(case,q,config):
    t,z,var,valid=[case[k] for k in ('t','measure','var','valid')]
    s,v,next_s=np.full((3,len(t)),np.nan)
    h=1/case['fps']
    gap=config['max_prediction_gap_s']
    min_count=config['min_derivative_updates']
    count=0
    last=-np.inf
    for i in range(len(t)):
        if t[i]-last>gap:
            count=0
            if not valid[i]:
                continue
            x=np.array([z[i],0.])
            p=np.diag([var[i],config['initial_velocity_sigma_m_s']**2])
            count,last=1,t[i]
        else:
            dt=t[i]-t[i-1]
            f=np.array([[1,dt],[0,1]])
            x=f@x
            p=f@p@f.T+q*np.array([[dt**3/3,dt**2/2],[dt**2/2,dt]])
            if valid[i]:
                delta=z[i]-x[0]
                innovation=p[0,0]+var[i]
                if delta**2<=config['innovation_gate_squared']*innovation:
                    k=p[:,0]/innovation
                    x+=k*delta
                    a=np.eye(2)
                    a[:,0]-=k
                    p=a@p@a.T+var[i]*np.outer(k,k)
                    count+=1
                    last=t[i]
        s[i]=x[0]
        if count>=min_count:
            v[i]=x[1]
            if t[i]+h-last<=gap+1e-12:
                next_s[i]=x[0]+h*x[1]
    return s,v,next_s


def trailing_fit(case,seconds):
    t,z,var,valid=[case[k] for k in ('t','measure','var','valid')]
    s,v,next_s=np.full((3,len(t)),np.nan)
    for i in range(len(t)):
        j=np.searchsorted(t,t[i]-seconds-1e-12)
        k=np.flatnonzero(valid[j:i+1])+j
        if len(k)<3 or t[k[-1]]-t[k[0]]<.5*seconds:
            continue
        dt=t[k]-t[i]
        w=1/np.sqrt(var[k])
        s[i],v[i]=np.linalg.lstsq(np.column_stack([w,dt*w]),z[k]*w,rcond=None)[0]
        next_s[i]=s[i]+v[i]/case['fps']
    return s,v,next_s


def direct_diff(case):
    t,z,valid=[case[k] for k in ('t','measure','valid')]
    s,v,next_s=np.full((3,len(t)),np.nan)
    k=np.flatnonzero(valid)
    s[k]=z[k]
    v[k[1:]]=np.diff(z[k])/np.diff(t[k])
    next_s[k[1:]]=s[k[1:]]+v[k[1:]]/case['fps']
    return s,v,next_s


def settled_window(case):
    """Causal target-band evidence independent of the fast velocity state."""
    t,z,var,valid,source=[case[k] for k in ('t','measure','var','valid','source')]
    stop=np.zeros(len(t),dtype=bool)
    for i in range(len(t)):
        start=t[i]-.30
        a=np.searchsorted(t,start)
        k=np.flatnonzero(valid[a:i+1])+a
        if len(k)<6 or t[k[-1]]-t[k[0]]<.25 or t[i]-t[k[-1]]>2/case['fps']:
            continue
        # Do not infer settled across a change in the measurement baseline.
        if np.any(source[k]!=source[k[-1]]):
            continue
        dt=t[k]-t[i]
        w=1/np.sqrt(var[k])
        _, slope=np.linalg.lstsq(np.column_stack([w,dt*w]),z[k]*w,rcond=None)[0]
        groups=np.clip(np.floor((t[k]-start)/.1).astype(int),0,2)
        if min(np.bincount(groups,minlength=3))<2:
            continue
        bins=np.array([np.mean(z[k[groups==j]]) for j in range(3)])
        stop[i]=(abs(slope)<=.0015 and np.max(abs(bins-TARGET))<=.00075 and np.ptp(bins)<=.00055)
    return stop


def settle_metrics(case,flags):
    t=case['t']
    # Being outside the position band is relevant even at a velocity zero crossing.
    unsafe=(t>=START)&(t<case['stop'])&((abs(case['v'])>=MOVE)|(abs(case['s']-TARGET)>.001))
    static=t>=case['stop']+.30
    after=np.flatnonzero((t>=case['stop'])&flags)
    return dict(moving_or_outside=int(unsafe.sum()),false_settled=int((unsafe&flags).sum()),
        static=int(static.sum()),static_settled=int((static&flags).sum()),
        first_after_stop_ms=float((t[after[0]]-case['stop'])*1000) if len(after) else None)


def aggregate_settled(records):
    delay=[r['first_after_stop_ms'] for r in records if r['first_after_stop_ms'] is not None]
    return dict(false_settled=sum(r['false_settled'] for r in records)/sum(r['moving_or_outside'] for r in records),
        static_settled=sum(r['static_settled'] for r in records)/sum(r['static'] for r in records),
        confirmations=len(delay),cases=len(records),first_after_stop_ms=describe(delay))


def metrics(case,trace):
    t=case['t']
    stop=case['stop']
    vs=case['v']
    s,est,next_s=trace
    ok=np.isfinite(est)
    moving=(abs(vs)>=MOVE)&(t>=START)
    tail=(abs(vs)>=.001)&(abs(vs)<MOVE)&(t>=START)
    classified=np.where(est>DEADBAND,1,np.where(est<-DEADBAND,-1,0))
    right=(classified==np.sign(vs))&ok
    wrong=(classified==-np.sign(vs))&ok
    vmask=ok&(t>=START)&(t<stop)
    ps=describe(abs(next_s[np.isfinite(next_s)]-truth(t[np.isfinite(next_s)]+1/case['fps'],case['profile'])[0])*1000)
    static=(t>=stop+.30)
    static_err=describe(abs(est[static&ok])*1000)
    # First 250 ms sustained quiet interval after true stop (retrospective time
    # of entry, not a causal declaration until the hold has completed).
    quiet=ok&(abs(est)<=DEADBAND)
    settle=None
    for i in np.flatnonzero(t>=stop):
        j=np.searchsorted(t,t[i]+HOLD)
        if j<len(t) and quiet[i:j+1].all():
            settle=(t[j]-stop)*1000
            break
    roots=[]
    f=case['profile'][2]
    half=.5/f
    for root in np.arange(START+half,case['profile'][4],half):
        before=(t>=root-half)&(t<root)
        after=(t>=root)&(t<min(root+half,case['profile'][4]))
        if not np.any(abs(vs[before])>=MOVE) or not np.any(abs(vs[after])>=MOVE):
            continue
        side=int(np.sign(vs[np.flatnonzero(after&(abs(vs)>=MOVE))[0]]))
        ids=np.flatnonzero(after&ok&(classified==side))
        adjacent=ids[:-1][np.diff(ids)==1] if len(ids)>1 else []
        roots.append(float((t[adjacent[0]+1]-root)*1000) if len(adjacent) else None)
    flip=np.flatnonzero(np.diff(case['source'].astype(int)))+1
    stationary_flips=[i for i in flip if t[i]>=stop]
    peak=[]
    for i in stationary_flips:
        k=(t>=t[i])&(t<t[i]+.15)&ok
        if k.any():
            peak.append(float(np.max(abs(est[k]))*1000))
    return dict(low_speed_frames=int(tail.sum()),low_speed_correct=int((tail&right).sum()),
        low_speed_wrong=int((tail&wrong).sum()),
        active_velocity=describe(abs(est[vmask]-vs[vmask])*1000),active_expected=int(((t>=START)&(t<stop)).sum()),
        next_position=ps,direction_frames=int(moving.sum()),direction_correct=int((moving&right).sum()),
        direction_wrong=int((moving&wrong).sum()),direction_missing=int((moving&~ok).sum()),
        static_frames=int(static.sum()),static_available=int((static&ok).sum()),
        static_false_motion=int((static&ok&(abs(est)>DEADBAND)).sum()),
        static_velocity=static_err,quiet_confirmation_ms=settle,turn_confirmation_ms=roots,source_static_peak_mm_s=peak)


def aggregate(records):
    total=lambda key:sum(r[key] for r in records)
    ratio=lambda a,b: total(a)/total(b) if total(b) else None
    v=[r['active_velocity'] for r in records if r['active_velocity']]
    prediction=[r['next_position'] for r in records if r['next_position']]
    rms=lambda samples: float(np.sqrt(sum(r['n']*r['rmse']**2 for r in samples)/sum(r['n'] for r in samples))) if samples else None
    turn=[delay for r in records for delay in r['turn_confirmation_ms']]
    quiet=[r['quiet_confirmation_ms'] for r in records if r['quiet_confirmation_ms'] is not None]
    peaks=[p for r in records for p in r['source_static_peak_mm_s']]
    return dict(active_velocity_rmse_mm_s=rms(v),next_position_rmse_mm=rms(prediction),
                max_active_velocity_error_mm_s=max(r['max'] for r in v) if v else None,
                active_velocity_coverage=sum(r['n'] for r in v)/total('active_expected'),
                direction_correct=ratio('direction_correct','direction_frames'),direction_wrong=ratio('direction_wrong','direction_frames'),
                direction_missing=ratio('direction_missing','direction_frames'),
                low_speed_direction_correct=ratio('low_speed_correct','low_speed_frames'),
                low_speed_direction_wrong=ratio('low_speed_wrong','low_speed_frames'),
                false_motion_at_rest=ratio('static_false_motion','static_available'),
                rest_coverage=ratio('static_available','static_frames'),
                quiet_confirmation_ms=describe(quiet),quiet_confirmed_cases=len(quiet),cases=len(records),
                reversal_confirmation_ms=describe([v for v in turn if v is not None]),
                reversals_missed=sum(v is None for v in turn),reversals=len(turn),
                source_static_peak_mm_s=describe(peaks))


def training_score(a):
    turn=a['reversal_confirmation_ms']
    return (a['active_velocity_rmse_mm_s']/5 + (1-a['direction_correct'])*3 +
            a['false_motion_at_rest']*2 + (1-a['rest_coverage'])*2 +
            (turn['mean']/120 if turn else 3) + 2*a['reversals_missed']/max(1,a['reversals']))


def plot(out, example, chosen):
    case,traces=example
    t=case['t']
    fig,axes=plt.subplots(3,1,figsize=(11,8),layout='constrained')
    axes[0].plot(t,(case['measure']-.028)*1000,'.',alpha=.45,label='Position observation')
    axes[0].plot(t,(case['s']-.028)*1000,'k',label='True position')
    axes[0].set(ylabel='Offset (mm)',title='Damped oscillation, irregular sampling and outages')
    axes[1].plot(t,case['v']*1000,'k--',label='True speed')
    axes[2].plot(t,case['v']*1000,'k--',label='True speed')
    for name in dict.fromkeys(['CA q=0.05',*chosen]):
        for ax in axes[1:]:
            ax.plot(t,traces[name][1]*1000,label=name,alpha=.86)
    for ax in axes[1:]:
        ax.axhspan(-2,2,color='gray',alpha=.12)
        ax.set(ylabel='Along-rail velocity (mm/s)')
    axes[2].set(xlim=(case['stop']-.3,case['stop']+1.3),ylim=(-12,12),xlabel='Time (s)',title='Approach to final rest')
    axes[0].legend()
    axes[1].legend(ncol=2)
    for ax in axes:
        ax.grid(alpha=.22)
    fig.savefig(out/'convergence-velocity.png',dpi=150)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('native','track','output'):
        p.add_argument('--'+name,type=lambda v:Path(v).resolve(),required=True)
    args=p.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    base=json.loads(args.track.read_text())
    configs={}
    for q in CA:
        cfg=json.loads(json.dumps(base))
        cfg['filter']['jerk_spectral_density_m2_s5']=q
        configs[q]=out/f'ca-{q:g}.json'
        configs[q].write_text(json.dumps(cfg,indent=2))
    records=[]
    example=None
    correction=[]
    settled=[]
    rapid_gate=[]
    for n,(name,profile) in enumerate(PROFILES.items()):
        for fps in (30,60):
            for i in range(2 if profile[0]=='train' else 4):
                seed=258+n*1009+i*41
                case=make_case(profile,fps,seed)
                directory=out/f'{name}-{fps}-{seed}'
                traces=read_native(args.native,configs,case,directory)
                traces.update({f'CV q={q:g}':cv_filter(case,q,base['filter']) for q in CV})
                traces.update({f'fit {span:g}s':trailing_fit(case,span) for span in FIT})
                traces['difference']=direct_diff(case)
                if name=='persistent_ringing' and fps==60 and i==0:
                    example=case,traces
                for method,trace in traces.items():
                    records.append(dict(profile=name,fps=fps,seed=seed,split=profile[0],method=method,**metrics(case,trace)))
                if profile[0]=='holdout':
                    ss,vv,_=traces['CA q=0.05']
                    naive=(abs(vv)<=DEADBAND)&(abs(ss-TARGET)<=.00075)
                    window=settled_window(case)
                    # Exploratory fast-motion veto tested on the same data
                    # after inspecting the original window's false stops.
                    veto=window&np.isfinite(vv)&(abs(vv)<=.005)
                    settled.append(dict(profile=name,fps=fps,seed=seed,instant=settle_metrics(case,naive),
                        window=settle_metrics(case,window),window_plus_fast_veto=settle_metrics(case,veto)))
                if name=='rapid_reversal':
                    velocity=traces['CA q=0.05'][1]
                    with (directory/'ca-0.05.csv').open(newline='') as f:
                        observed=np.array([r['observed']=='1' for r in csv.DictReader(f)])
                    peak=int(np.nanargmax(abs(velocity-case['v'])))
                    rapid_gate.append(dict(fps=fps,seed=seed,time_s=float(case['t'][peak]),
                        estimated_mm_s=float(velocity[peak]*1000),true_mm_s=float(case['v'][peak]*1000),
                        observation_used=bool(observed[peak]),rejected_frames=int((~observed).sum())))
                if name=='source_switch':
                    corrected=read_native(args.native,{.05:configs[.05]},case,directory/'known-bias-removed',corrected=True)
                    correction.append(dict(fps=fps,seed=seed,uncorrected=metrics(case,traces['CA q=0.05']),
                                           corrected=metrics(case,corrected['CA q=0.05'])))
    methods=sorted({r['method'] for r in records})
    agg=lambda method,split,fps=None,profile=None:aggregate([r for r in records if r['method']==method and r['split']==split
                and (fps is None or r['fps']==fps) and (profile is None or r['profile']==profile)])
    train={m:training_score(agg(m,'train')) for m in methods}
    chosen=[min((m for m in methods if m.startswith(family)),key=train.get) for family in ('CA','CV','fit')]
    compared=list(dict.fromkeys(['difference','CA q=0.05',*chosen]))
    holdout={m:agg(m,'holdout') for m in compared}
    result=dict(profile_definitions=PROFILES,deadband_mm_s=2,significant_motion_mm_s=4,rest_hold_s=HOLD,
        native_sha256=hashlib.sha256(args.native.read_bytes()).hexdigest(),
        qualification='Measurement-only causal replay. Paired seeds at 30/60 FPS; noise and source offset are '
                      'assumptions, not measured camera performance. Candidate settings selected only on train cases.',
        train_scores=train,selected=chosen,holdout=holdout,
        holdout_by_fps={fps:{m:agg(m,'holdout',fps) for m in compared} for fps in (30,60)},
        holdout_by_profile={name:{m:agg(m,'holdout',profile=name) for m in compared}
                            for name,pf in PROFILES.items() if pf[0]=='holdout'},
        source_switch_diagnostic={k:aggregate([r[k] for r in correction]) for k in ('uncorrected','corrected')},
        settled_diagnostic={k:aggregate_settled([r[k] for r in settled]) for k in ('instant','window','window_plus_fast_veto')},
        settled_by_profile={name:{k:aggregate_settled([r[k] for r in settled if r['profile']==name])
                            for k in ('instant','window','window_plus_fast_veto')} for name,pf in PROFILES.items() if pf[0]=='holdout'},
        rapid_reversal_native_peak_by_case=rapid_gate,records=records)
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    plot(out,example,chosen)
    print(json.dumps(dict(selected=chosen,holdout=holdout),indent=2))


if __name__=='__main__':
    main()
