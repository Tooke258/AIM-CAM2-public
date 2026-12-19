"""Native-filter noise/response study with a predeclared train/holdout split.

Measurement simulation only: top-down bearing geometry, quantized 1kHz encoder
snapshots and noisy glint midpoint. No rendered images, exposure/readout physics,
trough dynamics, or real encoder accuracy is represented by this experiment.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from bearing_track_geometry import track_position
from comparison_metrics import describe


def motion(t,kind):
    t=np.asarray(t)
    if kind=='static':return np.full_like(t,.06),np.zeros_like(t),np.zeros_like(t)
    if kind=='ca':return -.09+.08*t-.01*t*t,.08-.02*t,np.full_like(t,-.02)
    if kind.startswith('sine'):
        frequency=float(kind[4:]);w=2*math.pi*frequency
        return .06*np.sin(w*t),.06*w*np.cos(w*t),-.06*w*w*np.sin(w*t)
    if kind=='chirp':
        phase=2*math.pi*(.1*t+.5*.05*t*t);rate=2*math.pi*(.1+.05*t);second=2*math.pi*.05
        return .04*np.sin(phase),.04*rate*np.cos(phase),.04*(second*np.cos(phase)-rate*rate*np.sin(phase))
    if kind=='minjerk':
        # 1.2 s rest-to-rest movement, 0.8 s dwell; alternating directions.
        cycle=np.floor(t/2).astype(int);q=np.clip((t-cycle*2)/1.2,0,1);direction=np.where(cycle%2==0,1.,-1.)
        start=np.where(cycle%2==0,-.04,.04);poly=10*q**3-15*q**4+6*q**5
        velocity=direction*.08*(30*q*q-60*q**3+30*q**4)/1.2
        acceleration=direction*.08*(60*q-180*q*q+120*q**3)/(1.2**2)
        return start+direction*.08*poly,velocity,acceleration
    raise ValueError(kind)


def phase_lag(times,estimate,truth,frequency):
    if frequency is None:return None
    w=2*math.pi*frequency;basis=np.column_stack([np.sin(w*times),np.cos(w*times),np.ones_like(times)])
    a=np.linalg.lstsq(basis,estimate,rcond=None)[0];b=np.linalg.lstsq(basis,truth,rcond=None)[0]
    difference=(math.atan2(b[1],b[0])-math.atan2(a[1],a[0])+math.pi)%(2*math.pi)-math.pi
    return dict(lag_ms=difference/w*1000,amplitude_ratio=float(np.linalg.norm(a[:2])/np.linalg.norm(b[:2])))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--track-rig',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);inputs=out/'inputs';inputs.mkdir(exist_ok=True)
    base=json.loads(a.track_rig.read_text());root=Path(__file__).resolve().parents[1];exe=root/'build/Release/rail_filter_replay.exe'
    env=os.environ.copy();env['PATH']='E:/opencv-cuda-4.13.0/x64/vc17/bin'+os.pathsep+env['PATH']
    cases=[dict(name='train_static',kind='static',seconds=12,split='train',seed=105),
           dict(name='train_ca',kind='ca',seconds=4,split='train',seed=216),
           dict(name='train_sine020',kind='sine0.20',seconds=16,split='train',seed=327),
           dict(name='holdout_sine035',kind='sine0.35',seconds=16,split='holdout',seed=438),
           dict(name='holdout_chirp',kind='chirp',seconds=12,split='holdout',seed=549),
           dict(name='holdout_minjerk',kind='minjerk',seconds=12,split='holdout',seed=650),
           dict(name='holdout_irregular',kind='sine0.35',seconds=16,split='holdout',seed=761,irregular=True),
           dict(name='holdout_skew5ms',kind='sine0.35',seconds=16,split='stress',seed=872,skew=.005)]
    densities=[1e-6,1e-5,1e-4,1e-3,.01,.05,.2]
    design=dict(cases=cases,jerk_densities=densities,baseline_jerk_density=.05,encoder_snapshot_hz=1000,
                glint_pixel_sigma_each=.1,encoder='1000P/R x4, ideal uniformly spaced counts',
                evaluation='All warmed-up derivatives; separate >=2s sine phase fit; case-weighted train selection only',
                score='RMS position/.2mm + RMS velocity/2mm_s + RMS acceleration/20mm_s2 + RMS prediction/.2mm + max(0,accel_lag_ms-60)/60 + 100*(1-update_rate)',
                qualification='Score weights are study assumptions, not user-approved requirements. No default config is changed. Last case is intentional unmodelled timestamp skew.')
    (out/'design.json').write_text(json.dumps(design,indent=2))
    fixtures={};step=2*math.pi/4000;focal=866.0254037844;principal=399.5
    for case in cases:
        rng=np.random.default_rng(case['seed']);t=np.arange(0,case['seconds'],1/30)
        if case.get('irregular'):
            dt=rng.uniform(.85,1.15,len(t)-1)/30;dt[::37]+=1/30;t=np.r_[0,np.cumsum(dt)];t=t[t<case['seconds']]
        t=np.round(t*90000)/90000;s,v,acc=motion(t,case['kind']);theta=.35*np.sin(.7*t+.2)
        sample_time=np.floor(t*1000+1e-9)/1000-case.get('skew',0)
        snapshot_theta=.35*np.sin(.7*sample_time+.2);measured_theta=np.rint(snapshot_theta/step)*step
        u=np.column_stack([np.cos(theta),np.sin(theta)]);n=np.column_stack([-np.sin(theta),np.cos(theta)])
        world=np.array(base['pivot_m'])+s[:,None]*u+base['normal_offset_m']*n
        alpha=np.arctan2(world[:,0]-base['camera_m'][0],base['camera_m'][1]-world[:,1])
        pixel=principal+focal*np.tan(alpha)+rng.normal(0,.1/math.sqrt(2),len(t))
        observations=[];variances=[]
        for x,angle in zip(pixel,measured_theta):
            beta=math.atan((x-principal)/focal);p=track_position(beta,angle,base['camera_m'],base['pivot_m'],base['normal_offset_m'])
            d_alpha=1/(focal*(1+((x-principal)/focal)**2));variance=(p['d_s_d_alpha']*d_alpha*.1)**2/2+(p['d_s_d_theta']*step)**2/12
            observations.append(p['s_m']);variances.append(max(1e-14,variance))
        path=inputs/(case['name']+'.csv')
        with path.open('w',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['time_s','s_m','variance_m2','valid','horizon_s'])
            writer.writerows(zip(t,observations,variances,np.ones(len(t),dtype=int),np.full(len(t),1/30)))
        truth=dict(time_s=t.tolist(),s_m=s.tolist(),velocity_m_s=v.tolist(),acceleration_m_s2=acc.tolist(),theta_rad=theta.tolist(),measured_theta_rad=measured_theta.tolist())
        (inputs/(case['name']+'-truth.json')).write_text(json.dumps(truth))
        fixtures[case['name']]=dict(time=t,s=s,v=v,a=acc,path=path,kind=case['kind'])
    results=[];traces={}
    for density in densities:
        config=json.loads(json.dumps(base));config['filter']['jerk_spectral_density_m2_s5']=density
        config_path=inputs/f'config-q{density:g}.json';config_path.write_text(json.dumps(config,indent=2))
        for case in cases:
            fixture=fixtures[case['name']];destination=out/f"{case['name']}-q{density:g}.csv"
            command=[str(exe),str(config_path),str(fixture['path']),str(destination)]
            subprocess.run(command,env=env,check=True,capture_output=True)
            rows=list(csv.DictReader(destination.open()));assert len(rows)==len(fixture['time']);traces[(case['name'],density)]=rows
            mask=np.array([r['derivatives_valid']=='1' for r in rows]);t=fixture['time'][mask]
            get=lambda key:np.array([float(r[key]) for r in rows if r['derivatives_valid']=='1'])
            pos=describe(abs(get('s_m')-fixture['s'][mask])*1000)
            vel=describe(abs(get('velocity_m_s')-fixture['v'][mask])*1000);acc=describe(abs(get('acceleration_m_s2')-fixture['a'][mask])*1000)
            prediction=[]
            for row in rows:
                if row['prediction_valid']=='1':prediction.append(abs(float(row['next_s_m'])-float(motion(float(row['time_s'])+1/30,case['kind'])[0]))*1000)
            pred=describe(prediction);rate=sum(r['observed']=='1' for r in rows)/len(rows)
            selected=t>=2.;frequency=float(case['kind'][4:]) if case['kind'].startswith('sine') else None
            phase=phase_lag(t[selected],get('acceleration_m_s2')[selected],fixture['a'][mask][selected],frequency) if selected.sum()>=20 else None
            lag=phase['lag_ms'] if phase else 0
            score=pos['rmse']/.2+vel['rmse']/2+acc['rmse']/20+pred['rmse']/.2+max(0,lag-60)/60+100*(1-rate) if all(x is not None for x in [pos,vel,acc,pred]) else 1e6
            results.append(dict(case=case['name'],split=case['split'],jerk_density=density,frames=len(rows),update_rate=rate,derivative_frames=int(mask.sum()),
                                position_mm=pos,velocity_mm_s=vel,acceleration_mm_s2=acc,prediction_mm=pred,acceleration_phase=phase,study_score=score,
                                input_sha256=hashlib.sha256(fixture['path'].read_bytes()).hexdigest()))
    scores={density:float(np.mean([r['study_score'] for r in results if r['split']=='train' and r['jerk_density']==density])) for density in densities}
    selected=min(scores,key=scores.get)
    summary=dict(design=design,selected_by_train_only=selected,train_scores=scores,results=results,
                 executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),default_config_changed=False)
    (out/'results.json').write_text(json.dumps(summary,indent=2))
    cfg=json.loads(json.dumps(base));cfg['filter']['jerk_spectral_density_m2_s5']=selected
    cfg['qualification']='Experimental train-only filter candidate from measurement simulation; not an actual installation calibration or stable default.'
    (out/'candidate-config.json').write_text(json.dumps(cfg,indent=2))
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for name,label in [('train_static','Static rail-relative position'),('holdout_sine035','Holdout sine 0.35 Hz')]:
        records=[r for r in results if r['case']==name]
        axes[0,0].loglog(densities,[r['acceleration_mm_s2']['rmse'] for r in records],'-o',label=label)
    axes[0,0].set(xlabel='Jerk spectral density (m²/s⁵)',ylabel='Acceleration RMSE (mm/s²)',title='Noise vs motion response');axes[0,0].legend(fontsize=8)
    records=[r for r in results if r['case']=='holdout_sine035']
    axes[0,1].semilogx(densities,[r['acceleration_phase']['lag_ms'] for r in records],'-o');axes[0,1].axhline(60,ls='--',color='gray')
    axes[0,1].set(xlabel='Jerk spectral density (m²/s⁵)',ylabel='Estimated phase lag (ms)',title='Filter response delay; not compute time')
    fixture=fixtures['holdout_sine035'];times=fixture['time']
    for q,label in [(.05,'Existing q=0.05'),(selected,f'Train candidate q={selected:g}')]:
        rows=traces[('holdout_sine035',q)];est=np.array([float(r['acceleration_m_s2']) if r['derivatives_valid']=='1' else np.nan for r in rows]);axes[1,0].plot(times,est*1000,label=label)
    axes[1,0].plot(times,fixture['a']*1000,'k--',label='Truth');axes[1,0].set(xlim=(2,8),xlabel='Time (s)',ylabel='Acceleration (mm/s²)',title='Held-out motion');axes[1,0].legend(fontsize=8)
    labels=[c['name'].replace('holdout_','') for c in cases if c['split']!='train'];x=np.arange(len(labels))
    for offset,q,label in [(-.18,.05,'Existing'),(.18,selected,'Train candidate')]:
        records=[r for r in results if r['split']!='train' and r['jerk_density']==q];axes[1,1].bar(x+offset,[r['acceleration_mm_s2']['rmse'] for r in records],.36,label=label)
    axes[1,1].set(xticks=x,xticklabels=labels,ylabel='Acceleration RMSE (mm/s²)',title='Held-out profiles; skew case is stress only');axes[1,1].tick_params(axis='x',labelrotation=20);axes[1,1].legend(fontsize=8)
    fig.savefig(out/'response-study.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(selected=selected,train_scores=scores,comparison=[r for r in results if r['jerk_density'] in [.05,selected]],output=str(out)),indent=2))


if __name__=='__main__':main()
