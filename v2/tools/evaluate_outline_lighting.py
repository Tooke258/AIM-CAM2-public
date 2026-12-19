"""Analyze matched physically rendered mirror-ball clips without glint measurements."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import subprocess

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from comparison_metrics import describe


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, header, data):
    with path.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(data)


def rim_probes(track, rig):
    k=np.asarray(rig['k'])
    r=rig['radius']
    c=track[:,2:5]-[0,0,.2]
    c[:,1:]*=-1
    phase=2*np.pi*np.arange(48)/48
    result=[]
    for center in c:
        distance=np.linalg.norm(center)
        n=center/distance
        up=np.array([0,1.,0])
        side=np.cross(up,n)
        angle=np.arcsin(r/distance)
        ray=np.cos(angle)*n+np.sin(angle)*(np.cos(phase)[:,None]*side+np.sin(phase)[:,None]*up)
        xy=(ray@k.T)[:,:2]/ray[:,2,None]
        tangent=np.roll(xy,-1,axis=0)-np.roll(xy,1,axis=0)
        normal=np.column_stack([tangent[:,1],-tangent[:,0]])
        normal/=np.linalg.norm(normal,axis=1,keepdims=True)
        result.append((xy,normal))
    return result


def contrast(gray, probe):
    xy,n=probe
    def sample(sign):
        maps=(xy[None,:,:]+sign*np.array([1.75,2.5,3.25])[:,None,None]*n[None,:,:]).astype(np.float32)
        return cv2.remap(gray.astype(np.float32),maps[:,:,0],maps[:,:,1],cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).mean(axis=0)
    delta=abs(sample(1)-sample(-1))
    return float(np.median(delta)),float(np.mean(delta<8))


def measure_inputs(folder, frames, probes):
    names=('render_luma','sensor_stress')
    fps=30
    writers={n:cv2.VideoWriter(str(folder/(n+'.mkv')),cv2.VideoWriter_fourcc(*'FFV1'),fps,(800,600)) for n in names}
    if not all(w.isOpened() for w in writers.values()):
        raise RuntimeError('Unable to create replay video')
    rng=np.random.default_rng(258)
    scores={n:[] for n in names}
    for i,path in enumerate(frames):
        im=cv2.imread(str(path))
        if im is None or im.shape!=(600,800,3):
            raise RuntimeError(f'Invalid render: {path}')
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        stress=np.clip(np.rint(cv2.GaussianBlur(gray,(5,5),.6).astype(float)+rng.normal(0,1.5,gray.shape)),0,255).astype(np.uint8)
        rb,g=stress>>3,stress>>2
        replay=dict(render_luma=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR),
                    sensor_stress=np.stack(((rb<<3)|(rb>>2),(g<<2)|(g>>4),(rb<<3)|(rb>>2)),axis=-1))
        for name,image in replay.items():
            writers[name].write(image)
            scores[name].append(contrast(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),probes[i]))
    for w in writers.values():
        w.release()
    return scores


def longest_gap(valid):
    run=peak=0
    for b in valid:
        run=0 if b else run+1
        peak=max(peak,run)
    return peak


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('output','truth','camera','track-rig','native','probe'):
        p.add_argument('--'+name,type=lambda p:Path(p).resolve(),required=True)
    a=p.parse_args()
    out=a.output
    render=json.loads((out/'render.json').read_text())
    track=np.loadtxt(a.truth,encoding='utf-8-sig')[:render['frames']]
    rig=json.loads(a.camera.read_text())
    cfg=json.loads(a.track_rig.read_text())
    theta=-math.pi/4
    s=(track[:,[2,4]]-cfg['pivot_m'])@np.array([math.cos(theta),math.sin(theta)])
    stamps=np.arange(len(s))*3000+90000
    write_csv(out/'truth.csv',['frame','s_m','theta_rad'],zip(range(len(s)),s,np.full(len(s),theta)))
    write_csv(out/'ticks.csv',['frame_index','frame_id','timestamp_ticks'],zip(range(len(s)),range(len(s)),stamps))
    count=round(theta*4000/(2*np.pi))
    write_csv(out/'encoder.csv',['timestamp_ticks','count','homed','direction_valid'],
              [(t,count,1,1) for t in stamps])
    (out/'timing.json').write_text(json.dumps(dict(format_version=1,profile_id='lights-off-render',
        tick_hz=90000,nominal_fps=30,event='vsync_rising',exposure_mapping_status='unknown',synthetic_only=1)))
    probes=rim_probes(track,rig)
    result={}
    results_plot={}
    for name in render['case_definitions']:
        folder=out/name
        frames=sorted((folder/'frames').glob('*.png'))
        assert len(frames)==len(s)
        scores=measure_inputs(folder,frames,probes)
        results_plot[name]={}
        result[name]={}
        for condition,contrast_rows in scores.items():
            dest=folder/condition
            dest.mkdir(exist_ok=True)
            video=folder/(condition+'.mkv')
            subprocess.run([str(a.native),'--input',str(video),'--rig',str(a.camera),'--output',str(dest),
                '--track-rig',str(a.track_rig),'--encoder',str(out/'encoder.csv'),'--timestamps',str(out/'ticks.csv'),
                '--timing-profile',str(out/'timing.json'),'--glint-color','green','--outline-standalone'],check=True)
            subprocess.run([str(a.probe),str(video),str(a.track_rig),str(out/'truth.csv'),str(rig['radius']),name,
                str(dest/'probe.csv'),str(dest/'curve.csv'),str(a.camera)],check=True)
            states=rows(dest/'rail_state.csv')
            probe=rows(dest/'probe.csv')
            assert len(states)==len(probe)==len(s)
            assert all(r['observation_source']!='glint' for r in states)
            used=np.array([r['observation_used']=='1' for r in states])
            valid=np.array([r['state']=='valid' for r in states])
            errors=[abs(float(states[i]['s_observed_m'])-s[i])*1000 for i in np.flatnonzero(used)]
            global_ok=np.array([r['global_status']=='accepted' for r in probe])
            global_errors=[abs(float(probe[i]['global_s_m'])-s[i])*1000 for i in np.flatnonzero(global_ok)]
            local_ok=np.array([r['local_status']=='accepted' for r in probe])
            edge=np.array(contrast_rows)
            by_frame=defaultdict(list)
            for r in rows(dest/'curve.csv'):
                by_frame[int(r['frame'])].append(r)
            peak=[]
            at_truth=[]
            for i in range(len(s)):
                c=by_frame[i]
                peak.append(max((float(r['score']) for r in c),default=0.))
                at_truth.append(float(min(c,key=lambda r:abs(float(r['offset_mm'])))['support']) if c else 0.)
            parts=[]
            for ids in np.array_split(np.arange(len(s)),4):
                parts.append(dict(frames=[int(ids[0]),int(ids[-1])],
                    s_mm=[float(s[ids[0]]*1000),float(s[ids[-1]]*1000)],
                    tracker_updates=int(used[ids].sum()),local_probe_accepts=int(local_ok[ids].sum()),
                    weak_rim_fraction=float(np.median(edge[ids,1]))))
            r=result[name][condition]=dict(frames=len(s),outline_updates=int(used.sum()),state_valid=int(valid.sum()),
                longest_observation_gap_frames=longest_gap(used),first_update=int(np.flatnonzero(used)[0]) if used.any() else None,
                position_error_mm=describe(errors),position_errors_over_2mm=sum(float(e)>2 for e in errors),
                global_status=dict(Counter(r['global_status'] for r in probe)),
                global_position_error_mm=describe(global_errors),global_errors_over_2mm=sum(float(e)>2 for e in global_errors),
                local_status=dict(Counter(r['local_status'] for r in probe)),median_peak=float(np.median(peak)),
                median_support_at_truth=float(np.median(at_truth)),median_rim_contrast=float(np.median(edge[:,0])),
                median_weak_rim_fraction=float(np.median(edge[:,1])),
                weak_rim_fraction_local_accepted=float(np.median(edge[local_ok,1])) if local_ok.any() else None,
                weak_rim_fraction_local_rejected=float(np.median(edge[~local_ok,1])) if (~local_ok).any() else None,
                quarters=parts)
            results_plot[name][condition]=(used,edge,peak,local_ok)
            print(name,condition,r['outline_updates'],r['local_status'],flush=True)
    summary=dict(render=render,condition_notes={
        'render_luma':'Original rendered luma, repeated in BGR channels so green detector cannot provide observations.',
        'sensor_stress':'0.6 px blur, 1.5 gray-level independent Gaussian noise and RGB565 quantization; not a calibrated camera.'},
        rim_contrast='48 probes at analytic truth contour, mean samples on each side at 1.75, 2.5, 3.25 px; weak = delta <8/255.',
        results=result)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    figure,axes=plt.subplots(3,1,figsize=(12,7),sharex=True,layout='constrained')
    for name,pair in results_plot.items():
        used,edge,peak,local=pair['render_luma']
        axes[0].plot(s*1000,edge[:,1],label=name)
        axes[1].plot(s*1000,peak,label=name)
    used=np.array([results_plot[n]['render_luma'][0] for n in results_plot])
    for i,(name,pair) in enumerate(results_plot.items()):
        ok=pair['render_luma'][0]
        axes[2].scatter(s[ok]*1000,np.full(int(ok.sum()),i),marker='|',s=70)
    axes[2].set(yticks=range(len(used)),yticklabels=list(results_plot),xlabel='True along-rail position (mm)',ylabel='Updates')
    axes[0].set(ylabel='Weak rim fraction',title='Mirror ball with active LEDs removed: contour evidence and updates')
    axes[0].legend(ncol=3,fontsize=8)
    axes[1].set(ylabel='Peak score near truth')
    axes[1].axhline(.43,color='gray',ls='--')
    for ax in axes:ax.grid(alpha=.18)
    figure.savefig(out/'outline-lighting.png',dpi=150)
    plt.close(figure)


if __name__=='__main__':
    main()
