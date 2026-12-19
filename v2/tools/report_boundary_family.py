"""Archive a frozen four-clip boundary experiment; metrics are not accuracy truth."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import av
import cv2
import numpy as np


def curve(rows,i):
    a,b,c=rows[i-1:i+2];u=c['time_s']-b['time_s'];v=b['time_s']-a['time_s']
    return float(np.linalg.norm(np.asarray(b['center'])-(u*np.asarray(a['center'])+v*np.asarray(c['center']))/(u+v)))


def compare_video(root,clip,tracks):
    output=av.open(str(root/f'clip-{clip}-comparison.mp4'),'w');stream=output.add_stream('libx264',rate=30)
    stream.width=960;stream.height=544;stream.pix_fmt='yuv420p';stream.options={'crf':'18','preset':'fast'}
    clock=Fraction(1,90000);stream.time_base=clock;stream.codec_context.time_base=clock;last=np.array([960,540])
    with av.open(str(root.parent/f'clip_{clip}'/'source.mp4')) as src:
        for i,f in enumerate(src.decode(video=0)):
            im=f.to_ndarray(format='bgr24');canvas=np.zeros((544,960,3),np.uint8)
            cs=tracks['guarded'][i]['coarse_candidates']
            if cs:last=np.asarray(cs[0]['center'])
            x,y=np.clip(np.rint(last).astype(int),[112,112],[im.shape[1]-113,im.shape[0]-113]);origin=np.array([x-112,y-112])
            for j,(name,rows) in enumerate(tracks.items()):
                r=rows[i];patch=im[y-112:y+112,x-112:x+112].copy();e=r['support_ellipse']
                if r['center']:
                    center=tuple(map(round,np.asarray(r['center'])-origin))
                    if e:cv2.ellipse(patch,(tuple(np.asarray(e['center'])-origin),tuple(e['diameters']),e['angle_deg']),(0,220,255),1,cv2.LINE_AA)
                    else:cv2.circle(patch,center,round(r['support_ring_radius']),(0,220,255),1,cv2.LINE_AA)
                    cv2.drawMarker(patch,center,(0,255,0),cv2.MARKER_CROSS,12,1)
                canvas[64:,j*480:(j+1)*480]=cv2.resize(patch,(480,480))
                cv2.putText(canvas,f'{name} | frame {i} | '+('candidate' if r['center'] else 'NO FIT'),(j*480+8,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(230,230,230),1,cv2.LINE_AA)
            cv2.putText(canvas,'Unverified boundaries | shared YOLO crop | original PTS | no smoothing',(8,53),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,210,255),1,cv2.LINE_AA)
            frame=av.VideoFrame.from_ndarray(canvas,format='bgr24');frame.time_base=clock;frame.pts=round(tracks['guarded'][i]['time_s']*90000)
            for p in stream.encode(frame):output.mux(p)
    for p in stream.encode():output.mux(p)
    output.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--compare-clip',type=int,default=4);a=p.parse_args()
    freeze=json.loads((a.batch/'algorithm-freeze.json').read_text())
    for entry in freeze['sources']:
        if hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('Frozen implementation changed: '+entry['path'])
    a.output.mkdir(parents=True,exist_ok=False);all_tracks={};summaries=[]
    for clip in [2,3,4,5]:
        tracks={}
        for name in ['guarded','family']:
            folder=f'{name}-validation' if clip>=4 else 'guarded-bounded' if name=='guarded' else 'family-development'
            data=json.loads((a.batch/f'clip_{clip}'/folder/'bearing.json').read_text());tracks[name]=data['frames']
        n=len(tracks['guarded'])
        if n!=len(tracks['family']):raise ValueError('Incomplete pair')
        for x,y in zip(*tracks.values()):
            if (x['pts'],x['time_base'])!=(y['pts'],y['time_base']):raise ValueError('Different source timestamps')
        pairs=[i for i in range(1,n) if all(rs[i-1]['center'] and rs[i]['center'] for rs in tracks.values())]
        triples=[i for i in range(1,n-1) if all(all(r['center'] for r in rs[i-1:i+2]) for rs in tracks.values())]
        row=dict(clip=clip,role='validation' if clip>=4 else 'development',frames=n,
                 common_adjacent_pairs=len(pairs),common_triplets=len(triples),no_absolute_truth=True)
        for name,rs in tracks.items():
            dr=[abs(rs[i]['support_ring_radius']-rs[i-1]['support_ring_radius']) for i in pairs]
            cv=[curve(rs,i) for i in triples];run=longest=0
            for r in rs:run=0 if r['center'] else run+1;longest=max(run,longest)
            row[name]=dict(supported=sum(r['center'] is not None for r in rs),
                radius_step_p95_px=float(np.quantile(dr,.95)),radius_jumps_over_3px=sum(v>3 for v in dr),
                common_triplet_curve_p95_px=float(np.quantile(cv,.95)),longest_missing_frames=longest,
                refinement_p95_ms=float(np.quantile([r['refinement_ms'] for r in rs],.95)))
            fields=['frame','time_s','pts','time_base','center','support_ring_radius','support_ellipse','center_source','center_quality','tracking_path','refinement_ms']
            (a.output/f'clip-{clip}-{name}.json').write_text(json.dumps([dict((k,r[k]) for k in fields) for r in rs],indent=2)+'\n')
        common=[np.linalg.norm(np.asarray(x['center'])-y['center']) for x,y in zip(*tracks.values()) if x['center'] and y['center']]
        row['method_center_difference_p95_px']=float(np.quantile(common,.95));summaries.append(row);all_tracks[clip]=tracks
        print(json.dumps(row),flush=True)
    summary=dict(clips=summaries,freeze_verified=True,absolute_accuracy_measured=False,
                 radius_jump_threshold_px=3,curvature='center residual from time-weighted neighboring centers on common valid triplets; includes real acceleration',
                 timings='PC CPU refinement only; excludes GPU detector, decode, encode, capture and transport',
                 timestamp_reference='MP4 presentation timestamps, not exposure',
                 deployment='experimental opt-in PC replay; no board app replacement')
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for name in ['split.json','media-audit.json','algorithm-freeze.json']:shutil.copy2(a.batch/name,a.output/name)
    shutil.copytree(a.batch/'frozen-source',a.output/'sources');shutil.copytree(a.batch/'static-regression',a.output/'static-regression')
    compare_video(a.output,a.compare_clip,all_tracks[a.compare_clip])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,2,figsize=(13,10),sharey='col')
    for j,(clip,tracks) in enumerate(all_tracks.items()):
        for name,rs in tracks.items():
            t=[r['time_s'] for r in rs];r=[v['support_ring_radius'] if v['center'] else np.nan for v in rs]
            yy=[v['center'][1] if v['center'] else np.nan for v in rs]
            axes[j,0].plot(t,r,label=name,linewidth=.7);axes[j,1].plot(t,yy,label=name,linewidth=.7)
        for ax in axes[j]:ax.grid(alpha=.2);ax.set_xlabel('MP4 PTS time (s)');ax.set_title(f'Clip {clip} '+('validation' if clip>=4 else 'development'))
        axes[j,0].set_ylabel('Support radius (px)');axes[j,1].set_ylabel('Center y (px)')
    axes[0,0].legend();axes[0,1].legend();fig.suptitle('Unverified image boundaries; raw centers; missing frames remain gaps')
    fig.tight_layout();fig.savefig(a.output/'boundary-traces.png',dpi=150);plt.close(fig)


if __name__=='__main__':main()
