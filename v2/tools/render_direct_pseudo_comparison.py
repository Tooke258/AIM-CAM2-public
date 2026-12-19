"""Synchronized three-policy replay with full-clip state and X/Y trajectories."""
import argparse
import json
from pathlib import Path
import av
import cv2
import numpy as np
from render_boundary_comparisons import Video,sha

NAMES=['baseline','local-pseudo','pseudo-only']
TITLES=['L1: outer-first control','L1: bootstrap then local -> pseudo','Pseudo only: no outer search']
SOURCE_COLORS=dict(OUTER_LOCAL=(100,230,120),OUTER_FULL=(255,180,75),OUTER_RECOVERY=(160,220,80),PSEUDO_MAPPED=(230,135,230),YOLO_CENTER=(45,190,255),COARSE_ONLY=(45,190,255),NO_OBSERVATION=(70,70,220))
LINE_COLORS=[(100,230,120),(230,135,230),(50,180,255)]
def read(p):return json.loads(p.read_text())
def text(im,s,x,y,size=.5,color=(235,235,235)):cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--clip',type=int,choices=[2,3,5],required=True)
    p.add_argument('--policies',nargs=3,default=NAMES);p.add_argument('--titles',nargs=3,default=TITLES)
    p.add_argument('--output',type=Path);a=p.parse_args();cv2.setNumThreads(1)
    names=a.policies
    rows={n:read(a.root/f'replay-{n}/clip{a.clip}/observations.json') for n in names}
    video=a.root.parent/f'cam2-motion-batch-20261118-2110/clip_{a.clip}/source.mp4'
    assert all(sha(video)==read(a.root/f'replay-{n}/clip{a.clip}/summary.json')['source_sha256'] for n in names)
    manual={r['frame']:r['center'] for r in read(a.root.parent/'cam2-quality-latency-20261120/manual-labels.json') if r['clip']==a.clip}
    output=a.output or a.root/f'comparison-clip{a.clip}';output.mkdir(exist_ok=False)
    times=np.asarray([r['time_s'] for r in rows['baseline']]);xs=np.rint(240+(times-times[0])/(times[-1]-times[0])*1640).astype(int)
    canvas=np.full((1080,1920,3),24,np.uint8)
    text(canvas,'CURRENT PIXELS ONLY | outer=blue/green, pseudo=purple, YOLO box-center=amber; white ticks: mapping outside empirical domain',20,785,.57)
    for j,name in enumerate(names):
        y=806+j*25;text(canvas,name,20,y+6,.5)
        for i,r in enumerate(rows[name]):
            cv2.line(canvas,(xs[i],y),(xs[min(i+1,len(xs)-1)],y),SOURCE_COLORS[r['source']],15)
            if r['fit'] and r['fit'].get('mapping_outside_empirical_box'):cv2.line(canvas,(xs[i],y+8),(xs[i],y+12),(240,240,240),1)
    for dim,label,y0,y1 in [(0,'Center X / px',895,956),(1,'Center Y / px',974,1035)]:
        vals=[r['center'][dim] for name in names for r in rows[name] if r['center'] is not None]+[p[dim] for p in manual.values()]
        lo,hi=min(vals)-5,max(vals)+5;text(canvas,label,20,y0+20);text(canvas,f'{lo:.1f}..{hi:.1f}',20,y0+42,.45)
        cv2.rectangle(canvas,(240,y0),(1880,y1),(75,75,75),1)
        for j,name in enumerate(names):
            for i,r in enumerate(rows[name]):
                if r['center'] is not None:cv2.circle(canvas,(xs[i],round(y1-(r['center'][dim]-lo)/(hi-lo)*(y1-y0))),1,LINE_COLORS[j],-1)
        for i,point in manual.items():cv2.drawMarker(canvas,(xs[i],round(y1-(point[dim]-lo)/(hi-lo)*(y1-y0))),(255,225,70),cv2.MARKER_CROSS,9,1)
    text(canvas,'Full sequence state and trajectories | Timing: PC replay, NOT board FPS | Sparse manual labels only | All measurement flags false',20,1064,.57)
    writer=Video(output/'direct-pseudo-comparison.mp4')
    with av.open(str(video)) as source:
        for i,f in enumerate(source.decode(video=0)):
            image=f.to_ndarray(format='bgr24');view=canvas.copy()
            text(view,f'TRACKING ROUTING COMPARISON | clip {a.clip} | F{i:04d} | {times[i]:.3f}s',20,30,.8)
            for j,name in enumerate(names):
                r=rows[name][i];assert (f.pts,[f.time_base.numerator,f.time_base.denominator])==(r['pts'],r['time_base'])
                marked=image.copy();fit=r['fit'];color=SOURCE_COLORS[r['source']];left=j*640
                text(view,a.titles[j],left+12,65,.6,LINE_COLORS[j])
                for e,c in [(fit.get('ellipse') if fit else None,color),(fit.get('observed_pseudo_ellipse') if fit else None,(45,180,255))]:
                    if e:cv2.ellipse(marked,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),c,2,cv2.LINE_AA)
                if r['center'] is not None:cv2.drawMarker(marked,tuple(map(round,r['center'])),color,cv2.MARKER_CROSS,18,2)
                if r['source']=='YOLO_CENTER':
                    box=r['fit']['detector_box_xyxy'];cv2.rectangle(marked,tuple(map(round,box[:2])),tuple(map(round,box[2:])),color,2)
                if i in manual:cv2.drawMarker(marked,tuple(map(round,manual[i])),(255,225,70),cv2.MARKER_CROSS,20,2)
                view[80:440,left:left+640]=cv2.resize(marked,(640,360))
                coarse=r['chosen_coarse'];point=coarse['center'] if coarse else r['center'] if r['center'] is not None else [960,540]
                cx,cy=np.clip(np.rint(point).astype(int),[110,110],np.array(image.shape[1::-1])-111)
                view[465:745,left+12:left+292]=cv2.resize(marked[cy-110:cy+110,cx-110:cx+110],(280,280))
                reason=r['attempts'].get('local',{}).get('reason','disabled')
                extrap=bool(fit and fit.get('mapping_outside_empirical_box'))
                pseudo_detail=r['attempts'].get('pseudo',r['attempts'].get('pseudo_local',{}))
                values=[r['source'],f'Full called: {"full" in r["attempts"]}',f'Pseudo: {pseudo_detail.get("search_source","not called")}',f'Map extrapolated: {extrap}',f'CPU/ref: {r["times_ms"]["cpu_total_ms"]:.1f} ms',f'Q: {r.get("observation_quality","unqualified")}',f'Full: {r["times_ms"]["full_ms"]:.1f} ms',f'Pseudo: {r["times_ms"]["pseudo_ms"]:.1f} ms']
                for k,s in enumerate(values):text(view,s,left+305,485+k*28,.46,color if k==0 else (235,235,235))
                if i in manual:
                    err=f'{np.linalg.norm(np.asarray(r["center"])-manual[i]):.3f} px' if r['center'] is not None else 'NO OUTPUT'
                    text(view,'Manual: '+err,left+305,724,.47,(255,225,70))
                else:text(view,'No manual truth here',left+305,724,.45)
            cv2.line(view,(xs[i],791),(xs[i],1042),(245,245,245),2)
            writer.push(view,times[i],'full_source_clip')
            if i in [0,51,199,215,651,670,801,953]:cv2.imwrite(str(output/f'F{i:04d}.jpg'),view)
    info=writer.close();assert info['frames']==len(rows['baseline'])
    info['source_sha256']=sha(video);info['observation_sha256']={n:sha(a.root/f'replay-{n}/clip{a.clip}/observations.json') for n in names}
    (output/'export.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info),flush=True)

if __name__=='__main__':main()
