"""Whole-clip three-way pseudo comparison with full status and center traces."""
import argparse
import json
from pathlib import Path
import av
import cv2
import numpy as np
from render_boundary_comparisons import Video
from replay_bearing_output import sha

METHODS=['full','gradient','profile']
COLORS=dict(full=(90,195,255),gradient=(125,230,125),profile=(225,150,240))


def text(img,s,x,y,size=.55,color=(235,235,235)):
    cv2.putText(img,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['video','replay','upstream','pairs','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--clip',type=int,default=5);a=p.parse_args();cv2.setNumThreads(1)
    rows=json.loads((a.replay/'observations.json').read_text());meta=json.loads((a.replay/'summary.json').read_text());base=json.loads((a.upstream/'observations.json').read_text())
    if sha(a.video)!=meta['source_sha256'] or len(base)!=len(rows):raise ValueError('Replay mismatch')
    a.output.mkdir(parents=True,exist_ok=False)
    manual={r['frame']:r for r in json.loads(a.pairs.read_text())['records'] if r['clip']==a.clip and r['pair_available']}
    canvas=np.full((1080,1920,3),(24,22,19),np.uint8);times=np.array([r['time_s'] for r in rows]);xs=np.rint(240+(times-times[0])/(times[-1]-times[0])*1640).astype(int)
    text(canvas,'ORANGE: full search | GREEN: gradient continuation | PURPLE: profile registration',22,635,.7)
    text(canvas,'Ellipses = observed pseudo; crosses = mapped image reference. All angles remain UNQUALIFIED.',22,1065,.65)
    for method,y in zip(METHODS,[662,699,736]):
        text(canvas,method+' available',22,y+20)
        for i,r in enumerate(rows):cv2.line(canvas,(xs[i],y+12),(xs[i+1] if i+1<len(rows) else 1880,y+12),COLORS[method] if r[method]['fit'] else (60,60,100),21)
    text(canvas,'Direct + gradient',22,792)
    for i,r in enumerate(rows):
        color=(100,220,100) if base[i]['center'] is not None else COLORS['gradient'] if r['gradient']['fit'] else (60,60,100)
        cv2.line(canvas,(xs[i],783),(xs[i+1] if i+1<len(rows) else 1880,783),color,21)
    for dim,label,y0,y1 in [(0,'Mapped X / px',825,909),(1,'Mapped Y / px',938,1021)]:
        values=[r[m]['mapped_center'][dim] for r in rows for m in METHODS if r[m]['mapped_center'] is not None];lo,hi=min(values),max(values);pad=max(4,.08*(hi-lo));lo-=pad;hi+=pad
        text(canvas,label,22,y0+25);text(canvas,f'{lo:.1f}..{hi:.1f}',22,y0+49,.45);cv2.rectangle(canvas,(240,y0),(1880,y1),(80,75,65),1)
        for method in METHODS:
            for i,r in enumerate(rows):
                c=r[method]['mapped_center']
                if c is not None:cv2.circle(canvas,(xs[i],round(y1-(c[dim]-lo)/(hi-lo)*(y1-y0))),1,COLORS[method],-1)
    writer=Video(a.output/'pseudo-continuation-status.mp4');keyframes={51,199,215,651,670,801,953}
    with av.open(str(a.video)) as source:
        for i,frame in enumerate(source.decode(video=0)):
            r=rows[i]
            if (frame.pts,[frame.time_base.numerator,frame.time_base.denominator])!=(r['pts'],r['time_base']):raise ValueError('Render PTS mismatch')
            image=frame.to_ndarray(format='bgr24');view=canvas.copy();text(view,f'RESEARCH | clip {a.clip} F{i:04d} | source {r["time_s"]:.3f}s | NOT an installed/default tracker',22,35,.8)
            target=base[i].get('chosen_coarse')
            centers=[base[i].get('center')]+[r[m]['fit']['center'] if r[m]['fit'] else None for m in METHODS]
            center=target['center'] if target else next((c for c in centers if c is not None),[960,540])
            cx,cy=np.clip(np.rint(center).astype(int),[100,100],np.array(image.shape[1::-1])-101)
            whole=image.copy()
            for method in METHODS:
                v=r[method]
                if v['fit']:
                    e=v['fit']['ellipse'];cv2.ellipse(whole,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),COLORS[method],2,cv2.LINE_AA)
                    cv2.drawMarker(whole,tuple(map(round,v['mapped_center'])),COLORS[method],cv2.MARKER_CROSS,18,2)
            view[70:610,:960]=cv2.resize(whole,(960,540))
            for method,x in zip(METHODS,[980,1290,1600]):
                v=r[method];marked=image.copy();color=COLORS[method]
                if v['fit']:
                    e=v['fit']['ellipse'];cv2.ellipse(marked,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),color,1,cv2.LINE_AA)
                    cv2.drawMarker(marked,tuple(map(round,v['mapped_center'])),color,cv2.MARKER_CROSS,13,1)
                if i in manual:
                    e=manual[i]['outer_ellipse'];cv2.ellipse(marked,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),(255,230,80),1,cv2.LINE_AA)
                view[100:400,x:x+300]=cv2.resize(marked[cy-100:cy+100,cx-100:cx+100],(300,300))
                text(view,method,x,82,.62,color);text(view,'source: '+v['detail']['source'],x,432,.49,color)
                text(view,f'Search PC: {v["detail"]["search_ms"]:.2f} ms',x,460,.45)
                text(view,'mapping extrap: '+str(v['mapping_outside_empirical_box']),x,488,.42)
                if i in manual and v['mapped_center'] is not None:
                    delta=np.linalg.norm(np.asarray(v['mapped_center'])-manual[i]['outer_ellipse']['center']);text(view,f'Manual delta: {delta:.3f}px',x,518,.47,(255,230,80))
                reason=v['detail']['reason']
                for j in range(0,len(reason),29):text(view,reason[j:j+29],x,552+j//29*23,.4)
            cv2.line(view,(xs[i],648),(xs[i],1028),(250,250,250),2)
            writer.push(view,r['time_s'],'full_source_clip')
            if i in keyframes:cv2.imwrite(str(a.output/f'F{i:04d}.jpg'),view)
    result=writer.close();(a.output/'export.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
