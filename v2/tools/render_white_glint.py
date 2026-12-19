"""Full source video, baseline/glint close-ups, complete states and X/Y traces."""
import argparse,json
from pathlib import Path
import av,cv2,numpy as np
from render_boundary_comparisons import Video,sha

COLORS=dict(WHITE_GLINT_MAPPED=(100,230,120),YOLO_CENTER=(45,190,255),NO_OBSERVATION=(70,70,220),OUTER_FULL=(255,180,75),OUTER_LOCAL=(100,230,120),OUTER_RECOVERY=(160,220,80),PSEUDO_MAPPED=(230,135,230))
MANUAL=(0,235,255)
def read(p):return json.loads(p.read_text())
def text(im,s,x,y,size=.55,color=(235,235,235)):cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
def mark(im,point,color,size=18):
    if point is not None:cv2.drawMarker(im,tuple(map(round,point)),color,cv2.MARKER_CROSS,size,2)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--clip',type=int,choices=[2,3,5],required=True);p.add_argument('--output',type=Path);a=p.parse_args();cv2.setNumThreads(1)
    rows=read(a.root/f'clip{a.clip}/observations.json');baseline=read(a.root.parent/f'cam2-pseudo-first-yolo-20261121/replay-baseline/clip{a.clip}/observations.json')
    video=a.root.parent/f'cam2-motion-batch-20261118-2110/clip_{a.clip}/source.mp4';assert sha(video)==read(a.root/f'clip{a.clip}/summary.json')['source_sha256']
    manual={r['frame']:r for r in read(a.root/'summary.json')['manual'] if r['clip']==a.clip};output=a.output or a.root/f'video-clip{a.clip}';output.mkdir(exist_ok=False)
    times=np.array([r['time_s'] for r in rows]);xs=np.rint(240+(times-times[0])/(times[-1]-times[0])*1640).astype(int)
    canvas=np.full((1080,1920,3),24,np.uint8)
    text(canvas,'L1 source',20,655);text(canvas,'White glint source',20,693)
    for i,(r,b) in enumerate(zip(rows,baseline)):
        x1=xs[min(i+1,len(xs)-1)]
        cv2.line(canvas,(xs[i],650),(x1,650),COLORS[b['source']],23)
        cv2.line(canvas,(xs[i],688),(x1,688),COLORS[r['source']],23)
        if r['mapping_outside_empirical_box']:cv2.line(canvas,(xs[i],701),(xs[i],708),(240,240,240),1)
    text(canvas,'White ticks: glint mapping outside development input box. Candidate availability is NOT correctness.',20,733,.6)
    for dim,label,y0,y1 in [(0,'Center X / px',760,875),(1,'Center Y / px',900,1015)]:
        vals=[p[dim] for r,b in zip(rows,baseline) for p in [r['center'],r['raw_glint_center'],b['center']] if p is not None]
        lo,hi=min(vals)-5,max(vals)+5;text(canvas,label,20,y0+24);text(canvas,f'{lo:.1f}..{hi:.1f}',20,y0+47,.45);cv2.rectangle(canvas,(240,y0),(1880,y1),(75,75,75),1)
        for i,(r,b) in enumerate(zip(rows,baseline)):
            for point,color in [(b['center'],(230,135,230)),(r['raw_glint_center'],(255,200,60)),(r['center'],COLORS[r['source']])]:
                if point is not None:cv2.circle(canvas,(xs[i],round(y1-(point[dim]-lo)/(hi-lo)*(y1-y0))),1,color,-1)
        for i,l in manual.items():cv2.drawMarker(canvas,(xs[i],round(y1-(l['center'][dim]-lo)/(hi-lo)*(y1-y0))),MANUAL,cv2.MARKER_CROSS,9,1)
    text(canvas,'Magenta: L1 output | Cyan: RAW lamp glint (not ball center) | Green: mapped glint | Amber: YOLO | Sparse manual: yellow',20,1045,.6)
    text(canvas,'All measurements unqualified. Timing shown is PC feature processing, not CAM2 FPS. Full source frames and PTS retained.',20,1073,.56)
    writer=Video(output/'white-glint-status.mp4')
    for_frame=[0,51,104,199,215,522,651,700,701,766,801,953]
    with av.open(str(video)) as source:
        for i,f in enumerate(source.decode(video=0)):
            r,b=rows[i],baseline[i];assert (f.pts,[f.time_base.numerator,f.time_base.denominator])==(r['pts'],r['time_base'])
            image=f.to_ndarray(format='bgr24');view=canvas.copy();left=image.copy();right=image.copy();fit=b['fit']
            if fit and fit.get('ellipse'):
                e=fit['ellipse'];cv2.ellipse(left,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),(230,135,230),2,cv2.LINE_AA)
            mark(left,b['center'],(230,135,230));mark(right,r['raw_glint_center'],(255,200,60),12);mark(right,r['center'],COLORS[r['source']])
            if r['raw_glint_center'] is not None:
                box=r['glint']['selected']['box'];cv2.rectangle(right,tuple(box[:2]),tuple(box[2:]),(255,200,60),1)
            if i in manual:mark(left,manual[i]['center'],MANUAL);mark(right,manual[i]['center'],MANUAL)
            view[70:610,:960]=cv2.resize(right,(960,540));coarse=r['chosen_coarse'];point=coarse['center'] if coarse else [960,540];cx,cy=np.clip(np.rint(point).astype(int),[110,110],np.array(image.shape[1::-1])-111)
            view[110:550,980:1420]=cv2.resize(left[cy-110:cy+110,cx-110:cx+110],(440,440));view[110:550,1450:1890]=cv2.resize(right[cy-110:cy+110,cx-110:cx+110],(440,440))
            text(view,f'WHITE LAMP GLINT | C{a.clip} F{i:04d} | {times[i]:.3f}s | {r["source"]}',20,35,.8,COLORS[r['source']])
            text(view,'L1 outer/pseudo + YOLO',980,88,.66,(230,135,230));text(view,'Lamp glint + frozen mapping',1450,88,.66,(100,230,120))
            text(view,b['source'],980,577,.6,(230,135,230));text(view,f'PC glint+map: {r["times_ms"]["total"]:.3f} ms',1450,577,.58)
            text(view,f'Glint: {r["glint"]["reason"]} | map extrapolated: {r["mapping_outside_empirical_box"]}',980,607,.5)
            if i in manual:
                l=manual[i];text(view,f'Manual delta: baseline {l["baseline_error_px"]:.3f} / output {l["output_error_px"]:.3f} px',20,630,.58,MANUAL)
            cv2.line(view,(xs[i],635),(xs[i],1020),(245,245,245),2);writer.push(view,times[i],'full_source_clip')
            if i in for_frame:cv2.imwrite(str(output/f'F{i:04d}.jpg'),view)
    export=writer.close();assert export['frames']==len(rows);export['observation_sha256']=sha(a.root/f'clip{a.clip}/observations.json');export['source_sha256']=sha(video)
    (output/'export.json').write_text(json.dumps(export,indent=2)+'\n');print(json.dumps(export),flush=True)

if __name__=='__main__':main()
