"""Full-frame/PTS comparison of identical contour refinement after two ROI paths."""
import argparse,json
from pathlib import Path
import av,cv2,numpy as np
from render_boundary_comparisons import Video,sha

def read(p):return json.loads(p.read_text())
def txt(im,s,x,y,size=.55,col=(230,230,230)):cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,col,1,cv2.LINE_AA)
def paint(im,row,col):
    ref=row['reference']
    if ref.get('valid'):
        xx=np.linspace(*ref['x_coverage'],150)
        for edge in ['top','bottom']:
            pts=np.column_stack([xx,np.polyval(ref[edge]['coefficients'],xx)]).round().astype(np.int32);cv2.polylines(im,[pts],False,(75,150,75),1,cv2.LINE_AA)
    if row['chosen_coarse']:
        b=row['chosen_coarse']['box'];cv2.rectangle(im,tuple(map(round,b[:2])),tuple(map(round,b[2:])),(125,125,125),1)
        cv2.circle(im,tuple(map(round,row['coarse_center'])),3,(230,230,230),1)
    if row['ellipse']:
        e=row['ellipse'];cv2.ellipse(im,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),col,2,cv2.LINE_AA)
        cv2.drawMarker(im,tuple(map(round,row['center'])),col,cv2.MARKER_CROSS,18,2)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['source-root','replay','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--zoom-stress',action='store_true');a=p.parse_args();cv2.setNumThreads(1)
    base=read(a.replay/'baseline/observations.json');new=read(a.replay/'candidate/observations.json');video=a.source_root/'source.mp4'
    assert len(base)==len(new)==read(a.source_root/'media.json')['decoded_frames'] and sha(video)==read(a.replay/'frozen.json')['source_sha256']
    a.output.mkdir(exist_ok=False);times=np.array([r['time_s'] for r in base]);xs=np.rint(240+(times-times[0])/(times[-1]-times[0])*1640).astype(int)
    cols=[(245,205,60),(45,190,255)];canvas=np.full((1080,1920,3),22,np.uint8)
    for rows,y,label,col in [(base,690,'Dual YOLO + outline',cols[0]),(new,728,'Crop YOLO + outline',cols[1])]:
        txt(canvas,label,12,y+6,.5)
        for i,r in enumerate(rows):
            c=col if r['center'] is not None else (65,65,150)
            cv2.rectangle(canvas,(xs[i],y-10),(max(xs[i]+1,xs[min(i+1,len(xs)-1)]),y+10),c,-1)
    for dim,label,y0,y1 in [(0,'Fine center X / px',770,880),(1,'Fine center Y / px',910,1020)]:
        values=[r['center'][dim] for rows in [base,new] for r in rows if r['center'] is not None];lo,hi=(min(values)-5,max(values)+5) if values else (0,1)
        txt(canvas,label,12,y0+25);txt(canvas,f'{lo:.1f}..{hi:.1f}',12,y0+50,.45);cv2.rectangle(canvas,(240,y0),(1880,y1),(70,70,70),1)
        for rows,col in zip([base,new],cols):
            for x,r in zip(xs,rows):
                if r['center'] is not None:cv2.circle(canvas,(x,round(y1-(r['center'][dim]-lo)/(hi-lo)*(y1-y0))),1,col,-1)
    txt(canvas,'Cyan: two YOLO inputs + original contour baseline | Amber: one crop320 + SAME contour baseline | White ring: coarse box center.',20,1047,.55)
    txt(canvas,'Circle-first / ellipse fallback / original scale gates. No glint or pseudo route. Fine missing stays missing; no calibrated accuracy claim.',20,1075,.55)
    writer=Video(a.output/'roi-outline-baseline-status.mp4');snap={0,len(base)//4,len(base)//2,3*len(base)//4,len(base)-1}
    snap.update([i for i,(b,n) in enumerate(zip(base,new)) if (b['center'] is None)!=(n['center'] is None)][:8])
    differences=[(i,np.linalg.norm(np.asarray(b['center'])-n['center'])) for i,(b,n) in enumerate(zip(base,new)) if b['center'] is not None and n['center'] is not None]
    snap.update(i for i,_ in sorted(differences,key=lambda v:-v[1])[:4])
    with av.open(str(video)) as c:
        for i,f in enumerate(c.decode(video=0)):
            b,n=base[i],new[i];assert (f.pts,[f.time_base.numerator,f.time_base.denominator])==(b['pts'],b['time_base'])==(n['pts'],n['time_base'])
            raw=f.to_ndarray(format='bgr24');view=canvas.copy();guide=n['chosen_coarse'] or b['chosen_coarse']
            for j,(r,col) in enumerate(zip([b,n],cols)):
                marked=raw.copy();paint(marked,r,col);view[70:610,j*960:(j+1)*960]=cv2.resize(marked,(960,540))
                if guide:
                    bb=guide['box'];cx,cy=(np.asarray(bb[:2])+bb[2:])/2;rad=max(70,.8*max(bb[2]-bb[0],bb[3]-bb[1]))
                    x0,y0=np.maximum(0,np.floor([cx-rad,cy-rad]).astype(int));x1,y1=np.minimum([marked.shape[1],marked.shape[0]],np.ceil([cx+rad,cy+rad]).astype(int))
                    view[350:590,j*960+690:j*960+930]=cv2.resize(marked[y0:y1,x0:x1],(240,240));txt(view,'Same source crop',j*960+690,341,.45)
                txt(view,f'{r["source"]} | {r["reason"]}',j*960+15,632,.45,col)
                txt(view,f'Fine: '+('none' if r['center'] is None else f'{r["center"][0]:.2f}, {r["center"][1]:.2f}')+f' | contour {r["refinement_ms"]:.2f} ms | scale reference: {r["reference"]["valid"]}',j*960+15,655,.43)
            txt(view,f'ROI + OUTER-CONTOUR BASELINE | F{i:04d} | {times[i]:.3f}s'+(' | ZOOM STRESS' if a.zoom_stress else ''),20,31,.73)
            txt(view,'Two YOLO inputs -> ROI -> circle / ellipse refinement',20,59,.58,cols[0]);txt(view,'One crop320 -> ROI -> same circle / ellipse refinement',980,59,.58,cols[1])
            cv2.line(view,(xs[i],675),(xs[i],1025),(245,245,245),2);writer.push(view,times[i],'full_source')
            if i in snap:cv2.imwrite(str(a.output/f'F{i:04d}.jpg'),view)
    export=writer.close();assert export['frames']==len(base)
    export.update(source_sha256=sha(video),baseline_sha256=sha(a.replay/'baseline/observations.json'),candidate_sha256=sha(a.replay/'candidate/observations.json'),contour_baseline_only=True,glint_used=False,pseudo_used=False)
    (a.output/'export.json').write_text(json.dumps(export,indent=2)+'\n');print(json.dumps(export),flush=True)

if __name__=='__main__':main()
