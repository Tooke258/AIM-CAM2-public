"""Complete same-frame baseline/YOLO-ROI replay; raw glints, no center claims."""
import argparse,json
from pathlib import Path
import av,cv2,numpy as np
from render_boundary_comparisons import Video,sha

def read(p):return json.loads(p.read_text())
def txt(im,s,x,y,size=.55,color=(230,230,230)):cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
def paint(im,row,color):
    for c in row.get('scene_eligible_candidates',row['eligible_candidates']):
        if c['confidence']>=.35:
            b=c['box'];cv2.rectangle(im,tuple(map(round,b[:2])),tuple(map(round,b[2:])),(90,90,180),1)
    if row['chosen_coarse']:
        b=row['chosen_coarse']['box'];cv2.rectangle(im,tuple(map(round,b[:2])),tuple(map(round,b[2:])),color,2)
        cv2.circle(im,tuple(map(round,row['coarse_center'])),3,(230,230,230),1)
    if row['raw_glint_center'] is not None:cv2.drawMarker(im,tuple(map(round,row['raw_glint_center'])),(220,90,230) if row.get('support_quality',{}).get('warnings') else color,cv2.MARKER_CROSS,18,2)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['source-root','baseline','candidate','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--baseline-label',default='Baseline: full320 + band320')
    p.add_argument('--candidate-label',default='One crop320 + current-glint gate')
    p.add_argument('--zoom-stress',action='store_true');p.add_argument('--rejected-prefix-frames',type=int,default=0);p.add_argument('--context-label');a=p.parse_args();cv2.setNumThreads(1)
    base=read(a.baseline/'observations.json');new=read(a.candidate/'observations.json');video=a.source_root/'source.mp4'
    assert len(base)==len(new)==read(a.source_root/'media.json')['decoded_frames']
    assert sha(video)==read(a.source_root/'media.json')['sha256']
    a.output.mkdir(exist_ok=False);times=np.array([r['time_s'] for r in base]);xs=np.rint(240+(times-times[0])/(times[-1]-times[0])*1640).astype(int)
    colors=[(245,205,60),(45,190,255)];canvas=np.full((1080,1920,3),22,np.uint8);has_quality=any('support_quality' in r for r in new)
    for rows,y,label,color in [(base,690,'Baseline',colors[0]),(new,728,'Candidate',colors[1])]:
        txt(canvas,label,20,y+6)
        for i,r in enumerate(rows):
            col=(75,75,190) if rows is new and i<a.rejected_prefix_frames else color
            cv2.rectangle(canvas,(xs[i],y-10),(max(xs[i]+1,xs[min(i+1,len(xs)-1)]),y+10),col if r['raw_glint_center'] is not None else (65,65,150),-1)
    if has_quality:
        txt(canvas,'Candidate support warn',20,758,.43)
        for i,r in enumerate(new):
            if r.get('support_quality',{}).get('warnings'):cv2.rectangle(canvas,(xs[i],748),(max(xs[i]+1,xs[min(i+1,len(xs)-1)]),758),(220,90,230),-1)
    for dim,label,y0,y1 in [(0,'RAW glint X / px',770,880),(1,'RAW glint Y / px',910,1020)]:
        values=[r['raw_glint_center'][dim] for rows in [base,new] for r in rows if r['raw_glint_center'] is not None];lo,hi=(min(values)-5,max(values)+5) if values else (0,1)
        txt(canvas,label,20,y0+25);txt(canvas,f'{lo:.1f}..{hi:.1f}',20,y0+50,.45);cv2.rectangle(canvas,(240,y0),(1880,y1),(70,70,70),1)
        for rows,col in zip([base,new],colors):
            for index,(x,r) in enumerate(zip(xs,rows)):
                actual_col=(75,75,190) if rows is new and index<a.rejected_prefix_frames else col
                if r['raw_glint_center'] is not None:cv2.circle(canvas,(x,round(y1-(r['raw_glint_center'][dim]-lo)/(hi-lo)*(y1-y0))),1,actual_col,-1)
    txt(canvas,'Red: REJECTED zoom-profile candidates (display audit, not runtime zoom detection). Cyan: baseline. Amber: normal-view candidate.' if a.rejected_prefix_frames else 'Cyan/amber: research raw outputs, identity UNVERIFIED. Magenta: support warning. Cross is NOT ball center; white ring: YOLO center.' if has_quality else 'Cyan: baseline | Amber: candidate | Cross = raw bright core; small white ring = YOLO box center. Neither is calibrated ball center.',20,1047,.55)
    txt(canvas,'All source frames / PTS kept. Missing remains missing. No manual truth, old desk-light mapping or prediction-filled measurement.',20,1075,.55)
    writer=Video(a.output/'yolo-roi-baseline-status.mp4');snap={0,len(base)//4,len(base)//2,3*len(base)//4,len(base)-1}
    snap.update([i for i,(b,n) in enumerate(zip(base,new)) if b['raw_glint_center'] is None or n['raw_glint_center'] is None][:12])
    with av.open(str(video)) as container:
        for i,f in enumerate(container.decode(video=0)):
            b,n=base[i],new[i];assert (f.pts,[f.time_base.numerator,f.time_base.denominator])==(b['pts'],b['time_base'])==(n['pts'],n['time_base'])
            raw=f.to_ndarray(format='bgr24');view=canvas.copy();guide=n['chosen_coarse'] or b['chosen_coarse']
            for j,(row,col) in enumerate(zip([b,n],colors)):
                if j==1 and i<a.rejected_prefix_frames:col=(75,75,220)
                im=raw.copy();paint(im,row,col);view[70:610,j*960:(j+1)*960]=cv2.resize(im,(960,540))
                if guide:
                    bb=guide['box'];cx,cy=(np.asarray(bb[:2])+bb[2:])/2;rad=max(70,.65*max(bb[2]-bb[0],bb[3]-bb[1]));h,w=im.shape[:2]
                    x0,y0=np.maximum(0,np.floor([cx-rad,cy-rad]).astype(int));x1,y1=np.minimum([w,h],np.ceil([cx+rad,cy+rad]).astype(int))
                    view[350:590,j*960+690:j*960+930]=cv2.resize(im[y0:y1,x0:x1],(240,240));txt(view,'Same source crop',j*960+690,341,.45)
                state='REJECTED ZOOM PROFILE: RAW CANDIDATE ONLY' if j==1 and i<a.rejected_prefix_frames else f'{row["source"]} | {row["lock"]["reason"]}'
                if row.get('support_quality',{}).get('warnings'):state+=' | SUPPORT WARN'
                txt(view,state,j*960+15,632,.46,col)
                point=row['raw_glint_center'];point_label='none' if point is None else f'{point[0]:.2f}, {point[1]:.2f}'
                txt(view,f'Raw: {point_label} | ROI candidates: {len(row["eligible_candidates"])} | gate: {row.get("candidate_gate",{}).get("reason","off")}',j*960+15,655,.43)
            txt(view,f'YOLO ROI TEST | F{i:04d} | {times[i]:.3f}s | '+(a.context_label or ('ZOOM STRESS: FIXED CROP IS NOT ADAPTIVE' if a.zoom_stress else 'BODY LIGHT / NO APP ZOOM')),20,31,.68)
            txt(view,a.baseline_label,20,59,.6,colors[0]);txt(view,a.candidate_label,980,59,.6,colors[1])
            cv2.line(view,(xs[i],675),(xs[i],1025),(245,245,245),2);writer.push(view,times[i],'full_source')
            if i in snap:cv2.imwrite(str(a.output/f'F{i:04d}.jpg'),view)
    export=writer.close();assert export['frames']==len(base)
    export.update(source_sha256=sha(video),baseline_sha256=sha(a.baseline/'observations.json'),candidate_sha256=sha(a.candidate/'observations.json'),baseline_label=a.baseline_label,candidate_label=a.candidate_label,zoom_stress=a.zoom_stress,rejected_prefix_frames_display_only=a.rejected_prefix_frames,ball_center_qualified=False)
    (a.output/'export.json').write_text(json.dumps(export,indent=2)+'\n');print(json.dumps(export),flush=True)

if __name__=='__main__':main()
