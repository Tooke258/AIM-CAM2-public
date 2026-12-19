"""Complete body-light video audit with strict versus diagnostic ROI states."""
import argparse,json
from pathlib import Path
import av,cv2,numpy as np
from render_boundary_comparisons import Video,sha

def read(p):return json.loads(p.read_text())
def text(im,s,x,y,size=.55,color=(235,235,235)):cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
def marker(im,p,color,size=18):
    if p is not None:cv2.drawMarker(im,tuple(map(round,p)),color,cv2.MARKER_CROSS,size,2)
def crop(im,c):
    box=c['box'] if c else [750,390,1350,890];cx,cy=(np.asarray(box[:2])+box[2:])/2;radius=max(80.,.7*max(box[2]-box[0],box[3]-box[1]));h,w=im.shape[:2]
    x0,y0=np.maximum(0,np.floor([cx-radius,cy-radius]).astype(int));x1,y1=np.minimum([w,h],np.ceil([cx+radius,cy+radius]).astype(int));return cv2.resize(im[y0:y1,x0:x1],(440,440))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path);p.add_argument('--strict-dir',type=Path);p.add_argument('--diagnostic-dir',type=Path);a=p.parse_args();root=a.root;cv2.setNumThreads(1)
    strict_dir=a.strict_dir or root/'scene-gated-v3';diag_dir=a.diagnostic_dir or root/'macro-diagnostic'
    strict=read(strict_dir/'observations.json');diag=read(diag_dir/'observations.json');video=root/'source.mp4';zoom=read(strict_dir/'audit-frozen.json')['user_reports_app_zoom'];zoom_label='PRESENT' if zoom is True else 'ABSENT' if zoom is False else 'UNKNOWN';same=strict_dir.resolve()==diag_dir.resolve();fixed_compare=bool(read(diag_dir/'audit-frozen.json').get('fixed_region')) and not same
    assert len(strict)==len(diag)==read(root/'media.json')['decoded_frames'] and sha(video)==read(root/'media.json')['sha256']
    output=a.output or root/'review';output.mkdir(exist_ok=False);times=np.asarray([r['time_s'] for r in strict]);xs=np.rint(240+(times-times[0])/(times[-1]-times[0])*1640).astype(int)
    canvas=np.full((1080,1920,3),24,np.uint8)
    for label,y in [('Dynamic scene ROI' if fixed_compare else 'Strict YOLO ROI',650),('Fixed ROI trial' if fixed_compare else 'Same strict output' if same else 'Macro diagnostic',688),('Scene region available',726)]:text(canvas,label,20,y+6)
    for i,(s,d) in enumerate(zip(strict,diag)):
        right=xs[min(i+1,len(xs)-1)]
        c1=(100,230,120) if s['raw_glint_center'] is not None else (65,65,160)
        c2=(45,190,255) if d['raw_glint_center'] is not None and (fixed_compare or d['coarse_source']=='diagnostic_macro_dark_roi') else (100,230,120) if d['raw_glint_center'] is not None else (65,65,160)
        for y,c in [(650,c1),(688,c2),(726,(100,190,100) if d['scene_region']['valid'] else (65,65,160))]:cv2.line(canvas,(xs[i],y),(right,y),c,22)
    for dim,label,y0,y1 in [(0,'RAW glint X / px',766,884),(1,'RAW glint Y / px',904,1022)]:
        values=[r['raw_glint_center'][dim] for r in diag if r['raw_glint_center'] is not None];lo,hi=(min(values)-5,max(values)+5) if values else (0,1)
        text(canvas,label,20,y0+24);text(canvas,f'{lo:.1f}..{hi:.1f}',20,y0+47,.45);cv2.rectangle(canvas,(240,y0),(1880,y1),(75,75,75),1)
        for i,(s,d) in enumerate(zip(strict,diag)):
            for r,c in [(d,(45,190,255)),(s,(100,230,120))]:
                if r['raw_glint_center'] is not None:cv2.circle(canvas,(xs[i],round(y1-(r['raw_glint_center'][dim]-lo)/(hi-lo)*(y1-y0))),1,c,-1)
    text(canvas,'Green: dynamic scene ROI | Amber: fixed scene ROI setup trial | No manual center truth. Old desk map INVALID.' if fixed_compare else 'Green: strict current YOLO ROI | Amber: macro dark-ROI diagnostic, NOT YOLO | No manual center truth. Old desk map INVALID.',20,1048,.58)
    text(canvas,'Raw image coordinates only. No qualified ball-center correction; traces are NOT physical position or speed. Offline replay, not live FPS.',20,1075,.55)
    writer=Video(output/'body-light-glint-status.mp4')
    with av.open(str(video)) as container:
        for i,f in enumerate(container.decode(video=0)):
            s,d=strict[i],diag[i];assert (f.pts,[f.time_base.numerator,f.time_base.denominator])==(s['pts'],s['time_base'])
            image=f.to_ndarray(format='bgr24');left=image.copy();right=image.copy();view=canvas.copy()
            for im,row in [(left,s),(right,d)]:
                if row['chosen_coarse']:
                    box=row['chosen_coarse']['box'];color=(45,190,255) if row['chosen_coarse'].get('setting')=='diagnostic_macro_dark_roi' else (255,160,80)
                    cv2.rectangle(im,tuple(map(round,box[:2])),tuple(map(round,box[2:])),color,2)
                marker(im,row['raw_glint_center'],(100,230,120));marker(im,row['old_desk_mapping_trial'],(70,70,240),12)
            full=right.copy()
            if d['scene_region']['valid']:
                box=d['scene_region']['box'];cv2.rectangle(full,tuple(box[:2]),tuple(box[2:]),(100,180,100),2)
            for c in s['rejected_scene']:
                box=c['box'];cv2.rectangle(full,tuple(map(round,box[:2])),tuple(map(round,box[2:])),(50,70,200),1)
            view[70:610,:960]=cv2.resize(full,(960,540));guide=d['chosen_coarse'] or s['chosen_coarse']
            view[110:550,980:1420]=crop(left,s['chosen_coarse'] or guide);view[110:550,1450:1890]=crop(right,guide)
            text(view,f'CAM2 BODY LIGHT | F{i:04d} | {times[i]:.3f}s | APP ZOOM {zoom_label} | RAW GLINT ONLY',20,35,.77)
            text(view,'Dynamic scene ROI + frozen glint' if fixed_compare else 'Strict YOLO + frozen glint',980,88,.62);text(view,'Fixed scene ROI (setup trial)' if fixed_compare else 'Same ROI; no macro fallback' if same else 'Macro diagnostic + frozen glint',1450,88,.62,(45,190,255))
            strict_roi='yolo' if s['chosen_coarse'] else 'none'
            text(view,f'{s["source"]} | ROI {strict_roi}',980,577,.5)
            text(view,f'{d["source"]} | ROI {d["coarse_source"]}',1450,577,.45)
            text(view,f'Peak {d["glint"].get("peak","n/a")} | current candidates {len(s["eligible_candidates"])} | outside-trough rejects {len(s["rejected_scene"])}',980,607,.5)
            text(view,'Red cross: old desk-light correction, UNQUALIFIED for this light/zoom. Green cross: actual bright core.',20,632,.57,(100,180,255))
            cv2.line(view,(xs[i],638),(xs[i],1024),(245,245,245),2);writer.push(view,times[i],'full_source_clip')
            if i in {0,len(strict)//4,len(strict)//2,3*len(strict)//4,len(strict)-1} or s['raw_glint_center'] is None and i%20==0:cv2.imwrite(str(output/f'F{i:04d}.jpg'),view)
    export=writer.close();assert export['frames']==len(strict);export.update(source_sha256=sha(video),strict_sha256=sha(strict_dir/'observations.json'),diagnostic_sha256=sha(diag_dir/'observations.json'))
    (output/'export.json').write_text(json.dumps(export,indent=2)+'\n');print(json.dumps(export),flush=True)

if __name__=='__main__':main()
