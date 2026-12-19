"""Full-frame, full-PTS paired audit with complete state and raw-coordinate traces."""
import argparse,json
from pathlib import Path
import av,cv2,numpy as np
from render_boundary_comparisons import Video,sha


def text(im,value,x,y,size=.6,color=(230,230,230)):
    cv2.putText(im,value,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('input','video','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(exist_ok=False);cv2.setNumThreads(1)
    rows=json.loads((a.input/'rows.json').read_text());summary=json.loads((a.input/'summary.json').read_text())
    assert sha(a.video)==summary['source_sha256']
    times=np.array([r['time_s'] for r in rows]);xs=np.rint(240+(times-times[0])/(times[-1]-times[0])*1640).astype(int)
    base=np.full((1080,1920,3),(20,25,31),np.uint8)
    text(base,'SAME INPUT | YOLO26 + original-resolution raw glint | no truth / ball-center calibration',20,30,.8)
    colors={'software':(100,230,120),'hardware':(255,200,60)}
    text(base,'Software: exact RGB-first resize',20,64,.7,colors['software'])
    text(base,'IVPS: YUV resize + small C++ conversion',980,64,.7,colors['hardware'])
    for key,y in [('software',650),('hardware',688)]:
        text(base,key+' states',20,y+5)
        for i,r in enumerate(rows):
            valid=r[key]['raw_glint_center'] is not None
            color=colors[key] if valid else (60,60,220)
            cv2.line(base,(xs[i],y),(xs[min(i+1,len(xs)-1)],y),color,18)
    for axis,name,top,bottom in [(0,'RAW X / px',745,865),(1,'RAW Y / px',900,1020)]:
        values=[r[k]['raw_glint_center'][axis] for r in rows for k in colors if r[k]['raw_glint_center'] is not None]
        lo,hi=min(values)-5,max(values)+5
        text(base,name,20,top+30);text(base,f'{lo:.1f} .. {hi:.1f}',20,top+62,.5)
        cv2.rectangle(base,(240,top),(1880,bottom),(80,80,80),1)
        for key,color in colors.items():
            last=None
            for i,r in enumerate(rows):
                pt=r[key]['raw_glint_center']
                current=(xs[i],round(bottom-(pt[axis]-lo)/(hi-lo)*(bottom-top))) if pt is not None else None
                if current and last:cv2.line(base,last,current,color,1)
                last=current
    text(base,'Every source frame retained. Bars include every computed state. Red: missing current glint. No predicted points.',20,1062,.6)
    writer=Video(a.output/'ivps-paired-status.mp4')
    with av.open(str(a.video)) as source:
        count=0
        for i,frame in enumerate(source.decode(video=0)):
            row=rows[i];stamp=float(frame.pts*frame.time_base)
            if abs(stamp-row['time_s'])>1e-5:raise ValueError('Source/audit timestamp mismatch')
            raw=frame.to_ndarray(format='bgr24');canvas=base.copy()
            for j,(key,color) in enumerate(colors.items()):
                view=raw.copy();r=row[key]
                if r['chosen_coarse']:
                    box=r['chosen_coarse']['box'];cv2.rectangle(view,tuple(map(round,box[:2])),tuple(map(round,box[2:])),color,2)
                if r['raw_glint_center'] is not None:
                    cv2.drawMarker(view,tuple(map(round,r['raw_glint_center'])),color,cv2.MARKER_CROSS,25,2)
                canvas[80:620,j*960:(j+1)*960]=cv2.resize(view,(960,540))
                text(canvas,f'F{i:04d} | {r["state"]} | {r["reason"]}',j*960+16,611,.55,color)
            cv2.line(canvas,(xs[i],630),(xs[i],1028),(240,240,240),1)
            writer.push(canvas,stamp,'paired')
            if i in (0,100,300,600,len(rows)-1):cv2.imwrite(str(a.output/f'F{i:04d}.jpg'),canvas)
            count+=1
    assert count==len(rows)
    result=writer.close();result.update(source_frames=count,paired_same_input=True,ball_center_qualified=False)
    (a.output/'export.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
