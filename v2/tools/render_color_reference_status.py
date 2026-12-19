"""Human review only: full source frames plus full-clip reference state/error plots."""
import argparse
import json
from pathlib import Path
import av
import cv2
import numpy as np
from color_anchor_reference import EDGES
from render_boundary_comparisons import Video


def read(p):return json.loads(p.read_text())
def text(image,value,x,y,scale=.55,color=(235,235,235)):cv2.putText(image,value,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
def draw_ref(image,reference,color):
    if not reference.get('valid'):return
    for lo,hi in reference.get('x_support_intervals',[reference['x_coverage']]):
        xx=np.linspace(lo,hi,150)
        for edge in EDGES:cv2.polylines(image,[np.c_[xx,np.polyval(reference[edge]['coefficients'],xx)].round().astype(np.int32)],False,color,2,cv2.LINE_AA)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=Path,required=True);p.add_argument('--clip',type=int,required=True);p.add_argument('--variant',default='clean',choices=['clean','dim','stress']);p.add_argument('--adaptive',action='store_true');a=p.parse_args();cv2.setNumThreads(1)
    group='adaptive-local-first' if a.adaptive else 'evaluation';rows=read(a.batch/f'{group}/clip{a.clip}-{a.variant}.json');control=read(a.batch/f'evaluation/clip{a.clip}-control.json');model=read(a.batch/'model.frozen-before-evaluation.json')
    out=a.batch/f'status-clip{a.clip}-{a.variant}{"-adaptive" if a.adaptive else ""}';out.mkdir(exist_ok=False);canvas=np.full((1080,1920,3),24,np.uint8)
    times=np.asarray([r['time_s'] for r in rows]);xs=np.rint(255+1615*(times-times[0])/(times[-1]-times[0])).astype(int)
    for label,y,values,color in [
        ('Full gray control',650,[r['full']['valid'] for r in control],(255,170,70)),
        ('Local gray',683,[r['gray_local']['valid'] for r in control],(90,210,210)),
        ('Local color NV21',716,[r['color_nv21']['valid'] for r in rows],(100,230,100)),
        ('Fixed color RGB',749,[r['color_rgb']['valid'] for r in rows],(215,130,220))]:
        text(canvas,label,15,y+7)
        for i,value in enumerate(values):cv2.line(canvas,(xs[i],y),(xs[min(i+1,len(xs)-1)],y),color if value else (60,60,140),18)
    def plot(label,series,y0,y1,ceiling):
        text(canvas,label,15,y0+20,.5);text(canvas,f'0 .. {ceiling:.2f}',15,y0+43,.45);cv2.rectangle(canvas,(255,y0),(1870,y1),(70,70,70),1)
        for values,color in series:
            previous=None
            for i,v in enumerate(values):
                if v is None:previous=None;continue
                point=(xs[i],round(y1-min(max(v,0),ceiling)/ceiling*(y1-y0)))
                if previous is not None:cv2.line(canvas,previous,point,color,1,cv2.LINE_AA)
                previous=point
    error=[r['nv21_agreement']['edge_max_abs_px'] if r['nv21_agreement'] else None for r in rows]
    ceiling=max(2.,float(np.quantile([v for v in error if v is not None],.99))*1.2)
    plot('Edge max delta / px',[(error,(100,230,100))],790,885,ceiling)
    ceiling=max(5.,float(np.quantile([r['full_ms'] for r in control],.99))*1.2)
    plot('CPU time / ms', [([r['full_ms'] for r in control],(255,170,70)),([r['gray_local_ms'] for r in control],(90,210,210)),([r['nv21_ms'] for r in rows],(100,230,100))],920,1015,ceiling)
    text(canvas,'Full-clip plots; time plot clipped at displayed ceiling. Pixel deltas are synthetic agreement, NOT real accuracy.',15,1045,.57)
    text(canvas,'PC replay timing, NOT CAM2 FPS. No new ball tracking/YOLO; all reference/measurement qualification flags false.',15,1072,.54,(150,195,255))
    writer=Video(out/'color-reference-status.mp4');selected={0,51,110,190,215,450,651,801,953}
    with av.open(str(a.batch/f'clip{a.clip}/control-input.mp4')) as left,av.open(str(a.batch/f'clip{a.clip}/{a.variant}-input.mp4')) as right:
        count=0
        for i,(lf,rf) in enumerate(zip(left.decode(video=0),right.decode(video=0))):
            row=rows[i];baseline=control[i];image=lf.to_ndarray(format='bgr24');painted=rf.to_ndarray(format='bgr24');view=canvas.copy()
            draw_ref(image,baseline['full'],(255,170,70));draw_ref(image,baseline['gray_local'],(90,210,210));draw_ref(painted,row['color_nv21'],(100,255,100))
            for edge in EDGES:
                for j,probe in enumerate(model['patches'][edge]):
                    x,y,w,h=probe['color_roi'];cv2.rectangle(painted,(x,y),(x+w,y+h),(255,255,255),1)
            view[65:605,:960]=cv2.resize(image,(960,540));view[65:605,960:]=cv2.resize(painted,(960,540))
            text(view,f'C{a.clip} {a.variant} F{i:04d} | {row["time_s"]:.3f}s | SYNTHETIC COLOR MARKERS',15,28,.75,(150,225,255))
            text(view,'CONTROL: full gray + local gray reference',15,55,.6);text(view,'PAINTED: local color | white boxes = calibration windows',975,55,.54)
            status=row['color_nv21'];text(view,f'Color: {status["reason"]}',975,627,.58,(100,230,100) if status['valid'] else (80,100,255))
            text(view,f'Full {baseline["full_ms"]:.2f}ms | local gray {baseline["gray_local_ms"]:.2f}ms | local NV21 {row["nv21_ms"]:.2f}ms',15,627,.57)
            cv2.line(view,(xs[i],635),(xs[i],1020),(245,245,245),2)
            writer.push(view,row['time_s'],'full_source_clip');count+=1
            if i in selected:cv2.imwrite(str(out/f'F{i:04d}.jpg'),view)
        if count!=len(rows):raise ValueError('Incomplete status render')
    report=writer.close();(out/'export.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
