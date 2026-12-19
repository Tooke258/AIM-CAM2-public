"""Human-readable same-frame comparisons from frozen observations, not new tracking.

Export four full replays, a short edited overview, and a quarter-speed excerpt.
Independent trough geometry is an unqualified visual reference, not an accept gate.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil

import av
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from trough_width_reference import detect_trough_edges,local_trough_width,cross_track_diameter_ratio


SIZE=(1920,1080)
EDGE_ROI=[400,400,1240,250]
OVERVIEW={2:[(0.,2.),(6.,9.)],3:[(1.5,4.5)],4:[(2.5,6.5)],5:[(10.,14.)]}
CYAN=(255,220,60);ORANGE=(40,190,255);GREEN=(90,225,120);GRAY=(130,130,130)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


class Video:
    def __init__(self,path,speed=1.):
        self.path=path;self.speed=speed;self.output=av.open(str(path),'w',options={'movflags':'+faststart'})
        self.stream=self.output.add_stream('libx264',rate=30)
        self.stream.width,self.stream.height=SIZE;self.stream.pix_fmt='yuv420p'
        self.stream.options={'crf':'20','preset':'veryfast'};self.stream.codec_context.thread_count=4
        self.clock=Fraction(1,90000);self.stream.time_base=self.clock;self.stream.codec_context.time_base=self.clock
        self.segment=None;self.expected=[];self.segments=[]

    def push(self,canvas,t,segment):
        if segment!=self.segment:
            self.segment=segment;self.first=t;self.base=self.expected[-1]+3000 if self.expected else 0
            self.segments.append(dict(id=segment,source_first_s=t,first_output_pts=self.base))
        pts=self.base+round((t-self.first)/self.speed*90000)
        if self.expected and pts<=self.expected[-1]:raise ValueError('Nonincreasing output timestamps')
        frame=av.VideoFrame.from_ndarray(canvas,format='bgr24');frame.time_base=self.clock;frame.pts=pts
        for packet in self.stream.encode(frame):self.output.mux(packet)
        self.expected.append(pts)

    def close(self):
        for packet in self.stream.encode():self.output.mux(packet)
        self.output.close()
        with av.open(str(self.path)) as check:
            if check.streams.audio:raise ValueError('Unexpected audio')
            times=[round(float(f.pts*f.time_base)*90000) for f in check.decode(video=0)]
        if times!=self.expected:raise ValueError('Export frame count / PTS verification failed')
        return dict(file=self.path.name,frames=len(times),playback_speed=self.speed,
                    first_to_last_pts_s=(times[-1]-times[0])/90000 if times else 0,
                    segments=self.segments,sha256=sha(self.path),bytes=self.path.stat().st_size,
                    all_frames_and_pts_verified=True,audio=False)


class Layout:
    def __init__(self,font_path):
        self.font=font_path;self.badges={}
        image=Image.new('RGB',SIZE,(17,22,30));draw=ImageDraw.Draw(image)
        def txt(x,y,value,size=25,color=(225,232,242)):
            draw.text((x,y),value,font=ImageFont.truetype(str(font_path),size),fill=color)
        txt(24,7,'钢球跟踪 · 同帧对照',34)
        txt(675,15,'球 Ø10 mm   |   槽外宽 18 mm   |   内槽圆弧 R6.3 mm',25)
        txt(24,56,'源片 / 源帧 / 录像时间',20,color=(155,170,190))
        txt(24,426,'旧方案：圆形拟合 + 恢复',29)
        txt(984,426,'边界延续：已发现稳定伪圆错锁',29)
        for x in [24,984]:
            sx=x+505
            txt(sx,478,'本帧候选状态',21)
            txt(sx,554,'局部外槽宽 / px',22)
            txt(sx,637,'候选跨槽直径 / px',22)
            txt(sx,720,'跨槽直径 / 槽宽',22)
            txt(sx,827,'长、短轴 / px',21)
            txt(sx,919,'所有边界仍未核实',20,color=(255,196,100))
        txt(24,988,'青色十字：候选中心     橙色：候选轮廓     绿色：独立提取的槽边',24)
        txt(24,1024,'尺度未标定，无接受阈值；10/18 仅为物理尺寸比。两侧同一裁切，未做坐标平滑或缺测填补。',22,color=(255,196,100))
        self.base=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR)

    def badge(self,text,width=400):
        key=(text,width)
        if key not in self.badges:
            im=Image.new('RGB',(width,38),(17,22,30));draw=ImageDraw.Draw(im)
            draw.text((0,0),text,font=ImageFont.truetype(str(self.font),23),fill=(255,200,110))
            self.badges[key]=cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)
        return self.badges[key]

    def mode(self,canvas,text):
        out=canvas.copy();badge=self.badge(text,440);out[48:86,1456:1896]=badge
        return out

    def render(self,im,clip,index,t,old,new,geometry,last):
        canvas=self.base.copy();draw=im.copy();candidates=old['coarse_candidates']
        if candidates:last=np.asarray(candidates[0]['center'])
        cx,cy=np.clip(np.rint(last).astype(int),[112,112],[im.shape[1]-113,im.shape[0]-113]);origin=np.array([cx-112,cy-112])
        if geometry['valid']:
            lo,hi=geometry['x_coverage'];xx=np.linspace(lo,hi,160)
            for name in ['top','bottom']:
                points=np.column_stack((xx,np.polyval(geometry[name]['coefficients'],xx))).round().astype(np.int32)
                cv2.polylines(draw,[points],False,GREEN,2,cv2.LINE_AA)
        cv2.rectangle(draw,(cx-112,cy-112),(cx+112,cy+112),(230,230,230),2)
        canvas[90:414,24:600]=cv2.resize(draw,(576,324))
        # Fixed scene crop; its aspect ratio is preserved, independently of the zoom.
        strip=draw[380:720,300:1740];strip=cv2.resize(strip,(1271,300))
        canvas[102:402,625:1896]=strip
        cv2.putText(canvas,f'{clip} / {index:04d} / {t:07.3f} s',(265,76),cv2.FONT_HERSHEY_SIMPLEX,.77,(225,232,242),1,cv2.LINE_AA)
        numbers=[]
        for x,row in [(24,old),(984,new)]:
            patch=im[cy-112:cy+112,cx-112:cx+112].copy();center=row['center'];e=None;w=ratio=diameter=None
            if center is not None:
                e=row['support_ellipse'] or dict(center=center,diameters=[2*row['support_ring_radius']]*2,angle_deg=0.)
                rect=(tuple(np.asarray(e['center'])-origin),tuple(e['diameters']),e['angle_deg'])
                cv2.ellipse(patch,rect,ORANGE,1,cv2.LINE_AA)
                cv2.drawMarker(patch,tuple(map(round,np.asarray(center)-origin)),CYAN,cv2.MARKER_CROSS,12,1)
                w=local_trough_width(geometry,center);ratio=cross_track_diameter_ratio(geometry,e)
                if w is not None and ratio is not None:diameter=w*ratio
            canvas[480:960,x:x+480]=cv2.resize(patch,(480,480),interpolation=cv2.INTER_LINEAR)
            sx=x+505;badge=self.badge('候选：未核实外缘' if center is not None else '本帧无精细候选')
            canvas[510:548,sx:sx+400]=badge
            def number(value,y,color=(225,232,242),scale=1.1):
                cv2.putText(canvas,value,(sx,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,2,cv2.LINE_AA)
            number('---' if w is None else f'{w:.2f}',615)
            number('---' if diameter is None else f'{diameter:.2f}',698)
            number('---' if ratio is None else f'{ratio:.3f}',793,ORANGE,1.6)
            number('---' if e is None else ' / '.join(f'{d:.1f}' for d in sorted(e['diameters'],reverse=True)),888)
            numbers.append(dict(center=center,local_width_px=w,cross_track_diameter_px=diameter,diameter_to_width_ratio=ratio))
        if not candidates:
            badge=self.badge('粗检缺失：仅保留显示视窗',440);canvas[48:86,900:1340]=badge
        return canvas,last,numbers


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--font',type=Path,default=Path('C:/Windows/Fonts/msyh.ttc'));p.add_argument('--preview',action='store_true');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1);layout=Layout(a.font)
    manifest=dict(status='rendering',size=SIZE,source_observations='Frozen prior-round outputs; no algorithm rerun',
        scale_reference_qualified=False,edge_roi=EDGE_ROI,nominal_dimensions_mm=dict(ball_diameter=10,trough_outer_width=18,groove_arc_radius=6.3),
        colors=dict(center='cyan',candidate_boundary='orange',trough_edges='green'),
        zoom='Shared current coarse detector center; if unavailable, preserve only display window',videos=[],inputs=[])
    def save():(a.output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    save();overview=slow=None;posters=[]
    if not a.preview:
        overview=Video(a.output/'00_overview.mp4');slow=Video(a.output/'05_clip2_quarter_speed.mp4',speed=.25)
    for clip in ([2] if a.preview else [2,3,4,5]):
        root=a.batch/f'clip_{clip}';old_path=root/('guarded-bounded' if clip<4 else 'guarded-validation')/'bearing.json'
        new_path=root/('family-development' if clip<4 else 'family-validation')/'bearing.json'
        old_data=json.loads(old_path.read_text());new_data=json.loads(new_path.read_text());old=old_data['frames'];new=new_data['frames']
        video=root/'source.mp4';source_sha=sha(video)
        if source_sha!=old_data['summary']['source_sha256'] or source_sha!=new_data['summary']['source_sha256']:raise ValueError('Source hash mismatch')
        if len(old)!=len(new):raise ValueError('Observation count mismatch')
        manifest['inputs'].append(dict(clip=clip,video=str(video),sha256=source_sha,old=str(old_path),old_sha256=sha(old_path),family=str(new_path),family_sha256=sha(new_path)))
        full=None if a.preview else Video(a.output/f'0{clip-1}_clip{clip}_comparison.mp4')
        last=np.array([960.,540.]);audit=[];count=0;first_time=None
        with av.open(str(video)) as source:
            for i,frame in enumerate(source.decode(video=0)):
                count+=1;r,s=old[i],new[i]
                if (r['pts'],r['time_base'])!=(frame.pts,[frame.time_base.numerator,frame.time_base.denominator]) or (s['pts'],s['time_base'])!=(r['pts'],r['time_base']):raise ValueError('Observation/source PTS mismatch')
                stamp=float(frame.pts*frame.time_base)
                if first_time is None:first_time=stamp
                if abs(stamp-first_time-r['time_s'])>1e-8:raise ValueError('Source time mismatch')
                if a.preview and i not in {0,207,620}:continue
                im=frame.to_ndarray(format='bgr24');geometry=detect_trough_edges(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),EDGE_ROI)
                canvas,last,stats=layout.render(im,clip,i,r['time_s'],r,s,geometry,last)
                audit.append(dict(frame=i,source_time_s=r['time_s'],trough_frame=geometry,old=stats[0],family=stats[1]))
                if a.preview:
                    cv2.imwrite(str(a.output/f'preview_{i:04d}.jpg'),canvas);continue
                full.push(layout.mode(canvas,'完整片 · 原速'),r['time_s'],f'clip{clip}')
                for j,(lo,hi) in enumerate(OVERVIEW[clip]):
                    if lo<=r['time_s']<hi:overview.push(layout.mode(canvas,'重点片段 · 原速'),r['time_s'],f'clip{clip}_part{j}')
                if clip==2:
                    for j,(lo,hi) in enumerate([(0.,2.),(6.,9.)]):
                        if lo<=r['time_s']<hi:slow.push(layout.mode(canvas,'重点片段 · 0.25 倍速'),r['time_s'],f'clip2_part{j}')
                if i==min(207,len(old)//2):
                    cv2.imwrite(str(a.output/f'clip{clip}_poster.jpg'),layout.mode(canvas,'完整片 · 原速'))
                    posters.append(cv2.resize(canvas,(960,540)))
                if i%200==0:print(f'clip {clip}: rendered {i}/{len(old)}',flush=True)
        if count!=len(old):raise ValueError('Incomplete source decode')
        (a.output/f'clip{clip}_measurements.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
        if full:manifest['videos'].append(full.close());save();print(f'clip {clip}: verified export',flush=True)
    if overview:
        manifest['videos'].insert(0,overview.close());manifest['videos'].append(slow.close())
        cv2.imwrite(str(a.output/'contact-sheet.jpg'),np.vstack([np.hstack(posters[:2]),np.hstack(posters[2:])]))
    manifest['status']='complete';save()
    shutil.copy2(Path(__file__),a.output/Path(__file__).name)
    shutil.copy2(Path(__file__).with_name('trough_width_reference.py'),a.output/'trough_width_reference.py')
    print(json.dumps(dict(status='complete',videos=len(manifest['videos']),output=str(a.output))),flush=True)


if __name__=='__main__':main()
