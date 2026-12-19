"""Latest-only ROI display sample, independent of saved diagnostic previews."""
import json
from pathlib import Path
import struct
import threading
import time
import cv2
import numpy as np
from roi_geometry import DEFAULT_ROI,validate_roi,scene_for_roi,fit_rect

HEADER=struct.Struct('!4sI')
SIZE=(600,120)
MAX_META=4096


def read_preview(path):
    """Atomic file pairs pixels and overlay metadata from exactly one frame."""
    with Path(path).open('rb') as f:
        header=f.read(HEADER.size)
        if len(header)!=HEADER.size:raise ValueError('Incomplete ROI preview')
        magic,length=HEADER.unpack(header)
        if magic!=b'AIMV' or not 0<length<=MAX_META:raise ValueError('Invalid ROI preview header')
        meta=json.loads(f.read(length).decode('utf-8'))
        if meta.get('size')!=list(SIZE) or meta.get('encoding')!='RGB888':raise ValueError('Invalid ROI preview mode')
        meta.setdefault('image_rect',[0,0,*SIZE])
        vx,vy,vw,vh=meta['image_rect']
        if any(type(v) is not int for v in (vx,vy,vw,vh)) or min(vx,vy)<0 or min(vw,vh)<1 or vx+vw>SIZE[0] or vy+vh>SIZE[1]:raise ValueError('Invalid ROI preview viewport')
        pixels=f.read(SIZE[0]*SIZE[1]*3+1)
        if len(pixels)!=SIZE[0]*SIZE[1]*3:raise ValueError('Invalid ROI preview pixels')
    return dict(meta=meta,rgb=np.frombuffer(pixels,np.uint8).reshape(SIZE[1],SIZE[0],3))


class RoiScreenPreview:
    def __init__(self,path,nv21=True,hz=1.,roi=DEFAULT_ROI,scene=None):
        self.path=Path(path);self.nv21=nv21;self.period_ns=int(1e9/hz)
        self.roi=validate_roi(roi);self.scene=list(scene) if scene is not None else scene_for_roi(self.roi)
        self.image_rect=fit_rect(self.roi[2],self.roi[3],*SIZE)
        self.last_pts=None;self.pending=None;self.stop=False;self.closed=False;self.error=None
        self.offered=self.written=self.replaced=0
        self.condition=threading.Condition()
        self.thread=threading.Thread(target=self._run,name='aim-roi-screen',daemon=True);self.thread.start()

    def snapshot(self,frame,row):
        """Must run before releasing the borrowed shared slot; never does I/O."""
        if self.error or self.closed:return None
        if self.last_pts is not None and row['pts']-self.last_pts<self.period_ns:return None
        self.last_pts=row['pts']
        chosen=row.get('chosen_coarse') or {}
        meta=dict(frame=row['frame'],read_ns=row['pts'],result_ns=row['done_ns'],state=row['state'],
                  glint=list(row['raw_glint_center']) if row['raw_glint_center'] is not None else None,
                  box=list(chosen['box']) if chosen.get('box') is not None else None,
                  crop_xywh=self.roi,scene_xyxy=self.scene,size=list(SIZE),image_rect=self.image_rect,encoding='RGB888')
        return meta,frame.copy()

    def submit(self,item):
        """Called after slot release; a slow screen never backs up tracking."""
        if item is None:return
        with self.condition:
            if self.stop or self.error:return
            self.offered+=1
            if self.pending is not None:self.replaced+=1
            self.pending=item;self.condition.notify()

    def _run(self):
        try:
            while True:
                with self.condition:
                    while self.pending is None and not self.stop:self.condition.wait()
                    if self.pending is None and self.stop:break
                    meta,frame=self.pending;self.pending=None
                rgb=cv2.cvtColor(frame,cv2.COLOR_YUV2RGB_NV21 if self.nv21 else cv2.COLOR_BGR2RGB)
                x,y,w,h=self.image_rect
                canvas=np.zeros((SIZE[1],SIZE[0],3),np.uint8)
                canvas[y:y+h,x:x+w]=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA);rgb=canvas
                meta['published_ns']=time.monotonic_ns()
                text=json.dumps(meta,allow_nan=False,separators=(',',':')).encode('utf-8')
                if len(text)>MAX_META:raise ValueError('ROI preview metadata too large')
                temporary=self.path.with_suffix('.tmp')
                with temporary.open('wb') as f:
                    f.write(HEADER.pack(b'AIMV',len(text)));f.write(text);f.write(memoryview(rgb).cast('B'))
                temporary.replace(self.path);self.written+=1
        except Exception as error:
            self.error=repr(error)
            try:self.path.with_name('roi-screen-status.json').write_text(json.dumps(dict(error=self.error,closed=False))+'\n',encoding='utf-8')
            except OSError:pass

    def close(self):
        with self.condition:self.stop=True;self.condition.notify()
        self.thread.join(3.)
        self.closed=not self.thread.is_alive()
        if not self.closed:self.error=self.error or 'ROI preview thread close timeout'
        value=dict(offered=self.offered,written=self.written,replaced=self.replaced,error=self.error,closed=self.closed,
                   hz=1e9/self.period_ns,size=list(SIZE),max_pending=1)
        self.path.with_name('roi-screen-status.json').write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
        return value
