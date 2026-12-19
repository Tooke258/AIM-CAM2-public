"""View geometry and shared ROI persistence; no camera imports or side effects."""
import json,math
from pathlib import Path
from roi_geometry import validate_roi,ROI_FIELDS,FRAME_SIZE
from glint_settings import DEFAULTS,validate

VIEW=(0,60,640,360)
ZOOMS=(1,2,3,4,6,7.5)

def even(value):return int(round(value/2))*2

def selection(first,last):
    x0,y0=min(first[0],last[0]),min(first[1],last[1])
    x1,y1=max(first[0],last[0]),max(first[1],last[1])
    x=max(0,min(1856,2*math.floor(x0/2)))
    y=max(0,min(1016,2*math.floor(y0/2)))
    w=max(64,2*math.ceil((x1-x)/2));h=max(64,2*math.ceil((y1-y)/2))
    return validate_roi([x,y,min(w,1920-x),min(h,1080-y)])

class Viewport:
    def __init__(self):
        self.zoom=1.;self.focus=[960.,540.]
    def window(self):
        # Keep an exact 16:9 window and even dimensions for the IVPS channel.
        units=max(16,min(120,int(round(120/self.zoom/2))*2))
        w,h=16*units,9*units
        x=max(0,min(1920-w,even(self.focus[0]-w/2)))
        y=max(0,min(1080-h,even(self.focus[1]-h/2)))
        return [x,y,w,h]
    def full(self):self.zoom=1.;self.focus=[960.,540.]
    def step(self,direction):
        index=min(range(len(ZOOMS)),key=lambda i:abs(ZOOMS[i]-self.zoom))
        self.zoom=ZOOMS[max(0,min(len(ZOOMS)-1,index+direction))]
    def fit_roi(self,roi):
        x,y,w,h=validate_roi(roi)
        units=min(120,max(16,2*math.ceil(max(w/16,h/9)/2)))
        self.zoom=120/units;self.focus=[x+w/2,y+h/2]
    def source(self,px,py,window=None,clamp=False):
        vx,vy,vw,vh=VIEW
        if not clamp and not (vx<=px<vx+vw and vy<=py<vy+vh):return None
        x,y,w,h=window or self.window()
        tx=max(0,min(vw,px-vx));ty=max(0,min(vh,py-vy))
        return [x+tx*w/vw,y+ty*h/vh]
    def screen(self,point,window=None):
        x,y,w,h=window or self.window();vx,vy,vw,vh=VIEW
        return [vx+(point[0]-x)*vw/w,vy+(point[1]-y)*vh/h]
    def pan(self,start_window,dx,dy):
        x,y,w,h=start_window
        self.focus=[max(w/2,min(1920-w/2,x+w/2-dx*w/VIEW[2])),
                    max(h/2,min(1080-h/2,y+h/2-dy*h/VIEW[3]))]

def save_roi(path,roi):
    """Merge into the latest tracking settings; leave every non-ROI value intact."""
    roi=validate_roi(roi);path=Path(path)
    try:current=json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:current=dict(DEFAULTS)
    if not isinstance(current,dict):raise ValueError('Tracking settings must be an object')
    candidate=dict(current);candidate.update(zip(ROI_FIELDS,roi));validate(candidate)
    if path.exists() and all(current.get(key)==value for key,value in zip(ROI_FIELDS,roi)):return False
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.viewfinder.tmp')
    temporary.write_text(json.dumps(candidate,indent=2)+'\n',encoding='utf-8');temporary.replace(path)
    return True
