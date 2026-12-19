"""Synthetic irregular sampling fixture, shared by preparation and timing regression."""
import csv
import math
from pathlib import Path

import imageio_ffmpeg as ff
import numpy as np


def generate(video,timestamps):
    video,timestamps=Path(video),Path(timestamps)
    video.parent.mkdir(parents=True,exist_ok=True);timestamps.parent.mkdir(parents=True,exist_ok=True)
    writer=ff.write_frames(str(video),(800,600),fps=30,codec='libx264',quality=9,macro_block_size=1,pix_fmt_out='yuv420p')
    writer.send(None)
    base=18000000000000000000
    t=0.;frame_id=100;truth=[]
    try:
        with timestamps.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['frame_index','frame_id','timestamp_ticks'])
            for i in range(180):
                if i:
                    gap=3 if i%11==0 else 1
                    t+=gap/30+.008*math.sin(i*1.7);frame_id+=gap
                truth.append(t)
                x,y=240+60*t,240+20*t
                image=np.full((600,800),20,np.uint8)
                left,top=int(x-31),int(y-31)
                yy,xx=np.mgrid[top:top+64,left:left+64]
                coverage=np.clip(28.5-np.hypot(xx-x,yy-y),0,1)
                texture=220+10*np.sin((xx-x)*.25)*np.cos((yy-y)*.2)
                image[top:top+64,left:left+64]=np.round(20*(1-coverage)+texture*coverage).astype(np.uint8)
                writer.send(np.repeat(image[:,:,None],3,axis=2).tobytes())
                w.writerow([i,frame_id,base+round(t*1e8)])
    finally:writer.close()
    return truth
