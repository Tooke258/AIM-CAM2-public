"""Render moving disks occluded by a moving half-plane; remaining silhouette is a known arc."""
import argparse
import csv
from pathlib import Path
import numpy as np
import imageio_ffmpeg as ff

parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'assets')
out=parser.parse_args().output.resolve()
out.mkdir(exist_ok=True)
for name,rotating in [('arcs',False),('arcs_rotating',True),('distortion_ideal',False)]:
    rng=np.random.default_rng(95337)
    writer=ff.write_frames(str(out/f'{name}.mp4'),(800,600),fps=30,codec='libx264',quality=9,macro_block_size=1,pix_fmt_out='yuv420p')
    writer.send(None)
    with (out/f'{name}.csv').open('w',newline='') as f:
        truth=csv.writer(f);truth.writerow(['frame','time_s','x','y','radius','arc_degrees'])
        for n in range(240):
            t=n/30
            x=400+130*np.sin(.55*t+.2);y=300+80*np.sin(.8*t+.3);radius=28+.6*np.sin(.3*t)
            if name=='distortion_ideal':x=590+65*np.sin(.55*t+.2);y=170+65*np.sin(.8*t+.3)
            arc=360 if n<45 or n>=225 else [180,120,90,60,45,30][min(5,(n-45)//30)]
            direction=.75*t if rotating else .2
            left,top=int(x-radius-3),int(y-radius-3);right,bottom=int(x+radius+4),int(y+radius+4)
            yy,xx=np.mgrid[top:bottom,left:right];alpha=np.zeros_like(xx,dtype=np.float32)
            for sy in [-.375,-.125,.125,.375]:
                for sx in [-.375,-.125,.125,.375]:
                    dx,dy=xx+sx-x,yy+sy-y
                    visible=(dx*dx+dy*dy<=radius*radius)
                    if arc<360:visible&=(dx*np.cos(direction)+dy*np.sin(direction)>=radius*np.cos(np.deg2rad(arc/2)))
                    alpha+=visible/16
            g=np.clip(24+rng.normal(0,.7,(600,800)),0,255).astype(np.float32)
            patch=g[top:bottom,left:right]
            intensity=(194+12*np.sin((xx-x)*.25)*np.cos((yy-y)*.2))*(1+.025*np.sin(t))
            g[top:bottom,left:right]=patch*(1-alpha)+intensity*alpha
            g=np.clip(g,0,255).astype(np.uint8)
            rgb=np.stack([(g>>3)*8,(g>>2)*4,(g>>3)*8],axis=2)
            writer.send(rgb.tobytes());truth.writerow([n,t,x,y,radius,arc])
    writer.close();print(name,'240 frames',flush=True)
