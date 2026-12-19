"""Down-looking camera, world height Y, circular small-object projection approximation."""
import argparse
import csv
import json
import math
from pathlib import Path

import imageio_ffmpeg as ff
import numpy as np


FX=FY=800.
CX,CY=400.,300.
CAMERA_HEIGHT=.9
BALL_DIAMETER=.04


def project(name,t):
    amplitude,w=(.08,.7) if name=='gentle_height' else (.16,1.8)
    z=.6+amplitude*math.sin(w*t)
    zd=amplitude*w*math.cos(w*t)
    zdd=-amplitude*w*w*math.sin(w*t)
    lateral=name in ['height_and_lateral','height_with_arcs']
    x=.07*math.sin(.9*t+.2) if lateral else 0.
    xd=.063*math.cos(.9*t+.2) if lateral else 0.
    xdd=-.0567*math.sin(.9*t+.2) if lateral else 0.
    u=CX+FX*x/z
    ud=FX*(xd/z-x*zd/z**2)
    udd=FX*(xdd/z-2*xd*zd/z**2-x*zdd/z**2+2*x*zd*zd/z**3)
    radius=FX*BALL_DIAMETER/(2*z)
    rd=-radius*zd/z
    rdd=2*radius*zd*zd/z**2-radius*zdd/z
    return dict(x=u,y=CY,vx=ud,vy=0.,ax=udd,ay=0.,radius=radius,radius_rate=rd,
                radius_accel=rdd,world_x_m=x,world_y_m=CAMERA_HEIGHT-z,
                depth_z_m=z,depth_rate_m_s=zd,world_vy_m_s=-zd)


def render(x,y,radius,arc,t):
    image=np.full((600,800),24.,np.float32)
    left,top=int(x-radius-4),int(y-radius-4)
    right,bottom=int(x+radius+5),int(y+radius+5)
    yy,xx=np.mgrid[top:bottom,left:right]
    alpha=np.zeros(xx.shape,np.float32)
    direction=.65*t
    for sy in [-.375,-.125,.125,.375]:
        for sx in [-.375,-.125,.125,.375]:
            dx,dy=xx+sx-x,yy+sy-y
            mask=dx*dx+dy*dy<=radius*radius
            if arc<360:mask&=dx*math.cos(direction)+dy*math.sin(direction)>=radius*math.cos(math.radians(arc/2))
            alpha+=mask/16
    # Texture is attached to the object: its projected feature sizes scale with radius.
    intensity=205+10*np.sin((xx-x)/radius*7)*np.cos((yy-y)/radius*5)
    image[top:bottom,left:right]=24*(1-alpha)+intensity*alpha
    gray=np.clip(image,0,255).astype(np.uint8)
    return np.stack([(gray>>3)*8,(gray>>2)*4,(gray>>3)*8],axis=2)


def generate(output):
    output.mkdir(parents=True,exist_ok=True)
    cases=[]
    for name in ['gentle_height','rapid_height','height_and_lateral','height_with_arcs']:
        video,truth=output/f'{name}.mp4',output/f'{name}.csv'
        writer=ff.write_frames(str(video),(800,600),fps=30,codec='libx264',quality=9,
                               macro_block_size=1,pix_fmt_out='yuv420p')
        writer.send(None)
        rows=[]
        for i in range(240):
            t=i/30
            state=project(name,t)
            arc=360
            if name=='height_with_arcs' and 45<=i<225:
                arc=[180,120,90,60,45,30][(i-45)//30]
            writer.send(render(state['x'],state['y'],state['radius'],arc,t).tobytes())
            next_state=project(name,t+1/30)
            rows.append(dict(frame=i,time_s=t,**state,arc_degrees=arc,visible=1,derivative_valid=1,
                             next_x=next_state['x'],next_y=next_state['y'],next_radius=next_state['radius']))
        writer.close()
        with truth.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        cases.append(dict(name=name,video=video.name,truth=truth.name))
        print(f'generated {name}: radius {min(r["radius"] for r in rows):.2f}..{max(r["radius"] for r in rows):.2f}px',flush=True)
    manifest=dict(format_version=1,synthetic_only=True,fps=30,width=800,height=600,
                  projection='pinhole center + circular small-object radius approximation; not exact sphere silhouette',
                  camera=dict(fx_px=FX,fy_px=FY,cx_px=CX,cy_px=CY,height_m=CAMERA_HEIGHT,orientation='optical axis points down world -Y'),
                  ball_diameter_m=BALL_DIAMETER,world_motion_plane='vertical world X/Y; camera depth Zc=height-Y',
                  fixed_plane_kinematics_applicable=False,cases=cases)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    generate(p.parse_args().output.resolve())
