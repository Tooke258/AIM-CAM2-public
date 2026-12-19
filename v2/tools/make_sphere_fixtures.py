"""Independent ray/sphere rasterizer, including optional Brown-Conrady distortion."""
import argparse
import csv
import json
import math
from pathlib import Path

import imageio_ffmpeg as ff
import numpy as np

F=400/math.tan(math.radians(30))
R=.02


ANGLE_AMPLITUDE=.4


def focal_from_fov(degrees,axis,width=800,height=600):
    if not 0<degrees<170 or axis not in ['horizontal','vertical','diagonal']:
        raise ValueError('invalid FOV axis or angle')
    extent={'horizontal':width,'vertical':height,'diagonal':math.hypot(width,height)}[axis]
    return extent/(2*math.tan(math.radians(degrees)/2))


def trajectory(name,t):
    tilted=name=='tilted_plane'
    angle=ANGLE_AMPLITUDE*math.sin(.7*t+.15)
    angle_d=ANGLE_AMPLITUDE*.7*math.cos(.7*t+.15)
    angle_dd=-ANGLE_AMPLITUDE*.49*math.sin(.7*t+.15)
    if name=='soak_periodic':
        angle=.15*math.sin(math.pi*t);angle_d=.15*math.pi*math.cos(math.pi*t);angle_dd=-.15*math.pi**2*math.sin(math.pi*t)
    varying=name!='off_axis_fixed_depth'
    y=.3+(.04*math.sin(1.3*t) if varying else 0)
    yd=.052*math.cos(1.3*t) if varying else 0
    ydd=-.0676*math.sin(1.3*t) if varying else 0
    if name=='soak_periodic':
        y=.3+.015*math.sin(math.pi*t+.2);yd=.015*math.pi*math.cos(math.pi*t+.2);ydd=-.015*math.pi**2*math.sin(math.pi*t+.2)
    tilt=.18 if tilted else 0
    z=.6-y*math.cos(tilt);zd=-yd*math.cos(tilt);zdd=-ydd*math.cos(tilt)
    tan=math.tan(angle);sec2=1+tan*tan
    x=z*tan;xd=zd*tan+z*sec2*angle_d
    xdd=zdd*tan+2*zd*sec2*angle_d+z*(2*sec2*tan*angle_d**2+sec2*angle_dd)
    if name=='abrupt_reversal':
        x=-.06+.04*t if t<3 else .06-.04*(t-3)
        xd=.04 if t<3 else -.04;xdd=0.
    c=np.array([x,y*math.sin(tilt),z])
    return dict(X=x,Y=y,VX=xd,VY=yd,AX=xdd,AY=ydd),c


def distort(x,y,d):
    k1,k2,p1,p2,k3=d;r2=x*x+y*y;radial=1+k1*r2+k2*r2*r2+k3*r2*r2*r2
    return x*radial+2*p1*x*y+p2*(r2+2*x*x),y*radial+p1*(r2+2*y*y)+2*p2*x*y


def ray_maps(d):
    yy,xx=np.mgrid[:600,:800]
    rays=[]
    for sy in [-.375,-.125,.125,.375]:
        for sx in [-.375,-.125,.125,.375]:
            xd=(xx+sx-400)/F;yd=(yy+sy-300)/F;x,y=xd.copy(),yd.copy()
            for _ in range(20):
                k1,k2,p1,p2,k3=d;r2=x*x+y*y;radial=1+k1*r2+k2*r2*r2+k3*r2*r2*r2
                tx=2*p1*x*y+p2*(r2+2*x*x);ty=p1*(r2+2*y*y)+2*p2*x*y
                x,y=(xd-tx)/radial,(yd-ty)/radial
            rays.append(np.stack([x,y,np.ones_like(x)],axis=-1).astype(np.float32))
    return np.stack(rays)


def project_truth(c):
    # Analytic conic used for truth only. Rasterizer below uses ray/sphere intersections.
    k=np.array([[F,0,400],[0,F,300],[0,0,1.]])
    inv=np.linalg.inv(k);b=np.eye(3)*(c@c-R*R)-np.outer(c,c);q=inv.T@b@inv
    a=q[:2,:2];v=q[:2,2];h=-np.linalg.solve(a,v);shape=np.linalg.inv(a)*(v@np.linalg.solve(a,v)-q[2,2])
    eigen=np.linalg.eigvalsh(shape)
    return dict(center_x=400+F*c[0]/c[2],center_y=300+F*c[1]/c[2],
                ellipse_center_x=h[0],ellipse_center_y=h[1],area_radius_px=np.linalg.det(shape)**.25,
                major_radius_px=math.sqrt(eigen[-1]))


def render(c,d,rays,visible,half):
    image=np.full((600,800),24.,np.float32)
    if not visible:return image
    x,y=distort(c[0]/c[2],c[1]/c[2],d)
    uc,vc=400+F*x,300+F*y
    bound=F*R/(c[2]-R)*(1+np.linalg.norm(c[:2])/c[2])+8
    left,right=max(0,int(uc-bound)),min(800,int(uc+bound+1))
    top,bottom=max(0,int(vc-bound)),min(600,int(vc+bound+1))
    ray=rays[:,top:bottom,left:right,:]
    dot=np.einsum('...i,i->...',ray,c);norm=np.sum(ray*ray,axis=-1)
    delta=dot*dot-(c@c-R*R)*norm;mask=(delta>=0)&(dot>0)
    distance=(dot-np.sqrt(np.maximum(delta,0)))/norm
    surface=distance[:,:,:,None]*ray-c
    texture=205+12*np.sin(surface[:,:,:,0]/R*8)*np.cos(surface[:,:,:,1]/R*7)
    patch=np.mean(np.where(mask,texture,24),axis=0)
    if half:patch[:,np.arange(left,right)<uc]=24
    image[top:bottom,left:right]=patch
    return image


def generate(output,fov_axis='horizontal',fov_degrees=60,include_reversal=False):
    global F,ANGLE_AMPLITUDE
    F=focal_from_fov(fov_degrees,fov_axis)
    ANGLE_AMPLITUDE=.4 if fov_axis=='horizontal' else .32
    output.mkdir(parents=True,exist_ok=True)
    cases=[]
    names=['off_axis_fixed_depth','off_axis_height','off_axis_distorted','tilted_plane','occlusion']
    if include_reversal:names+=['abrupt_reversal','soak_periodic']
    for name in names:
        d=[-.16,.035,.001,-.002,0.] if name=='off_axis_distorted' else [0.]*5
        rays=ray_maps(d)
        video,truth=output/f'{name}.mp4',output/f'{name}.csv'
        writer=ff.write_frames(str(video),(800,600),fps=30,codec='libx264',quality=9,macro_block_size=1,pix_fmt_out='yuv420p')
        writer.send(None);rows=[]
        for i in range(60 if name=='soak_periodic' else 180):
            t=i/30;state,c=trajectory(name,t);projection=project_truth(c)
            visible=not(name=='occlusion' and 60<=i<80);half=name=='occlusion' and 100<=i<115
            gray=np.clip(render(c,d,rays,visible,half),0,255).astype(np.uint8)
            writer.send(np.stack([(gray>>3)*8,(gray>>2)*4,(gray>>3)*8],axis=2).tobytes())
            nstate,nc=trajectory(name,t+1/30)
            rows.append(dict(frame=i,time_s=t,visible=int(visible),partial=int(half),derivative_valid=int(not(name=='abrupt_reversal' and i==90)),**state,**projection,
                             camera_x_m=c[0],camera_y_m=c[1],camera_z_m=c[2],slant_range_m=np.linalg.norm(c),
                             next_X=nstate['X'],next_Y=nstate['Y'],next_center_x=400+F*nc[0]/nc[2],next_center_y=300+F*nc[1]/nc[2]))
        writer.close()
        with truth.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        profile=dict(format_version=1,profile_id=f'synthetic-sphere-{name}',parameters_status='placeholder',synthetic_only=1,
                     image_width=800,image_height=600,intrinsics_source='auto',assumed_intrinsics=dict(fx_px=F,fy_px=F,cx_px=400.,cy_px=300.),
                     ball_diameter_m=2*R,motion_plane=dict(origin_camera_m=[0,0,.6],axis_x_camera=[1,0,0],
                     axis_y_camera=[0,math.sin(.18),-math.cos(.18)] if name=='tilted_plane' else [0,0,-1]),
                     jerk_psd_m2_s5=2.,edge_sigma_px=.6,minimum_arc_degrees=200.)
        profile_path=output/f'{name}-profile.json';profile_path.write_text(json.dumps(profile,indent=2))
        calibration=None
        if name=='off_axis_distorted':
            calibration=f'{name}-calibration.yaml'
            (output/calibration).write_text('%YAML:1.0\n---\nsynthetic_only: 1\ndistortion_model: brown_conrady\nimage_width: 800\nimage_height: 600\ncamera_matrix: !!opencv-matrix\n  rows: 3\n  cols: 3\n  dt: d\n  data: ['+f'{F}, 0, 400, 0, {F}, 300, 0, 0, 1'+']\ndistortion_coefficients: !!opencv-matrix\n  rows: 1\n  cols: 5\n  dt: d\n  data: '+json.dumps(d)+'\n')
        cases.append(dict(name=name,video=video.name,truth=truth.name,profile=profile_path.name,calibration=calibration))
        print(f'generated exact sphere: {name}',flush=True)
    (output/'manifest.json').write_text(json.dumps(dict(synthetic_only=True,fov_assumption_axis=fov_axis,fov_assumption_degrees=fov_degrees,
              actual_lens_fov_axis='diagonal_assumed_by_user_not_calibrated',renderer='independent subpixel ray/sphere intersection',cases=cases),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--fov-axis',choices=['horizontal','vertical','diagonal'],default='horizontal')
    p.add_argument('--fov-degrees',type=float,default=60)
    p.add_argument('--include-reversal',action='store_true')
    a=p.parse_args();generate(a.output.resolve(),a.fov_axis,a.fov_degrees,a.include_reversal)
