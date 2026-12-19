"""Polarization-aware placeholder fixture; spectral iron is not measured steel.

Camera and geometry follow blender_make_fixture.py. Camera analyzer is evaluated
from rendered Stokes components (an ideal achromatic image-space linear analyzer).
Light polarizers are actual null-transmission surfaces traced by volpath.
"""
import math
from pathlib import Path
import re
import numpy as np
import mitsuba as mi

W,H=800,600
ORIGIN=np.array([0.,-.12,.6]);TARGET=np.array([0.,0.,.30])
FORWARD=(TARGET-ORIGIN)/np.linalg.norm(TARGET-ORIGIN)
RIGHT=np.cross(FORWARD,[0,0,1]);RIGHT/=np.linalg.norm(RIGHT)
DOWN=np.cross(FORWARD,RIGHT)
CV_ROTATION=np.stack([RIGHT,DOWN,FORWARD])
K=np.array([[500/math.tan(math.pi/6),0,400],[0,500/math.tan(math.pi/6),300],[0,0,1.]])
WAVELENGTHS=np.arange(360.,831.,5.)


def spectrum(values):
    return dict(type='irregular',wavelengths=', '.join(map(str,WAVELENGTHS)),values=', '.join(map(str,values)))


def pigment(color):
    if color=='neutral':values=np.full_like(WAVELENGTHS,.35)
    else:
        center={'red':625,'green':535,'blue':460}[color]
        values=.025+.62*np.exp(-.5*((WAVELENGTHS-center)/38)**2)
    return spectrum(values)


def illuminant(color,power):
    values=np.ones_like(WAVELENGTHS) if color=='white' else np.exp(-.5*((WAVELENGTHS-{'red':625,'green':535,'blue':460}[color])/18)**2)
    # Equal integrated radiant power, not equal photopic brightness or sensor QE.
    return spectrum(values*power/np.trapezoid(values,WAVELENGTHS))


def iron(alpha=.12):
    path=Path(__file__).resolve().parents[1]/'assets/materials/Fe-Johnson.yml'
    rows=[list(map(float,m)) for m in re.findall(r'^\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s*$',path.read_text(),re.M)]
    table=np.array(rows);assert len(table)>30
    return dict(type='roughconductor',distribution='ggx',alpha=alpha,
        eta=spectrum(np.interp(WAVELENGTHS,table[:,0]*1000,table[:,1])),
        k=spectrum(np.interp(WAVELENGTHS,table[:,0]*1000,table[:,2])))


def truth(frame):
    t=frame/30;angle=-math.radians(12);co,si=math.cos(angle),math.sin(angle)
    rotation=np.array([[co,0,si],[0,1,0],[-si,0,co]])
    x=.055*math.sin(1.5*t-.6);v=.0825*math.cos(1.5*t-.6);a=-.12375*math.sin(1.5*t-.6)
    world=rotation@np.array([x,0,.02])+[0,0,.28]
    c=CV_ROTATION@(world-ORIGIN);vc=CV_ROTATION@rotation@[v,0,0];ac=CV_ROTATION@rotation@[a,0,0]
    return dict(frame=frame,time_s=t,visible=1,partial=0,derivative_valid=1,
        **{f'camera_{ax}_m':float(c[j]) for j,ax in enumerate('xyz')},
        **{f'camera_v{ax}_m_s':float(vc[j]) for j,ax in enumerate('xyz')},
        **{f'camera_a{ax}_m_s2':float(ac[j]) for j,ax in enumerate('xyz')}),world


def profile():
    return dict(format_version=1,profile_id='mitsuba-spectral-placeholder',parameters_status='placeholder',synthetic_only=1,
        image_width=W,image_height=H,intrinsics_source='assumed_intrinsics',assumed_intrinsics=dict(fx_px=K[0,0],fy_px=K[1,1],cx_px=400.,cy_px=300.),
        ball_diameter_m=.04,motion_constraint='camera_xyz',
        motion_plane=dict(origin_camera_m=list(CV_ROTATION@(-ORIGIN)),axis_x_camera=list(CV_ROTATION[:,0]),axis_y_camera=list(CV_ROTATION[:,2])),
        jerk_psd_m2_s5=2.,edge_sigma_px=.6,minimum_arc_degrees=200.)


def scene_dict(chute='neutral',light='white',source_polarized=False,frame=0,width=W,height=H,ball_alpha=.12):
    T=mi.ScalarTransform4f
    scene=dict(type='scene',integrator=dict(type='stokes',integrator=dict(type='volpath',max_depth=16,rr_depth=8)),
        sensor=dict(type='perspective',fov=math.degrees(2*math.atan(W/(2*K[0,0]))),fov_axis='x',
            principal_point_offset_x=-.5/W,principal_point_offset_y=-.5/H,near_clip=.0001,
            to_world=T.look_at(origin=ORIGIN,target=TARGET,up=[0,0,1]),
            sampler=dict(type='independent'),film=dict(type='hdrfilm',width=width,height=height,pixel_format='rgb',rfilter=dict(type='box'))))
    base=T.translate([0,0,.28])@T.rotate([0,1,0],-12)
    surface=dict(type='pplastic',diffuse_reflectance=pigment(chute),alpha=.15,int_ior=1.49)
    for name,pos,dim in [('floor',[0,0,-.002],[.24,.064,.004]),('wall_l',[0,-.029,.0125],[.24,.006,.025]),('wall_r',[0,.029,.0125],[.24,.006,.025])]:
        scene[name]=dict(type='cube',to_world=base@T.translate(pos)@T.scale(np.array(dim)/2),bsdf=surface)
    _,world=truth(frame);scene['ball']=dict(type='sphere',center=world,radius=.02,bsdf=iron(ball_alpha))
    for i,(position,power,size) in enumerate([([-.13,-.12,.53],.24,.16),([.14,-.10,.50],.18,.14),([0,.10,.55],.12,.18)]):
        facing=T.look_at(origin=position,target=TARGET,up=[0,0,1]);area=math.pi*(size/2)**2
        scene[f'light{i}']=dict(type='disk',to_world=facing@T.scale(size/2),
            emitter=dict(type='area',radiance=illuminant(light,power/(math.pi*area))))
        if source_polarized:
            # Coplanar with its source, moved 0.5 mm toward target; covers all tested sphere/chute rays.
            # Rectangle has spatially constant UV tangent axes. Disk's radial UV frame
            # would silently make a spatially varying polarization pattern.
            scene[f'light_filter{i}']=dict(type='rectangle',to_world=facing@T.translate([0,0,.0005])@T.scale(size*.55),
                bsdf=dict(type='polarizer',theta=0.))
    return scene


def render_stokes(scene,spp,seed):
    rendered=mi.render(scene,spp=spp,seed=seed)
    value=np.array(rendered);names=['R','G','B']+scene.integrator().aov_names()
    expected=[f'S{i}.{channel}' for i in range(4) for channel in 'RGB']
    assert names[3:]==expected,(names,expected)
    assert value.shape[2]==15 and np.all(np.isfinite(value))
    return value[:,:,3:].reshape(*value.shape[:2],4,3).transpose(2,0,1,3)


def analyzer(stokes,degrees=None):
    if degrees is None:return stokes[0]
    a=math.radians(2*degrees)
    return .5*(stokes[0]+stokes[1]*math.cos(a)+stokes[2]*math.sin(a))


def rgb565(linear,gain):
    value=np.clip(linear*gain,0,1)
    value=np.where(value<=.0031308,12.92*value,1.055*value**(1/2.4)-.055)
    value=np.rint(value*255).astype(np.uint8)
    value[:,:,0]=(value[:,:,0]>>3)*8;value[:,:,1]=(value[:,:,1]>>2)*4;value[:,:,2]=(value[:,:,2]>>3)*8
    return value


def camera_check(scene):
    sensor=scene.sensors()[0];errors=[]
    for x,y in [(10,10),(400,300),(740,540),(300,370)]:
        ray,_=sensor.sample_ray(0,mi.Float(.37),mi.Point2f((x+.5)/W,(y+.5)/H),mi.Point2f(.5,.5))
        direction=np.array(ray.d).reshape(3);c=CV_ROTATION@direction
        observed=(K@c)[:2]/c[2];errors.append(float(np.linalg.norm(observed-[x,y])))
    if max(errors)>.003:raise RuntimeError(f'Camera projection mismatch: {errors}')
    return dict(status='PASS',projection_error_px=errors,pixel_convention='OpenCV integer centers, raster samples at (x+.5)/width',numerical_only=True)
