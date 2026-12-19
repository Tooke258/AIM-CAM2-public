"""Physically render 3 mm mirror-ball data for a YOLO acquisition pilot."""
import argparse
import copy
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image

# name, split, camera height, pitch, trough RGB, HDR/soft, roughness, exposure multiplier
SCENES = [
    ('train_hdr_dark','train',.20,35,(.13,.14,.15),'hdr',.025,1.),
    ('train_hdr_light','train',.19,10,(.68,.65,.61),'hdr',.06,.85),
    ('train_soft_gray','train',.22,-22,(.22,.25,.27),'soft',.04,1.05),
    ('train_soft_amber','train',.17,42,(.35,.23,.14),'soft',.015,.9),
    ('train_hdr_green','train',.25,-38,(.10,.25,.17),'hdr',.085,1.1),
    ('train_soft_dark','train',.24,5,(.08,.09,.12),'soft',.09,1.15),
    ('val_hdr_blue','val',.215,18,(.18,.21,.36),'hdr',.07,.93),
    ('val_soft_white','val',.195,-37,(.54,.56,.60),'soft',.045,1.06),
    ('test_soft_matte','test',.225,28,(.17,.13,.12),'soft',.055,.96),
    ('test_hdr_glare','test',.205,-34,(.80,.80,.77),'hdr',.005,1.34),
    ('test_far','test',.29,46,(.10,.13,.20),'hdr',.075,1.08),
]
# Separate matte-trough holdout for external-data comparisons. No images from
# these setups are used to train or select the detection threshold.
MATTE_HOLDOUT = [
    ('matte_dark_soft','test',.204,19,(.09,.095,.11),'soft',.033,.92),
    ('matte_mid_hdr','test',.232,-41,(.22,.25,.20),'hdr',.063,.89),
    ('matte_light_far','test',.285,33,(.58,.54,.49),'soft',.031,1.1),
]
W,H=800,600
R=.0015
FOCAL=500/math.tan(math.pi/6)
K=[[FOCAL,0,399.5],[0,FOCAL,299.5],[0,0,1.]]


def box(c,cam):
    c=(np.asarray(c)-[0,0,cam])*[1,-1,-1]
    distance=np.linalg.norm(c)
    n=c/distance
    v=np.array([0.,1,0])
    u=np.cross(v,n)
    angle=np.arcsin(R/distance)
    p=np.arange(96)*2*np.pi/96
    rays=np.cos(angle)*n+np.sin(angle)*(np.cos(p)[:,None]*u+np.sin(p)[:,None]*v)
    points=(rays@np.asarray(K).T)[:,:2]/rays[:,2,None]
    # Labels use continuous image edges; the OpenCV principal point is at pixel centers.
    return [float(z) for z in np.r_[points.min(0)+.5,points.max(0)+.5]]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,default=48)
    p.add_argument('--preset',choices=('pilot','matte-holdout'),default='pilot')
    a=p.parse_args()
    if not 1<=a.samples<=64:p.error('samples must be in 1..64 for the pilot GPU memory budget')
    sys.path.insert(0,str(a.scene_dir.resolve()))
    import render_stokes as source
    mi=source.mi
    mi.set_variant('cuda_ad_rgb')
    t=mi.ScalarTransform4f
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    records=[]
    scenes=SCENES if a.preset=='pilot' else MATTE_HOLDOUT
    for j,(name,split,height,pitch,albedo,kind,rough,gain) in enumerate(scenes,start=0 if a.preset=='pilot' else len(SCENES)):
        n_pos,n_neg=(30,10) if split=='train' else (36,16)
        folder=out/name
        folder.mkdir(exist_ok=True)
        d={k:v for k,v in source.make_scene_dict(0.,pitch).items()
           if k not in ('sphere_grp','sphere_inst','spot1','spot2') and not k.startswith('mark_')}
        d['integrator']=dict(type='path',max_depth=6)
        d['sensor']=copy.copy(d['sensor'])
        d['sensor']['to_world']=t.look_at([0,0,height],[0,0,0],[0,1,0])
        d['trough']=copy.copy(d['trough'])
        d['trough']['bsdf']=dict(type='diffuse',reflectance=dict(type='rgb',value=list(albedo)))
        if kind=='soft':
            d['env']=dict(type='constant',radiance=dict(type='rgb',value=[.24,.24,.24]))
            side=-1 if j%2 else 1
            d['panel']=dict(type='rectangle',to_world=t.look_at([side*.14,.09,.40],[0,0,-.05],[0,1,0])@t.scale([.15,.11,1]),
                 emitter=dict(type='area',radiance=dict(type='rgb',value=[5.8,5.5,5.])))
        else:
            d['env']=copy.copy(d['env'])
            d['env']['to_world']=t.rotate([0,0,1],37*j)
        g=(.13 if kind=='hdr' else 2.2)*gain
        ang=math.radians(pitch)
        along=np.array([math.cos(ang),0,-math.sin(ang)])
        normal=np.array([math.sin(ang),0,math.cos(ang)])
        pivot=np.array([.006 if pitch else 0,0,-.05])
        # 11 mm circular trough surrogate, centered contact, not actual CAD.
        offset=R-.011
        origin=pivot+offset*normal
        mat=dict(type='roughconductor',distribution='ggx',alpha=rough,
                 eta=dict(type='spectrum',value=.06),k=dict(type='spectrum',value=4.))
        ball=dict(d,steel=dict(type='sphere',to_world=t.translate(origin)@t.scale(R),bsdf=mat))
        blank=dict(d)
        decoy_s=np.linspace(-.065,.07,4)
        for k,at in enumerate(decoy_s):
            p0=pivot+along*at-.01085*normal
            blank[f'decoy{k}']=dict(type='disk',to_world=t.translate(p0)@t.rotate([0,1,0],pitch)@t.scale([.0013,.00095,1]),
                bsdf=dict(type='diffuse',reflectance=dict(type='rgb',value=[.75,.79,.85] if k%2 else [.025,.026,.03])))
        sc=mi.load_dict(ball)
        flat=mi.load_dict(blank)
        empty=mi.load_dict(d)
        params=mi.traverse(sc)
        rng=np.random.default_rng(1729+j*31)
        positions=np.linspace(-.086,.086,n_pos)+rng.uniform(-.0017,.0017,n_pos)
        for i in range(n_pos+n_neg):
            s=float(positions[i]) if i<n_pos else None
            c=origin+s*along if s is not None else None
            bbox=box(c,height) if c is not None else None
            if bbox is not None and not (0<=bbox[0]<bbox[2]<=W and 0<=bbox[1]<bbox[3]<=H):
                raise RuntimeError(f'Unexpected crop at {name} {s} {bbox}')
            path=folder/f'{i:04}.png'
            if c is not None:
                params['steel.to_world']=t.translate(c)@t.scale(R)
                params.update()
                cx,cy=(bbox[0]+bbox[2])*.5,(bbox[1]+bbox[3])*.5
                # Verify that the sphere really is the first surface hit near
                # the center. A projected box alone could label a buried ball.
                for dx,dy in ((0,0),(.24,0),(-.24,0),(0,.24),(0,-.24)):
                    uv=mi.Point2f((cx+dx*(bbox[2]-bbox[0]))/W,(cy+dy*(bbox[3]-bbox[1]))/H)
                    ray,_=sc.sensors()[0].sample_ray(0,mi.Float(.4),uv,mi.Point2f(.5,.5))
                    hit=sc.ray_intersect(ray)
                    distance=float(np.linalg.norm(np.array(hit.p).reshape(3)-c))
                    if abs(distance-R)>2e-5:
                        raise RuntimeError(f'Sphere visibility audit failed: {name}/{i} at {dx},{dy}: {distance}')
            if not path.exists():
                scene=sc if c is not None else flat if i%2 else empty
                aov=np.asarray(mi.render(scene,spp=a.samples,seed=8000+j*1000+i))
                image=np.rint(np.clip((np.maximum(aov*g,0))**(1/2.2),0,1)*255).astype(np.uint8)
                Image.fromarray(image).save(path,compress_level=2)
            records.append(dict(path=path.relative_to(out).as_posix(),scene=name,split=split,box=bbox,
                negative_type=None if c is not None else 'flat_discs' if i%2 else 'empty',s_m=s,theta_rad=-ang,
                camera_m=[0,height],pivot_m=pivot[[0,2]].tolist(),normal_offset_m=offset,
                trough_bsdf='diffuse',trough_albedo_rgb=albedo,light_preset=kind))
        print(name,split,n_pos,n_neg,flush=True)
        del params,sc,flat,empty
    (out/'manifest.json').write_text(json.dumps(dict(width=W,height=H,radius_m=R,k=K,samples=a.samples,preset=a.preset,
        qualification='Synthetic 3 mm sphere, original trough mesh, preset conductor; no LED emitters or real sensor.',frames=records),indent=2)+'\n')


if __name__=='__main__':
    main()
