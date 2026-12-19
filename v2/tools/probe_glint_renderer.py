"""One-pose renderer control: supplied OBJ versus analytic sphere, same material/rig.

Run in Mitsuba venv. This is an offline image-formation diagnostic, not tracking.
The supplied scene builder is imported without executing its rendering main().
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser();p.add_argument('--scene-dir',type=Path,required=True);p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--frame',type=int,default=90);p.add_argument('--samples',type=int,default=1024);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.scene_dir));import render_stokes as source
    mi=source.mi;row=np.loadtxt(a.fixture/'ball_track.txt',encoding='utf-8-sig')[a.frame]
    text=(a.fixture/'ball_track.txt').read_text(encoding='utf-8-sig');match=re.search(r'tilt:\s*([-\d.]+) deg.*pitch\s*([-\d.]+) deg',text)
    tilt,pitch=map(float,match.groups());axis,_,_=source._track_axes(tilt,pitch);a.output.mkdir(parents=True,exist_ok=True)
    previous=a.output/'manifest.json'
    if previous.exists():
        old=json.loads(previous.read_text())
        if old['frame']!=a.frame or old['samples']!=a.samples:raise RuntimeError('Incompatible probe output')
    reference=None
    for mode in ['supplied_obj','analytic_sphere','isolated_leds']:
        cached=a.output/(mode+'.npz')
        if cached.exists():
            if mode=='analytic_sphere':reference=np.load(cached)['s0']
            continue
        data=source.make_scene_dict(tilt,pitch)
        if mode=='supplied_obj':data['sphere_inst']['to_world']=mi.ScalarTransform4f.translate(row[2:5])@mi.ScalarTransform4f.rotate(list(axis),row[5])
        else:
            del data['sphere_inst'];del data['sphere_grp']
            data['reference_ball']=dict(type='sphere',center=row[2:5],radius=source.BALL_R,
                bsdf=dict(type='conductor',eta=dict(type='spectrum',value=.06),k=dict(type='spectrum',value=4.)))
        if mode=='isolated_leds':
            for key in list(data):
                if key in ['env','trough'] or key.startswith('mark_'):del data[key]
        scene=mi.load_dict(data);value=np.array(mi.render(scene,spp=a.samples,seed=0));s=value.reshape(600,800,5,3)[:,:,1:,:];s0=s[:,:,0,:]
        Image.fromarray(source.tonemap_to_uint8(s0,reference if mode=='isolated_leds' else s0)).save(a.output/(mode+'.png'))
        if mode=='analytic_sphere':reference=s0
        np.savez_compressed(a.output/(mode+'.npz'),s0=s0)
        print(mode,flush=True)
    meta=dict(frame=a.frame,samples=a.samples,seed=0,center_world_m=row[2:5].tolist(),radius_m=source.BALL_R,
        source_hashes={name:hashlib.sha256((a.scene_dir/name).read_bytes()).hexdigest() for name in ['render_stokes.py','sphere.obj','skybox.hdr']},
        qualification='One pose; no rendering convergence claim. Isolated LEDs control removes environment, trough and markers and retains analytic full-scene normalization; PNG before H264.')
    (a.output/'manifest.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':main()
