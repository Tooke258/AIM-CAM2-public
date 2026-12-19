"""Render matched mirror-ball sequences with active lamps physically removed."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

# Different cases share geometry, trajectory, sampling and per-illumination exposure.
CASES = {
    'hdr_light_on':   ('hdr', .88, True,  0.),
    'hdr_light_off':  ('hdr', .88, False, 0.),
    'hdr_dark_off':   ('hdr', .12, False, 0.),
    'soft_light_off': ('soft',.88, False, 0.),
    'soft_dark_off':  ('soft',.12, False, 0.),
    'hdr_rough_off':  ('hdr', .88, False, .07),
    'hdr_light_no_markers': ('hdr', .88, False, 0.),
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('scene-dir','track','output'):
        p.add_argument('--'+name,type=lambda x:Path(x).resolve(),required=True)
    p.add_argument('--samples',type=int,default=64)
    p.add_argument('--exposure-from',type=Path)
    p.add_argument('--frames',type=int,default=120)
    p.add_argument('--cases',nargs='+',choices=CASES,default=[c for c in CASES if c!='hdr_light_no_markers'])
    a=p.parse_args()
    if a.samples<1 or a.frames<1:
        p.error('positive sample and frame counts required')
    sys.path.insert(0,str(a.scene_dir))
    import render_stokes as original
    mi=original.mi
    mi.set_variant('cuda_ad_rgb')
    t=mi.ScalarTransform4f
    source=original.make_scene_dict(0.,45.)
    source['integrator']=dict(type='path',max_depth=8)
    track=np.loadtxt(a.track,encoding='utf-8-sig')[:a.frames]
    a.output.mkdir(parents=True,exist_ok=True)

    def lighting(mode):
        if mode=='hdr':
            return {'env':source['env']}
        # Large off-axis white emitter above the camera, plus room fill.
        return dict(env=dict(type='constant',radiance=dict(type='spectrum',value=.25)),
                    panel=dict(type='rectangle',to_world=t.look_at([-.16,.12,.39],[0,0,-.05],[0,1,0])
                               @t.scale([.16,.12,1]),
                               emitter=dict(type='area',radiance=dict(type='spectrum',value=6.))))

    def render(scene,spp,seed,split=True):
        # Keep GPU peak memory close to a 64-spp render. Average in linear HDR.
        if split and spp>64:
            acc=np.zeros((600,800,3),dtype=np.float64)
            for j,start in enumerate(range(0,spp,64)):
                count=min(64,spp-start)
                acc+=count*render(scene,count,seed+j*1000000)
            return acc/spp
        arr=np.asarray(mi.render(scene,spp=spp,seed=seed))
        if arr.shape!=(600,800,3) or not np.isfinite(arr).all():
            raise RuntimeError(f'Invalid radiance shape {arr.shape}')
        return arr

    exposure={} if not a.exposure_from else json.loads(a.exposure_from.read_text())['exposure_gain']
    for mode in {CASES[c][0] for c in a.cases} - set(exposure):
        card=dict(type='rectangle',to_world=t.translate([0,0,-.05])@t.rotate([0,1,0],45)@t.scale(.035),
                  bsdf=dict(type='diffuse',reflectance=dict(type='spectrum',value=.18)))
        image=render(mi.load_dict(dict(type='scene',integrator=source['integrator'],sensor=source['sensor'],
                                      gray_card=card,**lighting(mode))),128,258,split=False)
        reference=float(np.median(image[292:308,392:408,:]))
        if not reference>1e-7:
            raise RuntimeError(f'Gray card illumination failed for {mode}')
        exposure[mode]=.18/reference
    meta=dict(renderer=mi.__version__,variant=mi.variant(),samples=a.samples,frames=len(track),exposure_gain=exposure,
              material='Preset conductor eta=.06, k=4; GGX alpha .07 in hdr_rough_off. Not measured steel.',
              illumination='Fixed gain per lighting regime from one gray-card exposure, independent of frame, trough and LEDs.',
              case_definitions={c:CASES[c] for c in a.cases},
              inputs={x:hashlib.sha256((a.scene_dir/x).read_bytes()).hexdigest()
                      for x in ('render_stokes.py','trough.obj','skybox.hdr')},
              track_sha256=hashlib.sha256(a.track.read_bytes()).hexdigest())
    if a.exposure_from:
        meta['exposure_reused']=True
    if 'hdr_light_no_markers' in a.cases:
        meta['scale_markers_removed_in']=['hdr_light_no_markers']
    metadata=a.output/'render.json'
    if metadata.exists() and json.loads(metadata.read_text())!=json.loads(json.dumps(meta)):
        raise RuntimeError('Existing output used another configuration')
    metadata.write_text(json.dumps(meta,indent=2)+'\n')
    for name in a.cases:
        kind,reflectance,on,rough=CASES[name]
        data={k:v for k,v in source.items() if k not in ('sphere_grp','sphere_inst','env','spot1','spot2')}
        if name=='hdr_light_no_markers':
            data={k:v for k,v in data.items() if not k.startswith('mark_')}
        data.update(lighting(kind))
        if on:
            data.update({k:source[k] for k in ('spot1','spot2')})
        # For off cases both emitter shapes are absent, not painted out of the image.
        data['trough']=copy.copy(source['trough'])
        data['trough']['bsdf']=dict(type='diffuse',reflectance=dict(type='spectrum',value=reflectance))
        bsdf=dict(type='roughconductor' if rough else 'conductor',
                  eta=dict(type='spectrum',value=.06),k=dict(type='spectrum',value=4.))
        if rough:
            bsdf.update(distribution='ggx',alpha=rough)
        data['analytic_ball']=dict(type='sphere',to_world=t.translate(track[0,2:5])@t.scale(original.BALL_R),bsdf=bsdf)
        scene=mi.load_dict(data)
        params=mi.traverse(scene)
        frames=a.output/name/'frames'
        frames.mkdir(parents=True,exist_ok=True)
        started=time.perf_counter()
        for i,row in enumerate(track):
            path=frames/f'{i:06}.png'
            if path.exists():
                continue
            params['analytic_ball.to_world']=t.translate(row[2:5])@t.scale(original.BALL_R)
            params.update()
            image=render(scene,a.samples,258+i)
            gamma=np.power(np.maximum(0,image*exposure[kind]),1/2.2)
            Image.fromarray(np.rint(np.clip(gamma,0,1)*255).astype(np.uint8)).save(path,compress_level=2)
            if i==0 or (i+1)%20==0:
                print(name,i+1,len(track),round(time.perf_counter()-started,2),flush=True)
        del params,scene


if __name__=='__main__':
    main()
