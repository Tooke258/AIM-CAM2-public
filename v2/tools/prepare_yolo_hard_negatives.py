"""Generate training-only decoys and a separate challenge on held-out troughs."""
import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from train_yolo_steel3mm import TILE_H, TILE_W, X0, Y0, stress


STYLES=('flat_mark','green_spill','rim_glare')


def add_decoy(im,rng,style,near=None,held_out=False):
    h,w=im.shape[:2]
    for _ in range(32):
        x=int(rng.integers(12,w-12))
        y=int(h/2+rng.integers(-15,16))
        if near is None or np.hypot(x-near[0],y-near[1])>=24:
            break
    else:
        raise ValueError('Could not separate target and decoy')
    u,v=np.meshgrid(np.arange(-12,13),np.arange(-12,13))
    a=rng.uniform(-1.1,1.1)
    z=u*np.cos(a)+v*np.sin(a)
    q=-u*np.sin(a)+v*np.cos(a)
    r=rng.uniform(2.2,5.6)
    roi=im[y-12:y+13,x-12:x+13]
    if style=='flat_mark':
        d=np.sqrt((z/r)**2+(q/(r*rng.uniform(.72,1.12)))**2)
        opacity=np.clip((1.2-d)*2.5,0,1)
        if rng.random()<.5:
            opacity*=np.clip((d-.45)*4,0,1)
        level=rng.uniform(166,255) if rng.random()<.75 else rng.uniform(10,65)
        rgb=np.full(3,level)
    elif style=='green_spill':
        d=(z/r)**2+(q/(r*rng.uniform(.55,1.3)))**2
        opacity=.72*np.exp(-d*1.5)+.2*np.exp(-d*.3)
        rgb=np.array([rng.uniform(24,132),rng.uniform(192,255),rng.uniform(15,125)])
    else:
        d=(z/(r*1.25))**2+(q/(r*.43))**2
        opacity=np.exp(-d*.65)
        if held_out:
            opacity=np.maximum(opacity,.42*np.exp(-((z+2)/(r*1.15))**2-((q-2)/(r*.4))**2))
        rgb=np.full(3,rng.uniform(195,255))
    alpha=opacity[:,:,None]*rng.uniform(.55,.98)
    roi[:]=np.clip(np.rint(roi*(1-alpha)+rgb*alpha),0,255)
    return x,y


def load(root):
    return json.loads((root/'manifest.json').read_text())


def training(render, real, out):
    rng=np.random.default_rng(20261112)
    (out/'images').mkdir(parents=True,exist_ok=True)
    (out/'labels').mkdir(exist_ok=True)
    original=json.loads((real/'provenance.json').read_text())
    rows=original['tiles']
    for row in rows:
        name=Path(row['name']).name
        label=Path(name).with_suffix('.txt').name
        shutil.copyfile(real/'images'/name,out/'images'/name)
        shutil.copyfile(real/'labels'/label,out/'labels'/label)
    data=[r for r in load(render)['frames'] if r['split']=='train']
    counter=0
    for scene in sorted({r['scene'] for r in data}):
        rr=[r for r in data if r['scene']==scene]
        empty=[r for r in rr if r['negative_type']=='empty']
        pos=[r for r in rr if r['box'] is not None]
        chosen={int(i) for i in np.linspace(0,len(pos)-1,12)}
        for r in empty+[r for i,r in enumerate(pos) if i in chosen]:
            im=cv2.imread(str(render/r['path']))
            b=r['box']
            if b is None:
                tiles=range(len(X0))
            else:
                fits=[j for j,x in enumerate(X0) if x<=b[0] and b[2]<=x+TILE_W and Y0<=b[1] and b[3]<=Y0+TILE_H]
                tiles=[int(rng.choice(fits))]
            for j in tiles:
                x=X0[j]
                tile=im[Y0:Y0+TILE_H,x:x+TILE_W].copy()
                xy=None if b is None else ((b[0]+b[2])/2-x,(b[1]+b[3])/2-Y0)
                style=STYLES[counter%len(STYLES)]
                add_decoy(tile,rng,style,xy)
                if counter%2:
                    tile=stress(tile,21000+counter)
                name=f'decoy_{counter:04}'
                if not cv2.imwrite(str(out/'images'/(name+'.png')),tile):
                    raise OSError(f'Could not save {name}')
                label='' if b is None else ('0 %.8f %.8f %.8f %.8f\n' %
                    (xy[0]/TILE_W,xy[1]/TILE_H,(b[2]-b[0])/TILE_W,(b[3]-b[1])/TILE_H))
                (out/'labels'/(name+'.txt')).write_text(label)
                rows.append(dict(name=name+'.png',source=r['path'],group='synthetic-train/'+scene,
                    license='local project simulation',distractor=style,has_ball=b is not None))
                counter+=1
    (out/'provenance.json').write_text(json.dumps(original,indent=2)+'\n')
    print(f'Added {counter} distractor tiles; {sum(r.get("has_ball",False) for r in rows)} paired with a true ball.')


def challenge(root,out):
    rng=np.random.default_rng(20261201)
    manifest=load(root)
    assert manifest['preset']=='matte-holdout'
    frames=[]
    for i,r in enumerate(manifest['frames']):
        if r['negative_type']=='flat_discs':
            continue
        assert r['split']=='test' and r['trough_bsdf']=='diffuse'
        im=cv2.imread(str(root/r['path']))
        b=r['box']
        near=None if b is None else ((b[0]+b[2])/2,(b[1]+b[3])/2)
        style=STYLES[(i+i//7)%len(STYLES)]
        add_decoy(im,rng,style,near,held_out=True)
        dest=out/r['path']
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not cv2.imwrite(str(dest),im):
            raise OSError(f'Could not save {dest}')
        frames.append(dict(r,distractor=style,negative_type='flat_discs' if b is None else None))
    manifest.update(frames=frames,qualification='2D adversarial overlays on separate held-out diffuse-trough frames')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('render','real','matte','output','challenge'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    training(a.render,a.real,a.output)
    challenge(a.matte,a.challenge)
