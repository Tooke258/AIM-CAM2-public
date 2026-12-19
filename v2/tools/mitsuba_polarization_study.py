"""Spectral polarization/color probes. Run with the Mitsuba CUDA virtualenv.

Equal radiant power and one fixed image gain; brightness-matched diagnostics are
digital rescaling only, not a photon/noise simulation. No per-frame truth feedback.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time
import numpy as np
import mitsuba as mi
mi.set_variant('cuda_ad_spectral_polarized')
from mitsuba_scene import K,W,H,analyzer,camera_check,profile,render_stokes,rgb565,scene_dict,truth


def silhouette(frame):
    state,_=truth(frame);c=np.array([state[f'camera_{a}_m'] for a in 'xyz']);r=.02
    inv=np.linalg.inv(K);q=inv.T@(np.eye(3)*(c@c-r*r)-np.outer(c,c))@inv
    a,b=q[:2,:2],q[:2,2];h=-np.linalg.solve(a,b);size=b@np.linalg.solve(a,b)-q[2,2]
    angles=np.arange(128)*2*np.pi/128;directions=np.column_stack([np.cos(angles),np.sin(angles)])
    dist=np.sqrt(size/np.einsum('ni,ij,nj->n',directions,a,directions))
    y,x=np.mgrid[:H,:W];relative=np.stack([x-h[0],y-h[1]],axis=-1)
    normalized=np.einsum('...i,ij,...j->...',relative,a,relative)/size
    return h,directions,dist,normalized


def background_level(linear,frame):
    normalized=silhouette(frame)[3];mask=(normalized>1.3**2)&(normalized<1.7**2)
    return float(np.median((linear@np.array([.2126,.7152,.0722]))[mask]))


def photometry(linear,frame,gain):
    h,d,dist,norm=silhouette(frame);rgb=rgb565(linear,gain);gray=rgb.astype(float)@np.array([.299,.587,.114])
    def sample(uv):
        x,y=uv.T;ix=np.floor(x).astype(int);iy=np.floor(y).astype(int);u=x-ix;v=y-iy
        return (1-v)*((1-u)*gray[iy,ix]+u*gray[iy,ix+1])+v*((1-u)*gray[iy+1,ix]+u*gray[iy+1,ix+1])
    contrast=sample(h+d*(dist-1.2)[:,None])-sample(h+d*(dist+1.2)[:,None])
    ball=norm<.9**2;luminance=linear@np.array([.2126,.7152,.0722]);roi=norm<1.7**2
    return dict(median_abs_contrast=float(np.median(abs(contrast))),p10_abs_contrast=float(np.quantile(abs(contrast),.1)),
        fraction_abs_gt4=float(np.mean(abs(contrast)>4)),fraction_abs_gt14=float(np.mean(abs(contrast)>14)),
        ball_luminance_p99=float(np.quantile(luminance[ball],.99)),background_luminance=background_level(linear,frame),
        clipped_roi_fraction=float(np.mean(np.max(linear[roi]*gain,axis=1)>=1)),
        qualification='128 truth-contour samples, +/-1.2px; RGB565 gray; no CMOS noise/QE model')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--samples',type=int,default=128)
    p.add_argument('--frames',nargs='+',type=int,default=[0]);p.add_argument('--chutes',nargs='+',choices=['neutral','red','green','blue'],default=['neutral','red','green','blue'])
    p.add_argument('--lights',nargs='+',choices=['white','red','green','blue'],default=['white','red','green','blue']);p.add_argument('--seed',type=int,default=258)
    p.add_argument('--gain',type=float);p.add_argument('--ball-alpha',type=float,default=.12)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);(out/'renders').mkdir(exist_ok=True)
    helper=Path(__file__).with_name('mitsuba_scene.py');material=helper.parents[1]/'assets/materials/Fe-Johnson.yml'
    config=dict(mitsuba=mi.__version__,variant=mi.variant(),samples=a.samples,frames=a.frames,chutes=a.chutes,lights=a.lights,
        seed=a.seed,gain_argument=a.gain,ball_alpha=a.ball_alpha,helper_sha256=hashlib.sha256(helper.read_bytes()).hexdigest(),
        material_sha256=hashlib.sha256(material.read_bytes()).hexdigest())
    config_path=out/'configuration.json'
    if config_path.exists() and json.loads(config_path.read_text())!=config:raise RuntimeError('Output belongs to a different configuration')
    config_path.write_text(json.dumps(config,indent=2));records=[]
    (out/'profile.json').write_text(json.dumps(profile(),indent=2))
    combinations=list(itertools.product(a.frames,a.chutes,a.lights,[False,True]));common_gain=a.gain
    # Always calibrate one common gain from a neutral, white, unpolarized reference.
    if common_gain is None:
        reference_scene=mi.load_dict(scene_dict());reference=render_stokes(reference_scene,a.samples,a.seed)
        common_gain=.18/max(1e-12,background_level(reference[0],0))
        np.savez_compressed(out/'gain-reference.npz',stokes=reference)
        (out/'camera-check.json').write_text(json.dumps(camera_check(reference_scene),indent=2))
    else:
        (out/'camera-check.json').write_text(json.dumps(camera_check(mi.load_dict(scene_dict())),indent=2))
    for index,(frame,chute,light,source_pol) in enumerate(combinations):
        identifier=f'{chute}-{light}-source{int(source_pol)}-frame{frame:03}'
        path=out/'renders'/(identifier+'.npz');start=time.perf_counter()
        if path.exists():stokes=np.load(path)['stokes']
        else:
            scene=mi.load_dict(scene_dict(chute,light,source_pol,frame,ball_alpha=a.ball_alpha));stokes=render_stokes(scene,a.samples,a.seed)
            np.savez_compressed(path,stokes=stokes)
        y=stokes@np.array([.2126,.7152,.0722]);mask=silhouette(frame)[3]<1.7**2
        physical_violation=float(np.mean((np.linalg.norm(y[1:],axis=0)>y[0]*1.001+1e-6)[mask]))
        for angle in [None,0,30,60,90,120,150]:
            linear=analyzer(stokes,angle);background=background_level(linear,frame)
            matched=.18/max(1e-12,background)
            records.append(dict(render=identifier,frame=frame,chute=chute,light=light,source_polarized=source_pol,analyzer_deg=angle,
                common_gain=common_gain,matched_gain=matched,required_gain_ratio=matched/common_gain,stokes_physical_violation_fraction=physical_violation,
                fixed_gain=photometry(linear,frame,common_gain),matched_brightness=photometry(linear,frame,matched)))
        (out/'results.json').write_text(json.dumps(dict(synthetic_only=True,ideal_filters=True,configuration=config,common_gain=common_gain,cases=records,
            qualification='Spectral transport, Fe proxy and pplastic pigments; not calibrated steel/paint/lamp/CPL/OV2640. Sparse known-pose probes.'),indent=2))
        (out/'progress.json').write_text(json.dumps(dict(status='rendering',completed=index+1,total=len(combinations))))
        print(identifier,f'{time.perf_counter()-start:.2f}s',flush=True)
    (out/'progress.json').write_text(json.dumps(dict(status='finished',completed=len(combinations),total=len(combinations))))


if __name__=='__main__':main()
