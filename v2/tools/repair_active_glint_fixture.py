"""Render an analytic-sphere copy of a supplied active-glint fixture.

The source scene, lighting, material and tone mapping are retained. The original
scripts/assets/videos are read only. Truth-based HDR checks audit rendering only
and never enter detection/tracking. Run in the supplied Mitsuba environment.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser();p.add_argument('--scene-dir',type=Path,required=True);p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--samples',type=int,default=256);a=p.parse_args()
    if a.samples<1:raise ValueError('Positive sample count required')
    sys.path.insert(0,str(a.scene_dir));import render_stokes as source
    from glint_geometry import forward
    mi=source.mi;out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);frames=out/'frames';frames.mkdir(exist_ok=True)
    track=np.loadtxt(a.fixture/'ball_track.txt',encoding='utf-8-sig');text=(a.fixture/'ball_track.txt').read_text(encoding='utf-8-sig')
    match=re.search(r'tilt:\s*([-\d.]+) deg.*pitch\s*([-\d.]+) deg',text);tilt,pitch=map(float,match.groups())
    settings=dict(renderer=mi.__version__,variant=mi.variant(),ball='analytic_sphere',samples=a.samples,seed=0,frames=len(track),tilt_deg=tilt,pitch_deg=pitch,
        source_hashes={name:hashlib.sha256((a.scene_dir/name).read_bytes()).hexdigest() for name in ['render_stokes.py','kinematics.py','sphere.obj','trough.obj','skybox.hdr']},
        track_sha256=hashlib.sha256((a.fixture/'ball_track.txt').read_bytes()).hexdigest(),
        qualification='Renderer repair, not sensor simulation: original constant conductor, lights, environment, trough and frame-adaptive p95 gamma retained; S0 only; no added CMOS noise.')
    settings_path=out/'render_settings.json'
    if settings_path.exists() and json.loads(settings_path.read_text())!=settings:raise RuntimeError('Output configuration differs; use another directory')
    settings_path.write_text(json.dumps(settings,indent=2))
    for name in ['camera_params.txt','ball_track.txt']:(out/name).write_bytes((a.fixture/name).read_bytes())
    data=source.make_scene_dict(tilt,pitch);del data['sphere_grp'];del data['sphere_inst']
    T=mi.ScalarTransform4f
    data['analytic_ball']=dict(type='sphere',to_world=T.translate(track[0,2:5])@T.scale(source.BALL_R),
        bsdf=dict(type='conductor',eta=dict(type='spectrum',value=.06),k=dict(type='spectrum',value=4.)))
    scene=mi.load_dict(data);params=mi.traverse(scene)
    # Current supplied rig is explicitly top-down at (0,0,.2).
    optical_ray,_=scene.sensors()[0].sample_ray(0,mi.Float(.4),mi.Point2f(.5,.5),mi.Point2f(.5,.5))
    assert np.linalg.norm(np.array(optical_ray.d).reshape(3)-[0,0,-1])<1e-6
    f=500/math.tan(math.pi/6);k=np.array([[f,0,399.5],[0,f,299.5],[0,0,1.]])
    camera=np.array([0.,0.,.2]);_,_,light_axis=source._track_axes(tilt,pitch)
    lights_world=np.array([[.25*light_axis[0],.25*light_axis[1],.2],[-.25*light_axis[0],-.25*light_axis[1],.2]])
    rotation=np.diag([1.,-1.,-1.]);lights=(lights_world-camera)@rotation.T
    stats_path=out/'render_stats.json';records=json.loads(stats_path.read_text()) if stats_path.exists() else []
    completed={r['frame'] for r in records}
    for i,row in enumerate(track):
        path=frames/f'{i:06}.png'
        if path.exists() and i in completed:continue
        start=time.perf_counter();params['analytic_ball.to_world']=T.translate(row[2:5])@T.scale(source.BALL_R);params.update()
        image=np.array(mi.render(scene,spp=a.samples,seed=0));s0=image.reshape(600,800,5,3)[:,:,1,:]
        Image.fromarray(source.tonemap_to_uint8(s0,s0)).save(path)
        center=rotation@(row[2:5]-camera);expected=forward(center,source.BALL_R,lights,k);peaks=[];radiance=s0.mean(2)
        for x,y in expected:
            ix,iy=int(round(x)),int(round(y));peaks.append(float(radiance[max(0,iy-4):iy+5,max(0,ix-4):ix+5].max()))
        records.append(dict(frame=i,expected_glints_px=expected.tolist(),hdr_roi_peaks=peaks,render_seconds=time.perf_counter()-start))
        records.sort(key=lambda r:r['frame']);stats_path.write_text(json.dumps(records,indent=2))
        (out/'progress.json').write_text(json.dumps(dict(status='rendering',completed=len(records),total=len(track))))
        print(i+1,len(track),f'{time.perf_counter()-start:.2f}s',peaks,flush=True)
    if len(records)!=len(track):raise RuntimeError('Incomplete repaired fixture')
    (out/'progress.json').write_text(json.dumps(dict(status='finished',completed=len(records),total=len(track))))


if __name__=='__main__':main()
