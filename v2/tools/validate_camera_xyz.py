"""Held-out ray/sphere trajectories: compare a hard plane with optional camera XYZ states."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess

import imageio_ffmpeg as ff
import numpy as np
import make_sphere_fixtures as raster
from evaluate_tracking import describe


def state(t,normal):
    x=.055*math.sin(.9*t+.2);z=.30+.025*math.sin(1.6*t+.3)
    y=.006+.004*math.sin(1.1*t) if normal else 0.
    c=np.array([x,y,z])
    v=np.array([.0495*math.cos(.9*t+.2),.0044*math.cos(1.1*t) if normal else 0.,.04*math.cos(1.6*t+.3)])
    a=np.array([-.04455*math.sin(.9*t+.2),-.00484*math.sin(1.1*t) if normal else 0.,-.064*math.sin(1.6*t+.3)])
    return c,v,a


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--opencv',type=Path,default=Path('E:/opencv-cuda-4.13.0'))
    args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1]
    env=os.environ.copy();env['PATH']=str(args.opencv/'x64/vc17/bin')+os.pathsep+env['PATH']
    raster.F=raster.focal_from_fov(60,'diagonal');rays=raster.ray_maps([0.]*5)
    base=json.loads((root/'configs/sphere-synthetic-dfov60.json').read_text())
    cases={};checks=[]
    for name in ['in_plane','normal_motion','reference_tilt','normal_occlusion']:
        target=out/name;target.mkdir(exist_ok=True)
        video=target/'input.mp4';truth=[]
        writer=ff.write_frames(str(video),(800,600),fps=30,codec='libx264',quality=9,macro_block_size=1,pix_fmt_out='yuv420p')
        writer.send(None)
        for i in range(120):
            c,v,a=state(i/30,name in ['normal_motion','normal_occlusion'])
            visible=not(name=='normal_occlusion' and 45<=i<55)
            partial=name=='normal_occlusion' and 75<=i<85
            gray=np.clip(raster.render(c,[0.]*5,rays,visible,partial),0,255).astype(np.uint8)
            writer.send(np.stack([(gray>>3)*8,(gray>>2)*4,(gray>>3)*8],axis=-1).tobytes())
            nc,_,_=state((i+1)/30,name in ['normal_motion','normal_occlusion'])
            truth.append(dict(frame=i,time_s=i/30,visible=int(visible),partial=int(partial),
                camera_x_m=c[0],camera_y_m=c[1],camera_z_m=c[2],
                camera_vx_m_s=v[0],camera_vy_m_s=v[1],camera_vz_m_s=v[2],
                camera_ax_m_s2=a[0],camera_ay_m_s2=a[1],camera_az_m_s2=a[2],
                next_camera_x_m=nc[0],next_camera_y_m=nc[1],next_camera_z_m=nc[2]))
        writer.close()
        with (target/'truth.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(truth[0]));w.writeheader();w.writerows(truth)
        results={}
        for constraint in ['plane','camera_xyz']:
            profile=json.loads(json.dumps(base));profile['motion_constraint']=constraint
            if name=='reference_tilt':
                angle=math.radians(2);profile['motion_plane']['axis_y_camera']=[0,math.sin(angle),-math.cos(angle)]
            path=target/f'{constraint}.json';path.write_text(json.dumps(profile,indent=2))
            run=target/constraint
            r=subprocess.run([str(root/'build/Release/ball_tracker_sphere.exe'),'--input',str(video),
                '--profile',str(path),'--output',str(run),'--no-video'],env=env,capture_output=True,text=True,errors='replace')
            (target/f'{constraint}.log').write_text(r.stdout+r.stderr)
            if r.returncode:raise RuntimeError(f'{name}/{constraint}: {r.stderr}')
            rows=list(csv.DictReader((run/'sphere_track.csv').open()))
            assert len(rows)==len(truth)
            full=accepted_full=hidden_accepted=partial_accepted=0
            samples={k:[] for k in ['camera_position_m','camera_velocity_m_s','camera_acceleration_m_s2',
                'reference_xy_position_m','normal_offset_error_m','next_camera_position_m','next_center_projection_px']}
            for row,g in zip(rows,truth):
                complete=g['visible']==1 and g['partial']==0;accepted=row['accepted']=='1'
                full+=complete;accepted_full+=complete and accepted
                hidden_accepted+=accepted and not g['visible'];partial_accepted+=accepted and g['partial']==1
                if not (accepted and complete):continue
                c=np.array([g[f'camera_{axis}_m'] for axis in 'xyz'])
                estimate=np.array([float(row[f'camera_{axis}_m']) for axis in 'xyz'])
                samples['camera_position_m'].append(float(np.linalg.norm(estimate-c)))
                # True physical reference is the untilted X,-Z plane even in the deliberately wrong profile.
                samples['reference_xy_position_m'].append(math.hypot(float(row['x_m'])-c[0],float(row['y_m'])-(.6-c[2])))
                axis_y=np.array(profile['motion_plane']['axis_y_camera']);normal=np.cross([1,0,0],axis_y)
                true_offset=float(normal@(c-np.array([0,0,.6])))
                samples['normal_offset_error_m'].append(abs(float(row['plane_normal_offset_m'])-true_offset))
                if g['frame']>=30 and row['state_valid']=='1':
                    for key,token,suffix in [('camera_velocity_m_s','v','m_s'),('camera_acceleration_m_s2','a','m_s2')]:
                        error=[float(row[f'camera_{token}{axis}_{suffix}'])-g[f'camera_{token}{axis}_{suffix}'] for axis in 'xyz']
                        samples[key].append(float(np.linalg.norm(error)))
                    nc=np.array([g[f'next_camera_{axis}_m'] for axis in 'xyz'])
                    if row['prediction_valid']=='1':
                        predicted=np.array([float(row[f'next_camera_{axis}_m']) for axis in 'xyz'])
                        samples['next_camera_position_m'].append(float(np.linalg.norm(predicted-nc)))
                        samples['next_center_projection_px'].append(math.hypot(
                            float(row['next_center_x'])-(400+raster.F*nc[0]/nc[2]),float(row['next_center_y'])-(300+raster.F*nc[1]/nc[2])))
            summary=json.loads((run/'summary.json').read_text())
            results[constraint]=dict(complete_frames=full,complete_observation_rate=accepted_full/full,
                hidden_accepted=hidden_accepted,partial_accepted=partial_accepted,
                algorithm_ms=summary['algorithm_ms'],**{k:describe(v) for k,v in samples.items()})
        xyz=results['camera_xyz'];plane=results['plane']
        assert xyz['complete_observation_rate']>=.99,(name,xyz)
        assert xyz['camera_position_m']['p95']<.001,(name,xyz)
        assert xyz['normal_offset_error_m']['p95']<.0002,(name,xyz)
        assert xyz['camera_velocity_m_s']['n']>=50 and xyz['camera_velocity_m_s']['p95']<.015,(name,xyz)
        assert xyz['camera_acceleration_m_s2']['p95']<.2,(name,xyz)
        assert xyz['next_camera_position_m']['p95']<.002,(name,xyz)
        assert xyz['next_center_projection_px']['p95']<.5,(name,xyz)
        assert xyz['hidden_accepted']==0 and xyz['partial_accepted']==0,(name,xyz)
        if name in ['normal_motion','reference_tilt']:assert plane['complete_observation_rate']<.2,(name,plane)
        if name=='in_plane':assert plane['complete_observation_rate']==1
        checks.append(name);cases[name]=results
        print(f"{name}: plane {plane['complete_observation_rate']:.1%}, camera XYZ {xyz['complete_observation_rate']:.1%}, XYZ p95 {xyz['camera_position_m']['p95']*1000:.3f} mm",flush=True)
    (out/'validation.json').write_text(json.dumps(dict(checks='PASS',synthetic_only=True,
        interpretation='Conditional known-K/R tests, held-out trajectories; incorrect extrinsics still bias reference coordinates. Partial contours remain prediction-only.',cases=cases),indent=2))


if __name__=='__main__':main()
