"""GPU silhouette tracking against independent ray/sphere image truth."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess

from evaluate_tracking import describe


def evaluate(rows,truth,profile):
    if len(rows)!=len(truth):raise ValueError('sphere truth length mismatch')
    intrinsics=profile['assumed_intrinsics'];fx,fy=intrinsics['fx_px'],intrinsics['fy_px']
    cx,cy=intrinsics['cx_px'],intrinsics['cy_px'];radius=profile['ball_diameter_m']/2
    plane=profile['motion_plane'];origin=plane['origin_camera_m'];axis_x=plane['axis_x_camera'];axis_y=plane['axis_y_camera']
    result=dict(frames=len(rows),visible_frames=0,accepted_visible_frames=0,accurate_observations=0,
                hidden_accepted=0,partial_accepted=0,valid_frames=0)
    samples={k:[] for k in ['position_m','velocity_m_s','acceleration_m_s2','center_projection_px','depth_m',
                            'slant_range_m','next_position_m','naive_circle_position_m','naive_circle_depth_m']}
    for i,(r,g) in enumerate(zip(rows,truth)):
        if int(r['frame'])!=i or abs(float(r['time_s'])-float(g['time_s']))>1e-6:raise ValueError('sphere truth time mismatch')
        visible=g['visible']=='1';accepted=r['accepted']=='1';valid=r['state_valid']=='1'
        result['visible_frames']+=visible
        result['accepted_visible_frames']+=accepted and visible
        result['hidden_accepted']+=accepted and not visible
        result['partial_accepted']+=accepted and g['partial']=='1'
        result['valid_frames']+=valid
        position=math.hypot(float(r['x_m'])-float(g['X']),float(r['y_m'])-float(g['Y']))
        result['accurate_observations']+=accepted and visible and position<=.002
        if accepted:
            samples['position_m'].append(position)
            samples['center_projection_px'].append(math.hypot(float(r['center_x'])-float(g['center_x']),float(r['center_y'])-float(g['center_y'])))
            samples['depth_m'].append(abs(float(r['camera_z_m'])-float(g['camera_z_m'])))
            samples['slant_range_m'].append(abs(float(r['slant_range_m'])-float(g['slant_range_m'])))
            # Controlled geometric comparison, not a rerun of the old tracker.
            z=math.sqrt(fx*fy)*radius/float(r['area_radius_px'])
            naive_c=[(float(r['ellipse_center_x'])-cx)*z/fx,(float(r['ellipse_center_y'])-cy)*z/fy,z]
            delta=[a-b for a,b in zip(naive_c,origin)]
            x=sum(a*b for a,b in zip(delta,axis_x));y=sum(a*b for a,b in zip(delta,axis_y))
            samples['naive_circle_position_m'].append(math.hypot(x-float(g['X']),y-float(g['Y'])))
            samples['naive_circle_depth_m'].append(abs(z-float(g['camera_z_m'])))
        if i>=30 and valid and g.get('derivative_valid','1')=='1':
            samples['velocity_m_s'].append(math.hypot(float(r['vx_m_s'])-float(g['VX']),float(r['vy_m_s'])-float(g['VY'])))
            samples['acceleration_m_s2'].append(math.hypot(float(r['ax_m_s2'])-float(g['AX']),float(r['ay_m_s2'])-float(g['AY'])))
        if i>=30 and valid and r['prediction_valid']=='1':
            samples['next_position_m'].append(math.hypot(float(r['next_x_m'])-float(g['next_X']),float(r['next_y_m'])-float(g['next_Y'])))
    result['observation_rate']=result['accepted_visible_frames']/result['visible_frames']
    result['accurate_observation_rate_2mm']=result['accurate_observations']/result['visible_frames']
    settling=[]
    for event,g in enumerate(truth):
        if g.get('derivative_valid','1')!='0':continue
        recovered=None
        for first in range(event+1,len(rows)-4):
            good=True
            for j in range(first,first+5):
                r,t=rows[j],truth[j]
                error=math.hypot(float(r['vx_m_s'])-float(t['VX']),float(r['vy_m_s'])-float(t['VY']))
                if r['state_valid']!='1' or error>max(.005,.1*math.hypot(float(t['VX']),float(t['VY']))):good=False;break
            if good:recovered=float(truth[first]['time_s'])-float(g['time_s']);break
        settling.append(dict(event_frame=event,settling_delay_s=recovered))
    result['velocity_settling']=settling
    result.update({k:describe(v) for k,v in samples.items()})
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--fixtures',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--opencv',type=Path,default=Path('E:/opencv-cuda-4.13.0'))
    args=p.parse_args();root=args.root.resolve();fixtures=args.fixtures.resolve();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    exe=root/'build/Release/ball_tracker_sphere.exe'
    if not exe.exists():exe=root/'bin/ball_tracker_sphere.exe'
    env=os.environ.copy();env['PATH']=os.pathsep.join(sorted({str(f.parent) for f in args.opencv.rglob('*.dll')}))+os.pathsep+env['PATH']
    manifest=json.loads((fixtures/'manifest.json').read_text());report=dict(synthetic_only=True,experimental=True,cases={})
    for case in manifest['cases']:
        target=output/case['name']
        command=[str(exe),'--input',str(fixtures/case['video']),'--profile',str(fixtures/case['profile']),'--output',str(target),'--no-video']
        if case['calibration']:command+=['--calibration',str(fixtures/case['calibration'])]
        r=subprocess.run(command,env=env,capture_output=True,text=True,errors='replace')
        if r.returncode:raise RuntimeError((case['name'],r.stderr))
        truth=list(csv.DictReader((fixtures/case['truth']).open()))
        rows=list(csv.DictReader((target/'sphere_track.csv').open()))
        profile=json.loads((fixtures/case['profile']).read_text())
        data=evaluate(rows,truth,profile)
        summary=json.loads((target/'summary.json').read_text())
        data['algorithm_ms']=summary['algorithm_ms'];data['result_ready_ms']=summary['result_ready_ms']
        assert summary['sphere_model']['parameters_status']=='placeholder'
        assert summary['sphere_model']['rolling_shutter_corrected']==0
        report['cases'][case['name']]=data
        print(f'{case["name"]}: accepted {100*data["observation_rate"]:.1f}%, '
              f'accurate<=2mm {100*data["accurate_observation_rate_2mm"]:.1f}%, '
              f'position p95 {data["position_m"]["p95"]*1000:.3f}mm',flush=True)
    # Negative control: raw distorted pixels interpreted as if distortion were zero.
    case=next(c for c in manifest['cases'] if c['calibration'])
    target=output/'distortion-unmapped-control'
    r=subprocess.run([str(exe),'--input',str(fixtures/case['video']),'--profile',str(fixtures/case['profile']),
                      '--output',str(target),'--no-video'],env=env,capture_output=True,text=True,errors='replace')
    if r.returncode:raise RuntimeError(r.stderr)
    report['uncorrected_distortion_control']=evaluate(list(csv.DictReader((target/'sphere_track.csv').open())),
         list(csv.DictReader((fixtures/case['truth']).open())),json.loads((fixtures/case['profile']).read_text()))
    (output/'sphere-benchmark.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Sphere benchmark saved.',flush=True)


if __name__=='__main__':main()
