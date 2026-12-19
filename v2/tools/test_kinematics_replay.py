"""End-to-end checks of the conditional metric model; no physical camera accuracy claim."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess

p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
p.add_argument('--opencv',type=Path,default=Path('E:/opencv-cuda-4.13.0'))
p.add_argument('--output',type=Path,required=True)
args=p.parse_args();root=args.root.resolve();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
exe=root/'build/Release/ball_tracker_v2.exe'
if not exe.exists():exe=root/'bin/ball_tracker_v2.exe'
profile=root/'tests/fixtures/kinematics-reference.json'
env=os.environ.copy();env['PATH']=os.pathsep.join(sorted({str(p.parent) for p in args.opencv.rglob('*.dll')}))+os.pathsep+env['PATH']


def run(name,video,selected_profile=profile,calibration=None,limit=None):
    target=output/name
    command=[str(exe),'--input',str(root/'assets'/video),'--output',str(target),'--no-video','--kinematics',str(selected_profile)]
    if calibration:command+=['--calibration',str(root/'assets'/calibration)]
    if limit:command+=['--max-frames',str(limit)]
    r=subprocess.run(command,env=env,capture_output=True,text=True,errors='replace')
    if r.returncode:raise RuntimeError(r.stderr)
    print(r.stdout.strip(),flush=True)
    rows=list(csv.DictReader((target/'track.csv').open()))
    metadata=json.loads((target/'kinematics_model.json').read_text())
    assert metadata['parameters_status']=='placeholder' and metadata['physical_parameters_calibrated']==0
    assert json.loads((target/'kinematics_profile_used.json').read_text())['profile_id']==metadata['profile_id']
    for row in rows:
        assert row['parameters_placeholder']=='1' and row['physical_parameters_calibrated']=='0'
        if row['mode']=='lost':assert row['model_state_valid']=='0' and row['metric_prediction_valid']=='0'
        if row['direction_valid']=='0':assert math.isnan(float(row['heading_deg']))
    assert all(row['model_state_valid']=='0' for row in rows[:8])
    return rows,metadata


def distribution(v):
    v=sorted(v);return {'n':len(v),'p95':v[int(.95*(len(v)-1))],'max':v[-1]}


motion,meta=run('motion','motion.mp4')
errors={k:[] for k in ['position_m','velocity_m_s','acceleration_m_s2']}
for row in motion[30:]:
    t=float(row['time_s']);scale=.00075
    truth_p=(scale*210*math.sin(.65*t+.2),-scale*130*math.sin(.91*t+.4))
    truth_v=(scale*210*.65*math.cos(.65*t+.2),-scale*130*.91*math.cos(.91*t+.4))
    truth_a=(-scale*210*.65**2*math.sin(.65*t+.2),scale*130*.91**2*math.sin(.91*t+.4))
    for key,fields,truth in [('position_m',('x_m','y_m'),truth_p),('velocity_m_s',('vx_m_s','vy_m_s'),truth_v),('acceleration_m_s2',('ax_m_s2','ay_m_s2'),truth_a)]:
        errors[key].append(math.hypot(float(row[fields[0]])-truth[0],float(row[fields[1]])-truth[1]))
    assert abs(float(row['x_m'])-(float(row['center_x'])-400)*scale)<1e-8
    assert abs(float(row['next_y_m'])+(float(row['next_y'])-300)*scale)<1e-8
    assert abs(float(row['speed_m_s'])-math.hypot(float(row['vx_m_s']),float(row['vy_m_s'])))<1e-8
results={key:distribution(values) for key,values in errors.items()}
assert results['position_m']['p95']<.0002
assert results['velocity_m_s']['p95']<.01
assert results['acceleration_m_s2']['p95']<.1
static,_=run('static','static.mp4')
assert all(r['direction_valid']=='0' for r in static[30:]),'Stationary heading must not be presented as measured direction'
run('long_occlusion','long_occlusion.mp4')
corrected,meta=run('corrected','distorted.avi',calibration='synthetic-calibration.yaml')
assert meta['intrinsics_source']=='processing_calibration' and meta['input_coordinate_domain']=='rectified_pixels'
for r in corrected:
    if r['kinematics_available']=='1':
        assert abs(float(r['x_m'])-(float(r['center_x'])-400)*.6/650)<1e-8
        assert abs(float(r['y_m'])+(float(r['center_y'])-300)*.6/645)<1e-8
double_profile=json.loads(profile.read_text());double_profile['motion_plane']['origin_camera_m'][2]=1.2
double_path=output/'double-distance.json';double_path.write_text(json.dumps(double_profile))
doubled,_=run('double_distance','motion.mp4',selected_profile=double_path,limit=60)
for a,b in zip(motion,doubled):
    for key in ['x_m','y_m','vx_m_s','vy_m_s','ax_m_s2','ay_m_s2','next_x_m','next_y_m']:
        assert abs(float(b[key])-2*float(a[key]))<1e-8,('Distance scale propagation',key)
def reject(name,video,path,calibration=None,expected=''):
    cmd=[str(exe),'--input',str(root/'assets'/video),'--output',str(output/name),'--no-video','--kinematics',str(path)]
    if calibration:cmd+=['--calibration',str(root/'assets'/calibration)]
    r=subprocess.run(cmd,env=env,capture_output=True,text=True,errors='replace')
    assert r.returncode!=0 and expected in r.stderr,(name,r.stderr)
reject('wrong_resolution','test_sample.mp4',profile,expected='profile resolution differs')
declared=json.loads(profile.read_text());declared['parameters_status']='calibrated'
declared_path=output/'declared-calibrated.json';declared_path.write_text(json.dumps(declared))
reject('synthetic_calibration_guard','distorted.avi',declared_path,calibration='synthetic-calibration.yaml',expected='nonsynthetic camera calibration')
results['checks']='PASS'
results['scope']='Analytic image trajectories interpreted using the explicitly assumed plane and scale; not real sensor metrology.'
(output/'validation.json').write_text(json.dumps(results,indent=2))
print('PASS: metric replay, analytic derivatives, parameter scale changes, calibration K, validity flags, stationary heading and synthetic/resolution guards.',flush=True)
