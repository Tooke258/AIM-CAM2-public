"""Profile/domain/time guard checks using the generated distorted sphere fixture."""
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import subprocess

p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
p.add_argument('--fixtures',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--opencv',type=Path,default=Path('E:/opencv-cuda-4.13.0'))
args=p.parse_args();root=args.root.resolve();fixtures=args.fixtures.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
env=os.environ.copy();env['PATH']=os.pathsep.join(sorted({str(f.parent) for f in args.opencv.rglob('*.dll')}))+os.pathsep+env['PATH']
original=json.loads((fixtures/'off_axis_distorted-profile.json').read_text())
exe=root/'build/Release/ball_tracker_sphere.exe'
checks=[]


def reject(name,changes,expected,extra=()):
    profile=copy.deepcopy(original);changes(profile)
    path=out/f'{name}.json';path.write_text(json.dumps(profile))
    r=subprocess.run([str(exe),'--input',str(fixtures/'off_axis_distorted.mp4'),'--profile',str(path),
                      '--output',str(out/name),'--max-frames','2','--no-video',*map(str,extra)],env=env,capture_output=True,text=True,errors='replace')
    assert r.returncode and expected in r.stderr,(name,r.stderr)
    checks.append(name)


reject('resolution',lambda p:p.update(image_width=801),'profile resolution differs')
reject('diameter',lambda p:p.update(ball_diameter_m=0),'invalid ball diameter')
reject('plane',lambda p:p['motion_plane'].update(axis_y_camera=[0,0,-2]),'orthonormal')
reject('numeric-plane',lambda p:p['motion_plane'].update(axis_y_camera=[0,0,'bad']),'must be numeric')
reject('motion-constraint',lambda p:p.update(motion_constraint='unknown'),'unknown motion_constraint')
reject('domain',lambda p:p.update(intrinsics_source='assumed_intrinsics'),'mix raw assumed K',
       ['--calibration',fixtures/'off_axis_distorted-calibration.yaml'])
reject('synthetic-calibration',lambda p:p.update(parameters_status='calibrated'),'requires nonsynthetic',
       ['--calibration',fixtures/'off_axis_distorted-calibration.yaml'])
reject('timestamp-pair',lambda p:None,'supplied together',['--timestamps',out/'none.csv'])
ticks=out/'uniform-ticks.csv'
with ticks.open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['frame_index','frame_id','timestamp_ticks'])
    for i in range(180):w.writerow([i,100+i,18000000000000000000+round(i*1e8/30)])
target=out/'timestamp-success'
r=subprocess.run([str(exe),'--input',str(fixtures/'off_axis_height.mp4'),'--profile',str(fixtures/'off_axis_height-profile.json'),
                  '--timestamps',str(ticks),'--timing-profile',str(root/'configs/timing-synthetic-30fps.json'),
                  '--output',str(target),'--no-video'],env=env,capture_output=True,text=True,errors='replace')
assert r.returncode==0,r.stderr
rows=list(csv.DictReader((target/'sphere_track.csv').open()))
assert len(rows)==180 and int(rows[-1]['timestamp_ticks'])==18000000000000000000+round(179*1e8/30)
assert all(row['timestamp_source']=='fpga_ticks' and row['timestamp_synthetic']=='1' and row['exposure_time_valid']=='0' for row in rows)
assert json.loads((target/'summary.json').read_text())['status']=='success'
checks.append('uint64-timestamp-success')
(out/'guards.json').write_text(json.dumps(dict(checks='PASS',cases=checks),indent=2))
print('PASS: sphere profile, coordinate domain, synthetic calibration and timestamp guards.')
