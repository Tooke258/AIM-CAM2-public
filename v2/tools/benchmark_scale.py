"""Scale tracking benchmark; no fixed-plane metric output or runtime truth access."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess

from evaluate_tracking import describe,evaluate

p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
p.add_argument('--exe',type=Path)
p.add_argument('--fixtures',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--opencv',type=Path,default=Path('E:/opencv-cuda-4.13.0'))
p.add_argument('--radius-dynamics',choices=['slow','adaptive'],default='slow')
p.add_argument('--legacy-exe',action='store_true')
args=p.parse_args();root=args.root.resolve();fixtures=args.fixtures.resolve();output=args.output.resolve()
output.mkdir(parents=True,exist_ok=True)
exe=args.exe or root/'build/Release/ball_tracker_v2.exe'
env=os.environ.copy();env['PATH']=os.pathsep.join(sorted({str(f.parent) for f in args.opencv.rglob('*.dll')}))+os.pathsep+env['PATH']
manifest=json.loads((fixtures/'manifest.json').read_text())
scale=manifest['camera']['fx_px']*manifest['ball_diameter_m']/2
report=dict(synthetic_only=True,projection=manifest['projection'],radius_dynamics=args.radius_dynamics,
            physical_kinematics_enabled=False,fixture_manifest=manifest,cases={})
for case in manifest['cases']:
    target=output/case['name']
    command=[str(exe),'--input',str(fixtures/case['video']),'--output',str(target),'--no-video']
    if not args.legacy_exe:command+=['--radius-dynamics',args.radius_dynamics]
    result=subprocess.run(command,env=env,capture_output=True,text=True,errors='replace')
    if result.returncode:raise RuntimeError(result.stderr)
    rows=list(csv.DictReader((target/'track.csv').open()))
    truth=list(csv.DictReader((fixtures/case['truth']).open()))
    metrics=evaluate(rows,truth)
    groups={}
    for i,(r,g) in enumerate(zip(rows,truth)):
        group=groups.setdefault(g['arc_degrees'],dict(frames=0,accepted=0,radius_error=[],depth_proxy_error=[],radius_rate_error=[]))
        group['frames']+=1
        if r['accepted']=='1':
            group['accepted']+=1
            radius=float(r['radius']);group['radius_error'].append(abs(radius-float(g['radius'])))
            # Offline size-derived depth, using known synthetic f and D. Not a runtime depth measurement.
            group['depth_proxy_error'].append(abs(scale/radius-float(g['depth_z_m'])))
            if i>=30 and 'radius_rate_px_s' in r:group['radius_rate_error'].append(abs(float(r['radius_rate_px_s'])-float(g['radius_rate'])))
    for group in groups.values():
        for key in ['radius_error','depth_proxy_error','radius_rate_error']:group[key]=describe(group[key])
    metrics['scale_by_arc']=groups
    metrics['latency']=json.loads((target/'summary.json').read_text()).get('latency')
    report['cases'][case['name']]=metrics
    full=groups['360']['radius_error']
    print(f'{case["name"]}: accurate centers {100*metrics["accurate_visible_observation_rate"]:.1f}%, '
          f'full-circle radius p95 {full["p95"]:.3f}px, accepted {metrics["accepted_frames"]}/{metrics["frames"]}',flush=True)
(output/'scale-benchmark.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
